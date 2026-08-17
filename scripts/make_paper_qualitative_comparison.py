import argparse
import csv
import gc
import inspect
import json
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from ultralytics import YOLO

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


PROMPTS = [
    "smoke",
    "white smoke",
    "black smoke",
    "smoke plume",
    "fire smoke",
]

DATASETS = {
    "smokeseg": {
        "label": "SmokeSeg",
        "split": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test.txt",
        "image_dir": "~/SAM/FoSp/data/SmokeSeg/JPEGImages",
        "gt_dir": "~/SAM/FoSp/data/SmokeSeg/SegmentationClass",
        "exemplar_split": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/train.txt",
        "exemplar_image_dir": "~/SAM/FoSp/data/SmokeSeg/JPEGImages",
        "exemplar_gt_dir": "~/SAM/FoSp/data/SmokeSeg/SegmentationClass",
        "exemplar_id": None,
        "selection_csvs": {
            "text": ("outputs_five_prompt_full/sam3_five_prompt_ensemble_test.csv", "smoke"),
            "union": ("outputs_five_prompt_full/sam3_five_prompt_ensemble_test.csv", "ensemble_union"),
            "visual": ("outputs_fosp_yolo_box/sam3_yolov8n_box_test.csv", "iou"),
            "dino": ("outputs_smokeseg_groundingdino_sam3_full/groundingdino_sam3_smoke5k.csv", "iou"),
        },
    },
    "smoke5k": {
        "label": "Smoke5K",
        "split": "~/SAM/Smoke5K/SMOKE5K/test.txt",
        "image_dir": "~/SAM/Smoke5K/SMOKE5K/test/img",
        "gt_dir": "~/SAM/Smoke5K/SMOKE5K/test/gt_",
        "exemplar_split": None,
        "exemplar_image_dir": "~/SAM/Smoke5K/SMOKE5K/train/img",
        "exemplar_gt_dir": "~/SAM/Smoke5K/SMOKE5K/train/gt",
        "exemplar_id": "4_634",
        "selection_csvs": {
            "visual": ("outputs_smoke5k_yolo_sam3/sam3_yolov8n_box_test.csv", "iou"),
            "dino": ("outputs_smoke5k_groundingdino_sam3/groundingdino_sam3_smoke5k.csv", "iou"),
            "exemplar": ("outputs_smoke5k_pcs_one_exemplar_5050/pcs_one_exemplar_smoke5k.csv", "iou"),
        },
    },
}

PREDICTION_COLOR = np.asarray([0, 190, 175], dtype=np.float32)
GT_COLOR = np.asarray([220, 52, 125], dtype=np.float32)
YOLO_BOX_COLOR = "#ef8a17"
DINO_BOX_COLOR = "#7b4bb7"
EXEMPLAR_BOX_COLOR = "#00bfc4"


def expand(path):
    return Path(os.path.expanduser(path))


def read_split(path):
    with expand(path).open("r", encoding="utf-8") as handle:
        return [Path(line.strip().split()[0]).stem for line in handle if line.strip()]


def find_file(directory, stem, suffixes=(".jpg", ".jpeg", ".png")):
    directory = expand(directory)
    for suffix in suffixes:
        candidate = directory / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def load_csv_column(path, value_column):
    path = expand(path)
    if not path.exists():
        print(f"Selection CSV not found, skipping: {path}")
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        values = {}
        for row in csv.DictReader(handle):
            try:
                values[Path(row["filename"]).stem] = float(row[value_column])
            except (KeyError, TypeError, ValueError):
                continue
    return values


def load_mask(path):
    return np.asarray(Image.open(path).convert("L")) > 0


def compute_iou(prediction, ground_truth):
    intersection = np.logical_and(prediction, ground_truth).sum()
    union = np.logical_or(prediction, ground_truth).sum()
    return float(intersection / union) if union else 0.0


def largest_component_box(mask):
    binary = mask.astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return None
    components = stats[1:]
    index = int(np.argmax(components[:, cv2.CC_STAT_AREA]))
    x = int(components[index, cv2.CC_STAT_LEFT])
    y = int(components[index, cv2.CC_STAT_TOP])
    width = int(components[index, cv2.CC_STAT_WIDTH])
    height = int(components[index, cv2.CC_STAT_HEIGHT])
    area = int(components[index, cv2.CC_STAT_AREA])
    return [x, y, x + width, y + height], area, int(binary.sum())


def select_exemplar(config, target_ratio):
    image_dir = expand(config["exemplar_image_dir"])
    gt_dir = expand(config["exemplar_gt_dir"])
    fixed_id = config["exemplar_id"]
    if fixed_id:
        names = [fixed_id]
    elif config["exemplar_split"]:
        names = read_split(config["exemplar_split"])
    else:
        names = sorted(path.stem for path in image_dir.glob("*.jpg"))

    best = None
    for name in names:
        image_path = find_file(image_dir, name)
        gt_path = find_file(gt_dir, name, (".png", ".jpg"))
        if image_path is None or gt_path is None:
            continue
        mask = load_mask(gt_path)
        component = largest_component_box(mask)
        if component is None:
            continue
        box, largest_area, total_area = component
        ratio = largest_area / mask.size
        largest_fraction = largest_area / total_area if total_area else 0.0
        if not fixed_id and (not 0.02 <= ratio <= 0.12 or largest_fraction < 0.98):
            continue
        score = abs(ratio - target_ratio)
        record = {
            "id": name,
            "image_path": image_path,
            "gt_path": gt_path,
            "box_xyxy": box,
            "area_ratio": ratio,
            "selection_score": score,
        }
        if best is None or score < best["selection_score"]:
            best = record
    if best is None:
        raise RuntimeError(f"Could not find an exemplar for {config['label']}")
    return best


def choose_candidates(config, requested_ids, count):
    names = read_split(config["split"])
    if requested_ids:
        missing = sorted(set(requested_ids) - set(names))
        if missing:
            raise ValueError(f"Sample IDs not present in split: {missing}")
        return requested_ids

    metrics = {
        method: load_csv_column(path, column)
        for method, (path, column) in config["selection_csvs"].items()
    }
    scored = []
    for name in names:
        gt_path = find_file(config["gt_dir"], name, (".png", ".jpg"))
        image_path = find_file(config["image_dir"], name)
        if gt_path is None or image_path is None:
            continue
        gt_ratio = float(load_mask(gt_path).mean())
        if not 0.002 <= gt_ratio <= 0.18:
            continue
        available = [values[name] for values in metrics.values() if name in values]
        if len(available) < max(2, len(metrics) - 1):
            continue
        values = np.asarray(available, dtype=np.float32)
        mean = float(values.mean())
        spread = float(values.std())
        zero_penalty = 0.18 * float(np.mean(values <= 0.01))
        selection_score = (
            abs(mean - 0.52)
            + 0.35 * abs(gt_ratio - 0.045)
            + zero_penalty
            - 0.12 * spread
        )
        scored.append((selection_score, name, gt_ratio, mean, spread))

    if len(scored) < count:
        raise RuntimeError(
            "Not enough candidates. Check that the existing result CSV files are present."
        )
    scored.sort()

    chosen = []
    for record in scored:
        _, name, gt_ratio, mean, spread = record
        if any(abs(gt_ratio - previous[2]) < 0.004 for previous in chosen):
            continue
        chosen.append(record)
        if len(chosen) == count:
            break
    if len(chosen) < count:
        chosen = scored[:count]

    print("Selected qualitative candidates:")
    for score, name, gt_ratio, mean, spread in chosen:
        print(
            f"  {name} | selection={score:.4f} gt_ratio={gt_ratio:.4f} "
            f"existing_mean={mean:.4f} existing_std={spread:.4f}"
        )
    return [record[1] for record in chosen]


def xyxy_to_normalized_cxcywh(box, width, height):
    x1, y1, x2, y2 = [float(value) for value in box]
    x1 = float(np.clip(x1, 0.0, width))
    y1 = float(np.clip(y1, 0.0, height))
    x2 = float(np.clip(x2, 0.0, width))
    y2 = float(np.clip(y2, 0.0, height))
    return [
        ((x1 + x2) / 2.0) / width,
        ((y1 + y2) / 2.0) / height,
        max(x2 - x1, 1.0) / width,
        max(y2 - y1, 1.0) / height,
    ]


def predict_yolo(names, config, args):
    paths = [str(find_file(config["image_dir"], name)) for name in names]
    detector = YOLO(str(expand(args.yolo_weights)))
    results = detector.predict(
        source=paths,
        imgsz=args.imgsz,
        conf=args.yolo_conf,
        iou=args.yolo_nms_iou,
        max_det=args.max_boxes,
        batch=len(paths),
        device=0 if torch.cuda.is_available() else "cpu",
        workers=2,
        verbose=False,
    )
    predictions = {}
    for name, result in zip(names, results):
        height, width = result.orig_shape
        if result.boxes is None or len(result.boxes) == 0:
            boxes = []
            scores = []
        else:
            boxes = result.boxes.xyxy.detach().cpu().numpy().tolist()
            scores = result.boxes.conf.detach().cpu().numpy().tolist()
        predictions[name] = {
            "boxes_xyxy": boxes,
            "boxes_cxcywh": [
                xyxy_to_normalized_cxcywh(box, width, height) for box in boxes
            ],
            "scores": [float(value) for value in scores],
        }
    del detector, results
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions


def detect_grounding_boxes(processor, model, image, args, device):
    prompt = args.dino_prompt
    text = prompt if prompt.endswith(".") else prompt + "."
    inputs = processor(images=image, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    post_process = processor.post_process_grounded_object_detection
    params = inspect.signature(post_process).parameters
    kwargs = {}
    if "box_threshold" in params:
        kwargs["box_threshold"] = args.dino_box_threshold
    elif "threshold" in params:
        kwargs["threshold"] = args.dino_box_threshold
    if "text_threshold" in params:
        kwargs["text_threshold"] = args.dino_text_threshold
    if "target_sizes" in params:
        kwargs["target_sizes"] = [image.size[::-1]]
    if "input_ids" in params:
        result = post_process(outputs, inputs.input_ids, **kwargs)[0]
    else:
        result = post_process(outputs, **kwargs)[0]
    return (
        result["boxes"].detach().cpu().numpy(),
        result["scores"].detach().cpu().numpy(),
    )


def predict_grounding_dino(names, config, args, device):
    print("Loading GroundingDINO:", args.grounding_model)
    processor = AutoProcessor.from_pretrained(args.grounding_model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.grounding_model
    ).to(device)
    model.eval()
    predictions = {}
    for name in names:
        image = Image.open(find_file(config["image_dir"], name)).convert("RGB")
        boxes, scores = detect_grounding_boxes(
            processor, model, image, args, device
        )
        if len(scores):
            order = np.argsort(scores)[::-1][: args.max_boxes]
            boxes = boxes[order]
            scores = scores[order]
        width, height = image.size
        boxes_xyxy = boxes.tolist()
        predictions[name] = {
            "boxes_xyxy": boxes_xyxy,
            "boxes_cxcywh": [
                xyxy_to_normalized_cxcywh(box, width, height)
                for box in boxes_xyxy
            ],
            "scores": [float(value) for value in scores],
        }
        print(f"GroundingDINO | {name} | boxes={len(boxes_xyxy)}")
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions


def build_sam3_processor(device, confidence_threshold):
    bpe_path = os.path.join(
        os.path.dirname(sam3.__file__),
        "assets",
        "bpe_simple_vocab_16e6.txt.gz",
    )
    print("Loading SAM3 model...")
    model = build_sam3_image_model(bpe_path=bpe_path)
    model = model.to(device).float()
    model.eval()
    return Sam3Processor(model, confidence_threshold=confidence_threshold)


def best_mask(output, target_size):
    if "masks" not in output or output["masks"].shape[0] == 0:
        return np.zeros(target_size[::-1], dtype=bool)
    masks = output["masks"].detach().cpu().numpy()
    if "scores" in output and output["scores"].numel():
        index = int(np.argmax(output["scores"].detach().cpu().numpy()))
    else:
        index = 0
    mask = masks[index, 0] > 0
    if mask.shape != target_size[::-1]:
        mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                target_size, Image.Resampling.NEAREST
            )
        ) > 0
    return mask


def run_text_prompt(processor, image, prompt):
    with torch.no_grad():
        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt=prompt)
    return best_mask(output, image.size)


def run_five_prompt_union(processor, image):
    masks = [run_text_prompt(processor, image, prompt) for prompt in PROMPTS]
    return np.logical_or.reduce(masks)


def run_box_prompts(processor, image, boxes):
    prediction = np.zeros((image.height, image.width), dtype=bool)
    for box in boxes:
        with torch.no_grad():
            state = processor.set_image(image)
            output = processor.add_geometric_prompt(
                box=box, label=True, state=state
            )
        prediction = np.logical_or(prediction, best_mask(output, image.size))
    return prediction


def make_exemplar_composite(exemplar_image, exemplar_box, target_image, panel_size):
    exemplar_panel = exemplar_image.resize(
        (panel_size, panel_size), Image.Resampling.BILINEAR
    )
    target_panel = target_image.resize(
        (panel_size, panel_size), Image.Resampling.BILINEAR
    )
    composite = Image.new("RGB", (2 * panel_size, panel_size))
    composite.paste(exemplar_panel, (0, 0))
    composite.paste(target_panel, (panel_size, 0))

    scale_x = panel_size / exemplar_image.width
    scale_y = panel_size / exemplar_image.height
    x1, y1, x2, y2 = exemplar_box
    mapped = [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]
    box = [
        ((mapped[0] + mapped[2]) / 2.0) / (2 * panel_size),
        ((mapped[1] + mapped[3]) / 2.0) / panel_size,
        (mapped[2] - mapped[0]) / (2 * panel_size),
        (mapped[3] - mapped[1]) / panel_size,
    ]
    return composite, box


def run_exemplar_prompt(processor, exemplar, target_image, panel_size):
    exemplar_image = Image.open(exemplar["image_path"]).convert("RGB")
    composite, box = make_exemplar_composite(
        exemplar_image, exemplar["box_xyxy"], target_image, panel_size
    )
    with torch.no_grad():
        state = processor.set_image(composite)
        output = processor.add_geometric_prompt(box=box, label=True, state=state)
    if "masks" not in output or output["masks"].shape[0] == 0:
        return np.zeros((target_image.height, target_image.width), dtype=bool)
    masks = output["masks"].detach().cpu().numpy()[:, 0] > 0
    target_masks = [mask[:, panel_size:] for mask in masks if mask[:, panel_size:].any()]
    if not target_masks:
        return np.zeros((target_image.height, target_image.width), dtype=bool)
    union = np.logical_or.reduce(target_masks)
    return np.asarray(
        Image.fromarray(union.astype(np.uint8) * 255).resize(
            target_image.size, Image.Resampling.NEAREST
        )
    ) > 0


def overlay_mask(image, mask, color, alpha=0.56):
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    result = base.copy()
    result[mask] = (1.0 - alpha) * result[mask] + alpha * color
    return np.clip(result, 0, 255).astype(np.uint8)


def draw_boxes(ax, boxes, color):
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor=color,
                linewidth=1.8,
            )
        )


def add_exemplar_inset(ax, exemplar):
    image = Image.open(exemplar["image_path"]).convert("RGB")
    inset = ax.inset_axes([0.025, 0.62, 0.35, 0.35])
    inset.imshow(image)
    inset.axis("off")
    x1, y1, x2, y2 = exemplar["box_xyxy"]
    inset.add_patch(
        Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            edgecolor=EXEMPLAR_BOX_COLOR,
            linewidth=2.0,
        )
    )
    inset.text(
        0.03,
        0.96,
        "exemplar",
        transform=inset.transAxes,
        va="top",
        color="white",
        fontsize=7,
        weight="bold",
        bbox={"facecolor": "#1f2937", "edgecolor": "none", "pad": 1.5},
    )


def save_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def save_figure(path, dataset_label, name, image, gt, predictions, boxes, exemplar):
    panels = [
        ("(a) Input image", np.asarray(image), None),
        (
            "(b) Text prompt: smoke",
            overlay_mask(image, predictions["text"], PREDICTION_COLOR),
            None,
        ),
        (
            "(c) Five-prompt union",
            overlay_mask(image, predictions["union"], PREDICTION_COLOR),
            None,
        ),
        (
            "(d) One-exemplar PCS",
            overlay_mask(image, predictions["exemplar"], PREDICTION_COLOR),
            "exemplar",
        ),
        (
            "(e) YOLOv8n box prompt",
            overlay_mask(image, predictions["visual"], PREDICTION_COLOR),
            "yolo",
        ),
        (
            "(f) GroundingDINO + SAM3",
            overlay_mask(image, predictions["dino"], PREDICTION_COLOR),
            "dino",
        ),
        ("(g) Ground truth", overlay_mask(image, gt, GT_COLOR), None),
    ]

    figure = plt.figure(figsize=(15.8, 7.8), facecolor="white")
    grid = figure.add_gridspec(2, 8, wspace=0.08, hspace=0.22)
    locations = [
        grid[0, 0:2],
        grid[0, 2:4],
        grid[0, 4:6],
        grid[0, 6:8],
        grid[1, 1:3],
        grid[1, 3:5],
        grid[1, 5:7],
    ]
    for (title, panel, decoration), location in zip(panels, locations):
        ax = figure.add_subplot(location)
        ax.imshow(panel)
        ax.set_title(title, fontsize=11.5, weight="semibold", pad=6)
        ax.axis("off")
        if decoration == "yolo":
            draw_boxes(ax, boxes["yolo"], YOLO_BOX_COLOR)
        elif decoration == "dino":
            draw_boxes(ax, boxes["dino"], DINO_BOX_COLOR)
        elif decoration == "exemplar":
            add_exemplar_inset(ax, exemplar)

    figure.suptitle(
        f"{dataset_label} qualitative comparison: {name}",
        fontsize=14,
        weight="bold",
        y=0.995,
    )
    figure.text(
        0.5,
        0.018,
        "Cyan overlay: predicted smoke mask   |   Magenta overlay: ground truth   "
        "|   Orange/Purple boxes: detector prompts",
        ha="center",
        fontsize=10,
        color="#374151",
    )
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--sample-id", nargs="+", default=None)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--out-dir", default="outputs_paper_qualitative")
    parser.add_argument(
        "--yolo-weights",
        default="~/SAM/yolo_runs/smoke_yolov8n/weights/best.pt",
    )
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--yolo-nms-iou", type=float, default=0.50)
    parser.add_argument("--grounding-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--dino-prompt", default="smoke")
    parser.add_argument("--dino-box-threshold", type=float, default=0.30)
    parser.add_argument("--dino-text-threshold", type=float, default=0.25)
    parser.add_argument("--max-boxes", type=int, default=8)
    parser.add_argument("--confidence-threshold", type=float, default=0.30)
    parser.add_argument("--exemplar-area-ratio", type=float, default=0.06)
    parser.add_argument("--panel-size", type=int, default=512)
    args = parser.parse_args()

    config = DATASETS[args.dataset]
    names = choose_candidates(
        config, args.sample_id, args.num_candidates
    )
    exemplar = select_exemplar(config, args.exemplar_area_ratio)
    print(
        f"Exemplar: {exemplar['id']} | box={exemplar['box_xyxy']} | "
        f"area_ratio={exemplar['area_ratio']:.4f}"
    )

    output_dir = Path(args.out_dir) / args.dataset
    mask_dir = output_dir / "masks"
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    print("Running YOLOv8n on selected samples...")
    yolo = predict_yolo(names, config, args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dino = predict_grounding_dino(names, config, args, device)
    processor = build_sam3_processor(device, args.confidence_threshold)

    summary_rows = []
    for index, name in enumerate(names, start=1):
        image = Image.open(find_file(config["image_dir"], name)).convert("RGB")
        gt = load_mask(find_file(config["gt_dir"], name, (".png", ".jpg")))
        print(f"[{index}/{len(names)}] SAM3 methods | {name}")

        predictions = {
            "text": run_text_prompt(processor, image, "smoke"),
            "union": run_five_prompt_union(processor, image),
            "exemplar": run_exemplar_prompt(
                processor, exemplar, image, args.panel_size
            ),
            "visual": run_box_prompts(
                processor, image, yolo[name]["boxes_cxcywh"]
            ),
            "dino": run_box_prompts(
                processor, image, dino[name]["boxes_cxcywh"]
            ),
        }

        sample_mask_dir = mask_dir / name
        sample_mask_dir.mkdir(parents=True, exist_ok=True)
        for method, mask in predictions.items():
            save_mask(sample_mask_dir / f"{method}.png", mask)
        save_mask(sample_mask_dir / "ground_truth.png", gt)

        figure_path = output_dir / f"{index:02d}_{name}.png"
        save_figure(
            figure_path,
            config["label"],
            name,
            image,
            gt,
            predictions,
            {
                "yolo": yolo[name]["boxes_xyxy"],
                "dino": dino[name]["boxes_xyxy"],
            },
            exemplar,
        )

        row = {
            "dataset": config["label"],
            "filename": name,
            "exemplar_id": exemplar["id"],
            "text_iou": compute_iou(predictions["text"], gt),
            "union_iou": compute_iou(predictions["union"], gt),
            "exemplar_iou": compute_iou(predictions["exemplar"], gt),
            "visual_iou": compute_iou(predictions["visual"], gt),
            "dino_iou": compute_iou(predictions["dino"], gt),
            "yolo_boxes": len(yolo[name]["boxes_xyxy"]),
            "dino_boxes": len(dino[name]["boxes_xyxy"]),
            "figure": str(figure_path),
        }
        summary_rows.append(row)
        print(
            "  "
            + " | ".join(
                f"{key}={row[key + '_iou']:.3f}"
                for key in ["text", "union", "exemplar", "visual", "dino"]
            )
        )
        print("  Figure:", figure_path)

    summary_path = output_dir / "candidate_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    metadata = {
        "dataset": args.dataset,
        "sample_ids": names,
        "prompts": PROMPTS,
        "confidence_threshold": args.confidence_threshold,
        "yolo_confidence_threshold": args.yolo_conf,
        "dino_box_threshold": args.dino_box_threshold,
        "dino_text_threshold": args.dino_text_threshold,
        "maximum_boxes": args.max_boxes,
        "exemplar_id": exemplar["id"],
        "exemplar_box_xyxy": exemplar["box_xyxy"],
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("=" * 60)
    print("Candidate figures saved to:", output_dir)
    print("Summary CSV:", summary_path)
    print("=" * 60)


if __name__ == "__main__":
    main()
