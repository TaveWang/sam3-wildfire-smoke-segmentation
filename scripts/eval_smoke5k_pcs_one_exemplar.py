import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


DEFAULT_TEST_SPLIT = "~/SAM/Smoke5K/SMOKE5K/test.txt"
DEFAULT_TEST_IMAGE_DIR = "~/SAM/Smoke5K/SMOKE5K/test/img"
DEFAULT_TEST_GT_DIR = "~/SAM/Smoke5K/SMOKE5K/test/gt_"
DEFAULT_EXEMPLAR_IMAGE_DIR = "~/SAM/Smoke5K/SMOKE5K/train/img"
DEFAULT_EXEMPLAR_GT_DIR = "~/SAM/Smoke5K/SMOKE5K/train/gt"
DEFAULT_OUT_DIR = "outputs_smoke5k_pcs_one_exemplar_5050"


def expand(path):
    return Path(os.path.expanduser(path))


def read_split(path):
    with path.open("r", encoding="utf-8") as handle:
        return [Path(line.strip().split()[0]).stem for line in handle if line.strip()]


def find_file(directory, stem, suffixes):
    for suffix in suffixes:
        path = directory / f"{stem}{suffix}"
        if path.exists():
            return path
    return None


def largest_component_box(mask):
    binary = (mask > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return None

    component_stats = stats[1:]
    index = int(np.argmax(component_stats[:, cv2.CC_STAT_AREA]))
    x = int(component_stats[index, cv2.CC_STAT_LEFT])
    y = int(component_stats[index, cv2.CC_STAT_TOP])
    width = int(component_stats[index, cv2.CC_STAT_WIDTH])
    height = int(component_stats[index, cv2.CC_STAT_HEIGHT])
    area = int(component_stats[index, cv2.CC_STAT_AREA])
    total_area = int(binary.sum())

    return {
        "xyxy": [x, y, x + width, y + height],
        "area": area,
        "total_area": total_area,
        "largest_fraction": area / total_area if total_area else 0.0,
    }


def select_exemplar(args):
    image_dir = expand(args.exemplar_image_dir)
    gt_dir = expand(args.exemplar_gt_dir)

    if args.exemplar_id:
        candidates = [args.exemplar_id]
    else:
        candidates = sorted(path.stem for path in image_dir.glob("*.jpg"))

    best = None
    target_ratio = args.exemplar_area_ratio

    for name in candidates:
        image_path = find_file(image_dir, name, [".jpg", ".jpeg", ".png"])
        gt_path = find_file(gt_dir, name, [".png", ".jpg"])
        if image_path is None or gt_path is None:
            continue

        mask = np.asarray(Image.open(gt_path).convert("L")) > 0
        component = largest_component_box(mask)
        if component is None:
            continue

        ratio = component["area"] / mask.size
        if args.exemplar_id is None:
            if not 0.02 <= ratio <= 0.12:
                continue
            if component["largest_fraction"] < 0.98:
                continue

        score = abs(ratio - target_ratio)
        record = {
            "id": name,
            "image_path": image_path,
            "gt_path": gt_path,
            "box_xyxy": component["xyxy"],
            "area_ratio": ratio,
            "largest_fraction": component["largest_fraction"],
            "selection_score": score,
        }
        if best is None or score < best["selection_score"]:
            best = record

    if best is None:
        raise RuntimeError("Could not find a valid Smoke5K training exemplar")
    return best


def make_composite(exemplar_image, exemplar_box, test_image, panel_size):
    # Both images occupy one full, equally sized half of the SAM3 input.
    exemplar_resized = exemplar_image.resize(
        (panel_size, panel_size), Image.Resampling.BILINEAR
    )
    target_resized = test_image.resize(
        (panel_size, panel_size), Image.Resampling.BILINEAR
    )
    canvas = Image.new("RGB", (2 * panel_size, panel_size))
    canvas.paste(exemplar_resized, (0, 0))
    canvas.paste(target_resized, (panel_size, 0))

    scale_x = panel_size / exemplar_image.width
    scale_y = panel_size / exemplar_image.height
    x1, y1, x2, y2 = exemplar_box
    mapped_box = [
        x1 * scale_x,
        y1 * scale_y,
        x2 * scale_x,
        y2 * scale_y,
    ]

    box_width = max(mapped_box[2] - mapped_box[0], 1.0)
    box_height = max(mapped_box[3] - mapped_box[1], 1.0)
    normalized_box = [
        ((mapped_box[0] + mapped_box[2]) / 2.0) / (2 * panel_size),
        ((mapped_box[1] + mapped_box[3]) / 2.0) / panel_size,
        box_width / (2 * panel_size),
        box_height / panel_size,
    ]
    target_layout = {
        "roi": [panel_size, 0, 2 * panel_size, panel_size],
        "width": panel_size,
        "height": panel_size,
    }
    return canvas, normalized_box, mapped_box, target_layout


def build_processor(device, confidence_threshold, canvas_size):
    bpe_path = os.path.join(
        os.path.dirname(sam3.__file__),
        "assets",
        "bpe_simple_vocab_16e6.txt.gz",
    )
    print("Loading SAM3 model...")
    model = build_sam3_image_model(bpe_path=bpe_path)
    model = model.to(device).float()
    model.eval()
    return Sam3Processor(
        model,
        resolution=canvas_size,
        confidence_threshold=confidence_threshold,
    )


def extract_target_prediction(output, target_layout, original_size):
    x1, y1, x2, y2 = target_layout["roi"]
    if "masks" not in output or output["masks"].shape[0] == 0:
        return np.zeros(original_size[::-1], dtype=bool), 0, 0

    masks = output["masks"].detach().cpu().numpy()[:, 0] > 0
    target_masks = []
    for mask in masks:
        crop = mask[y1:y2, x1:x2]
        if crop.any():
            target_masks.append(crop)

    if not target_masks:
        return np.zeros(original_size[::-1], dtype=bool), int(len(masks)), 0

    union = np.logical_or.reduce(target_masks)
    prediction = Image.fromarray(union.astype(np.uint8) * 255).resize(
        original_size,
        Image.Resampling.NEAREST,
    )
    return np.asarray(prediction) > 0, int(len(masks)), len(target_masks)


def compute_iou(prediction, ground_truth):
    intersection = np.logical_and(prediction, ground_truth).sum()
    union = np.logical_or(prediction, ground_truth).sum()
    return float(intersection / union) if union else 0.0


def save_preview(path, composite, mapped_box, target_layout, prediction, gt):
    preview = composite.copy()
    draw = ImageDraw.Draw(preview)
    draw.rectangle(mapped_box, outline=(0, 255, 255), width=4)
    divider_x = target_layout["roi"][0]
    draw.line(
        [(divider_x, 0), (divider_x, preview.height)],
        fill=(255, 255, 255),
        width=2,
    )

    x1, y1, x2, y2 = target_layout["roi"]
    target_width = x2 - x1
    target_height = y2 - y1
    pred_small = Image.fromarray(prediction.astype(np.uint8) * 255).resize(
        (target_width, target_height), Image.Resampling.NEAREST
    )
    gt_small = Image.fromarray(gt.astype(np.uint8) * 255).resize(
        (target_width, target_height), Image.Resampling.NEAREST
    )
    pred_array = np.asarray(pred_small) > 0
    gt_array = np.asarray(gt_small) > 0

    overlay = np.asarray(preview).copy()
    target = overlay[y1:y2, x1:x2]
    correct = np.logical_and(pred_array, gt_array)
    extra = np.logical_and(pred_array, np.logical_not(gt_array))
    missed = np.logical_and(gt_array, np.logical_not(pred_array))
    target[correct] = (0, 210, 120)
    target[extra] = (230, 50, 150)
    target[missed] = (255, 150, 0)
    Image.fromarray(overlay).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-split", default=DEFAULT_TEST_SPLIT)
    parser.add_argument("--test-image-dir", default=DEFAULT_TEST_IMAGE_DIR)
    parser.add_argument("--test-gt-dir", default=DEFAULT_TEST_GT_DIR)
    parser.add_argument("--exemplar-image-dir", default=DEFAULT_EXEMPLAR_IMAGE_DIR)
    parser.add_argument("--exemplar-gt-dir", default=DEFAULT_EXEMPLAR_GT_DIR)
    parser.add_argument("--exemplar-id", default=None)
    parser.add_argument("--exemplar-area-ratio", type=float, default=0.06)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--panel-size", type=int, default=512)
    parser.add_argument("--sam3-resolution", type=int, default=1008)
    parser.add_argument("--confidence-threshold", type=float, default=0.50)
    parser.add_argument("--max-images", type=int, default=-1)
    parser.add_argument("--save-previews", type=int, default=5)
    args = parser.parse_args()

    names = read_split(expand(args.test_split))
    if args.max_images > 0:
        names = names[: args.max_images]

    exemplar = select_exemplar(args)
    exemplar_image = Image.open(exemplar["image_path"]).convert("RGB")
    out_dir = Path(args.out_dir)
    preview_dir = out_dir / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "pcs_one_exemplar_smoke5k.csv"

    exemplar_summary = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in exemplar.items()
    }
    (out_dir / "exemplar.json").write_text(
        json.dumps(exemplar_summary, indent=2), encoding="utf-8"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    print("Protocol: direct 50/50 horizontal concatenation")
    print("Test images:", len(names))
    print("Exemplar ID:", exemplar["id"])
    print("Exemplar box xyxy:", exemplar["box_xyxy"])
    print("Exemplar smoke area ratio:", f"{exemplar['area_ratio']:.4f}")
    print("Panel size:", args.panel_size)
    print("Composite size:", f"{2 * args.panel_size}x{args.panel_size}")
    print("Confidence threshold:", args.confidence_threshold)
    print("CSV:", csv_path)

    processor = build_processor(
        device,
        args.confidence_threshold,
        args.sam3_resolution,
    )
    image_dir = expand(args.test_image_dir)
    gt_dir = expand(args.test_gt_dir)
    rows = []
    ious = []

    for index, name in enumerate(names, start=1):
        image_path = find_file(image_dir, name, [".jpg", ".jpeg", ".png"])
        gt_path = find_file(gt_dir, name, [".png", ".jpg"])
        if image_path is None or gt_path is None:
            rows.append({
                "filename": name,
                "exemplar_id": exemplar["id"],
                "num_masks": 0,
                "num_target_masks": 0,
                "iou": 0.0,
                "detected": 0,
                "status": "missing_file",
            })
            ious.append(0.0)
            continue

        test_image = Image.open(image_path).convert("RGB")
        gt = np.asarray(Image.open(gt_path).convert("L")) > 0
        composite, box, mapped_box, target_layout = make_composite(
            exemplar_image,
            exemplar["box_xyxy"],
            test_image,
            args.panel_size,
        )

        try:
            with torch.no_grad():
                state = processor.set_image(composite)
                if hasattr(processor, "reset_all_prompts"):
                    processor.reset_all_prompts(state)
                output = processor.add_geometric_prompt(
                    box=box,
                    label=True,
                    state=state,
                )
            prediction, num_masks, num_target_masks = extract_target_prediction(
                output,
                target_layout,
                test_image.size,
            )
            iou = compute_iou(prediction, gt)
            detected = int(prediction.any())
            status = "ok" if detected else "no_target_mask"
        except Exception as error:
            print(f"  PCS error {name}: {str(error)[:160]}")
            prediction = np.zeros_like(gt, dtype=bool)
            num_masks = 0
            num_target_masks = 0
            iou = 0.0
            detected = 0
            status = "error"

        if index <= args.save_previews:
            save_preview(
                preview_dir / f"{index:03d}_{name}.png",
                composite,
                mapped_box,
                target_layout,
                prediction,
                gt,
            )

        rows.append({
            "filename": name,
            "exemplar_id": exemplar["id"],
            "num_masks": num_masks,
            "num_target_masks": num_target_masks,
            "iou": iou,
            "detected": detected,
            "status": status,
        })
        ious.append(iou)
        print(
            f"[{index}/{len(names)}] {name} | masks={num_masks} "
            f"target_masks={num_target_masks} IoU={iou:.4f} "
            f"detected={detected}"
        )

    fieldnames = [
        "filename",
        "exemplar_id",
        "num_masks",
        "num_target_masks",
        "iou",
        "detected",
        "status",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    values = np.asarray(ious, dtype=np.float32)
    count = len(values)
    detections = np.asarray([int(row["detected"]) for row in rows], dtype=np.int32)
    print("=" * 54)
    print("Finished SAM3 PCS with one visual exemplar")
    print("Target dataset: Smoke5K test")
    print("Exemplar source: Smoke5K train")
    print("Layout: direct 50/50 horizontal concatenation")
    print("Images:", count)
    print("Exemplar ID:", exemplar["id"])
    print("CSV saved to:", csv_path)
    print("Detection rate:", f"{detections.mean():.4f}" if count else "0.0000")
    print("IoU > 0 rate:", f"{np.mean(values > 0):.4f}" if count else "0.0000")
    print("Mean IoU:", f"{values.mean():.4f}" if count else "0.0000")
    print("Median IoU:", f"{np.median(values):.4f}" if count else "0.0000")
    print(
        "IoU >= 0.5:",
        f"{int((values >= 0.5).sum())}/{count} "
        f"({100.0 * np.mean(values >= 0.5):.2f}%)" if count else "0/0 (0.00%)",
    )
    print("=" * 54)


if __name__ == "__main__":
    main()
