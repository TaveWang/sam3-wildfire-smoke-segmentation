import argparse
import csv
import gc
import inspect
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


DEFAULT_SPLIT = "~/SAM/Smoke5K/SMOKE5K/test.txt"
DEFAULT_IMAGE_DIR = "~/SAM/Smoke5K/SMOKE5K/test/img"
DEFAULT_GT_DIR = "~/SAM/Smoke5K/SMOKE5K/test/gt_"
DEFAULT_OUT_DIR = "outputs_smoke5k_groundingdino_sam3"


def expand(path):
    return Path(os.path.expanduser(path))


def load_split(split_path):
    with open(split_path, "r", encoding="utf-8") as handle:
        return [Path(line.strip()).stem for line in handle if line.strip()]


def compute_iou(pred_mask, gt_mask):
    pred = pred_mask > 0
    gt = gt_mask > 0
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(intersection / union) if union > 0 else 0.0


def xyxy_to_normalized_cxcywh(box, width, height):
    x1, y1, x2, y2 = [float(value) for value in box]
    x1 = float(np.clip(x1, 0.0, width))
    y1 = float(np.clip(y1, 0.0, height))
    x2 = float(np.clip(x2, 0.0, width))
    y2 = float(np.clip(y2, 0.0, height))

    box_width = max(x2 - x1, 1.0)
    box_height = max(y2 - y1, 1.0)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    return [
        float(np.clip(center_x / width, 0.0, 1.0)),
        float(np.clip(center_y / height, 0.0, 1.0)),
        float(np.clip(box_width / width, 0.001, 1.0)),
        float(np.clip(box_height / height, 0.001, 1.0)),
    ]


def detect_boxes(
    processor,
    model,
    image,
    prompt,
    device,
    box_threshold,
    text_threshold,
):
    text = prompt if prompt.endswith(".") else prompt + "."
    inputs = processor(images=image, text=text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    post_process = processor.post_process_grounded_object_detection
    params = inspect.signature(post_process).parameters
    kwargs = {}

    if "box_threshold" in params:
        kwargs["box_threshold"] = box_threshold
    elif "threshold" in params:
        kwargs["threshold"] = box_threshold
    if "text_threshold" in params:
        kwargs["text_threshold"] = text_threshold
    if "target_sizes" in params:
        kwargs["target_sizes"] = [image.size[::-1]]

    if "input_ids" in params:
        result = post_process(outputs, inputs.input_ids, **kwargs)[0]
    else:
        result = post_process(outputs, **kwargs)[0]

    boxes = result["boxes"].detach().cpu().numpy()
    scores = result["scores"].detach().cpu().numpy()
    return boxes, scores


def predict_grounding_boxes(names, args, device):
    image_dir = expand(args.image_dir)
    predictions = {}

    print("Loading GroundingDINO:", args.grounding_model)
    processor = AutoProcessor.from_pretrained(args.grounding_model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.grounding_model
    ).to(device)
    model.eval()

    for index, name in enumerate(names, start=1):
        image_path = image_dir / f"{name}.jpg"

        if not image_path.exists():
            predictions[name] = {
                "boxes_xyxy": [],
                "boxes_cxcywh": [],
                "scores": [],
                "status": "missing_image",
            }
            print(f"[{index}/{len(names)}] GroundingDINO | {name} | missing")
            continue

        image = Image.open(image_path).convert("RGB")
        boxes, scores = detect_boxes(
            processor,
            model,
            image,
            args.prompt,
            device,
            args.box_threshold,
            args.text_threshold,
        )

        if len(scores):
            order = np.argsort(scores)[::-1]
            if args.max_boxes > 0:
                order = order[: args.max_boxes]
            boxes = boxes[order]
            scores = scores[order]

        width, height = image.size
        boxes_xyxy = boxes.tolist()
        boxes_cxcywh = [
            xyxy_to_normalized_cxcywh(box, width, height)
            for box in boxes_xyxy
        ]

        predictions[name] = {
            "boxes_xyxy": boxes_xyxy,
            "boxes_cxcywh": boxes_cxcywh,
            "scores": [float(score) for score in scores],
            "status": "ok" if boxes_cxcywh else "no_grounding_box",
        }

        print(
            f"[{index}/{len(names)}] GroundingDINO | {name} | "
            f"boxes={len(boxes_cxcywh)}"
        )

    del model
    del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions


def build_sam3_processor(device):
    bpe_path = os.path.join(
        os.path.dirname(sam3.__file__),
        "assets",
        "bpe_simple_vocab_16e6.txt.gz",
    )

    print("Loading SAM3 model...")
    model = build_sam3_image_model(bpe_path=bpe_path)
    model = model.to(device).float()
    model.eval()
    return Sam3Processor(model)


def get_best_mask(output, gt_size):
    if "masks" not in output or output["masks"].shape[0] <= 0:
        return None, 0, None

    masks = output["masks"].detach().cpu().numpy()
    num_masks = masks.shape[0]

    if "scores" in output:
        scores = output["scores"].detach().cpu().numpy()
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])
    else:
        best_index = 0
        best_score = None

    prediction = masks[best_index, 0] > 0
    prediction_image = Image.fromarray(
        prediction.astype(np.uint8) * 255
    ).resize(gt_size, resample=Image.Resampling.NEAREST)
    return np.asarray(prediction_image) > 0, num_masks, best_score


def evaluate_sam3(names, grounding_predictions, args, processor):
    image_dir = expand(args.image_dir)
    gt_dir = expand(args.gt_dir)
    rows = []
    ious = []
    grounding_detected = 0
    sam3_detected = 0
    multi_box_images = 0
    total_boxes = 0

    for index, name in enumerate(names, start=1):
        image_path = image_dir / f"{name}.jpg"
        gt_path = gt_dir / f"{name}.png"
        prediction = grounding_predictions.get(name, {})
        boxes = prediction.get("boxes_cxcywh", [])
        box_scores = prediction.get("scores", [])

        if not image_path.exists() or not gt_path.exists():
            rows.append({
                "filename": name,
                "prompt": args.prompt,
                "num_boxes": 0,
                "sam3_ok": 0,
                "best_box_score": "",
                "iou": 0.0,
                "detected": 0,
                "status": "missing_file",
                "boxes_cxcywh": "[]",
            })
            ious.append(0.0)
            print(f"[{index}/{len(names)}] {name} | missing")
            continue

        image = Image.open(image_path).convert("RGB")
        gt = Image.open(gt_path).convert("L")
        gt_array = np.asarray(gt) > 0
        union_prediction = np.zeros_like(gt_array, dtype=bool)
        sam3_ok = 0

        total_boxes += len(boxes)
        grounding_detected += int(len(boxes) > 0)
        multi_box_images += int(len(boxes) > 1)

        for box_index, box in enumerate(boxes):
            try:
                with torch.no_grad():
                    state = processor.set_image(image)
                    output = processor.add_geometric_prompt(
                        box=box,
                        label=True,
                        state=state,
                    )

                mask, _, _ = get_best_mask(output, gt.size)
                if mask is not None:
                    union_prediction = np.logical_or(union_prediction, mask)
                    sam3_ok += 1
            except Exception as error:
                print(
                    f"  SAM3 box error {name} box={box_index + 1}: "
                    f"{str(error)[:120]}"
                )

        iou = compute_iou(union_prediction, gt_array)
        detected = int(union_prediction.sum() > 0)
        sam3_detected += detected
        ious.append(iou)

        if len(boxes) == 0:
            status = "no_grounding_box"
        elif sam3_ok == 0:
            status = "no_sam3_mask"
        else:
            status = "ok"

        rows.append({
            "filename": name,
            "prompt": args.prompt,
            "num_boxes": len(boxes),
            "sam3_ok": sam3_ok,
            "best_box_score": max(box_scores) if box_scores else "",
            "iou": iou,
            "detected": detected,
            "status": status,
            "boxes_cxcywh": json.dumps(boxes),
        })

        print(
            f"[{index}/{len(names)}] {name} | boxes={len(boxes)} "
            f"sam3_ok={sam3_ok} IoU={iou:.4f} detected={detected}"
        )

    return {
        "rows": rows,
        "ious": np.asarray(ious, dtype=np.float32),
        "grounding_detected": grounding_detected,
        "sam3_detected": sam3_detected,
        "multi_box_images": multi_box_images,
        "total_boxes": total_boxes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--gt-dir", default=DEFAULT_GT_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--prompt", default="smoke")
    parser.add_argument(
        "--grounding-model",
        default="IDEA-Research/grounding-dino-tiny",
    )
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--max-boxes", type=int, default=8)
    parser.add_argument("--max-images", type=int, default=-1)
    args = parser.parse_args()

    names = load_split(expand(args.split))
    if args.max_images > 0:
        names = names[: args.max_images]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "groundingdino_sam3_smoke5k.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)
    print("Split:", expand(args.split))
    print("Images:", len(names))
    print("Prompt:", args.prompt)
    print("Box threshold:", args.box_threshold)
    print("Text threshold:", args.text_threshold)
    print("Maximum boxes per image:", args.max_boxes)
    print("CSV:", csv_path)

    grounding_predictions = predict_grounding_boxes(names, args, device)
    processor = build_sam3_processor(device)
    metrics = evaluate_sam3(names, grounding_predictions, args, processor)

    fieldnames = [
        "filename",
        "prompt",
        "num_boxes",
        "sam3_ok",
        "best_box_score",
        "iou",
        "detected",
        "status",
        "boxes_cxcywh",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics["rows"])

    count = len(names)
    ious = metrics["ious"]
    print("=" * 50)
    print("Finished GroundingDINO -> SAM3 evaluation")
    print("Images:", count)
    print("CSV saved to:", csv_path)
    print(
        "GroundingDINO detection rate:",
        f"{metrics['grounding_detected'] / count:.4f}" if count else "0.0000",
    )
    print(
        "SAM3 detection rate:",
        f"{metrics['sam3_detected'] / count:.4f}" if count else "0.0000",
    )
    print(
        "Mean predicted boxes:",
        f"{metrics['total_boxes'] / count:.4f}" if count else "0.0000",
    )
    print("Images with multiple predicted boxes:", metrics["multi_box_images"])
    print("Mean IoU:", f"{float(ious.mean()):.4f}" if len(ious) else "0.0000")
    print(
        "Median IoU:",
        f"{float(np.median(ious)):.4f}" if len(ious) else "0.0000",
    )
    print("=" * 50)


if __name__ == "__main__":
    main()
