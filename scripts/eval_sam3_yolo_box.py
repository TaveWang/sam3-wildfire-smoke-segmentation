import argparse
import csv
import gc
import json
import os

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


IMAGE_DIR = os.path.expanduser("~/SAM/FoSp/data/SmokeSeg/JPEGImages")
GT_DIR = os.path.expanduser("~/SAM/FoSp/data/SmokeSeg/SegmentationClass")
DEFAULT_SPLIT = os.path.expanduser(
    "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test.txt"
)
DEFAULT_WEIGHTS = os.path.expanduser(
    "~/SAM/yolo_runs/smoke_yolov8n/weights/best.pt"
)
DEFAULT_OUT_DIR = "outputs_fosp_yolo_box"


def compute_iou(pred_mask, gt_mask):
    pred = pred_mask > 0
    gt = gt_mask > 0
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return intersection / union if union > 0 else 0.0


def load_split(split_path):
    names = []
    with open(split_path, "r", encoding="utf-8") as handle:
        for line in handle:
            name = line.strip()
            if name:
                names.append(os.path.splitext(name)[0])
    return names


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
    ).resize(gt_size)
    prediction_array = np.asarray(prediction_image) > 0
    return prediction_array, num_masks, best_score


def predict_yolo_boxes(names, args):
    valid_names = []
    image_paths = []
    predictions = {}

    for name in names:
        image_path = os.path.join(IMAGE_DIR, name + ".jpg")
        if os.path.exists(image_path):
            valid_names.append(name)
            image_paths.append(image_path)
        else:
            predictions[name] = {
                "boxes_xyxy": [],
                "boxes_cxcywh": [],
                "scores": [],
                "status": "missing_image",
            }

    print("Loading YOLO detector:", args.weights)
    detector = YOLO(args.weights)
    detector_device = 0 if torch.cuda.is_available() else "cpu"

    results = detector.predict(
        source=image_paths,
        stream=True,
        imgsz=args.imgsz,
        conf=args.yolo_conf,
        iou=args.yolo_nms_iou,
        max_det=args.max_det,
        batch=args.yolo_batch,
        device=detector_device,
        workers=args.workers,
        verbose=False,
    )

    for index, (name, result) in enumerate(
        zip(valid_names, results),
        start=1,
    ):
        height, width = result.orig_shape

        if result.boxes is None or len(result.boxes) == 0:
            boxes_xyxy = []
            scores = []
        else:
            boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy().tolist()
            scores = result.boxes.conf.detach().cpu().numpy().tolist()

        boxes_cxcywh = [
            xyxy_to_normalized_cxcywh(box, width, height)
            for box in boxes_xyxy
        ]

        predictions[name] = {
            "boxes_xyxy": boxes_xyxy,
            "boxes_cxcywh": boxes_cxcywh,
            "scores": [float(score) for score in scores],
            "status": "ok" if boxes_cxcywh else "no_yolo_box",
        }

        if index % 50 == 0 or index == len(valid_names):
            print(f"YOLO predictions: {index}/{len(valid_names)}")

    if valid_names:
        del result
    del results
    del detector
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


def evaluate_sam3(names, yolo_predictions, processor):
    rows = []
    ious = []

    for index, name in enumerate(names, start=1):
        image_path = os.path.join(IMAGE_DIR, name + ".jpg")
        gt_path = os.path.join(GT_DIR, name + ".png")
        prediction = yolo_predictions.get(name, {})
        boxes = prediction.get("boxes_cxcywh", [])
        yolo_scores = prediction.get("scores", [])

        row = {
            "filename": name,
            "num_yolo_boxes": len(boxes),
            "yolo_scores": json.dumps(yolo_scores),
            "boxes_xyxy": json.dumps(prediction.get("boxes_xyxy", [])),
            "boxes_cxcywh": json.dumps(boxes),
            "sam3_boxes_succeeded": 0,
            "total_sam3_masks": 0,
            "mean_sam3_score": "",
            "iou": 0.0,
            "detected": 0,
            "status": prediction.get("status", "missing_yolo_prediction"),
        }

        if not os.path.exists(image_path) or not os.path.exists(gt_path):
            row["status"] = "missing_file"
            rows.append(row)
            print(f"[{index}/{len(names)}] Missing file: {name}")
            continue

        image = Image.open(image_path).convert("RGB")
        gt = Image.open(gt_path).convert("L")
        gt_array = np.asarray(gt) > 0
        union_prediction = np.zeros_like(gt_array, dtype=bool)

        if not boxes:
            row["status"] = "no_yolo_box"
            rows.append(row)
            ious.append(0.0)
            print(
                f"[{index}/{len(names)}] {name} | "
                "boxes=0 IoU=0.0000 detected=0"
            )
            continue

        best_scores = []
        total_masks = 0
        succeeded = 0

        for box_index, box in enumerate(boxes, start=1):
            try:
                with torch.no_grad():
                    # Match the verified oracle-box evaluator: reset image
                    # state for each prompt to avoid prompt accumulation.
                    state = processor.set_image(image)
                    output = processor.add_geometric_prompt(
                        box=box,
                        label=True,
                        state=state,
                    )

                mask, num_masks, best_score = get_best_mask(
                    output,
                    gt.size,
                )
                total_masks += num_masks

                if best_score is not None:
                    best_scores.append(best_score)

                if mask is not None:
                    union_prediction = np.logical_or(
                        union_prediction,
                        mask,
                    )
                    succeeded += 1

            except Exception as error:
                print(
                    f"  SAM3 box error {name} box={box_index}: "
                    f"{str(error)[:160]}"
                )

        iou = compute_iou(union_prediction, gt_array)
        detected = int(union_prediction.sum() > 0)

        row.update(
            {
                "sam3_boxes_succeeded": succeeded,
                "total_sam3_masks": total_masks,
                "mean_sam3_score": (
                    float(np.mean(best_scores)) if best_scores else ""
                ),
                "iou": float(iou),
                "detected": detected,
                "status": "ok" if succeeded > 0 else "sam3_box_error",
            }
        )
        rows.append(row)
        ious.append(float(iou))

        print(
            f"[{index}/{len(names)}] {name} | "
            f"boxes={len(boxes)} "
            f"sam3_ok={succeeded} "
            f"IoU={iou:.4f} detected={detected}"
        )

    return rows, ious


def print_summary(rows, ious, split_name, csv_path):
    image_count = len(rows)
    yolo_detected = sum(row["num_yolo_boxes"] > 0 for row in rows)
    sam3_detected = sum(row["detected"] for row in rows)
    total_boxes = sum(row["num_yolo_boxes"] for row in rows)
    multi_box_images = sum(row["num_yolo_boxes"] > 1 for row in rows)

    mean_iou = float(np.mean(ious)) if ious else 0.0
    median_iou = float(np.median(ious)) if ious else 0.0

    print("\n" + "=" * 50)
    print("Finished YOLOv8n -> SAM3 evaluation")
    print("Split:", split_name)
    print("Images:", image_count)
    print("CSV saved to:", csv_path)
    print(
        f"YOLO detection rate: "
        f"{yolo_detected / image_count:.4f}"
        if image_count
        else "YOLO detection rate: 0.0000"
    )
    print(
        f"SAM3 detection rate: "
        f"{sam3_detected / image_count:.4f}"
        if image_count
        else "SAM3 detection rate: 0.0000"
    )
    print(
        f"Mean predicted boxes: "
        f"{total_boxes / image_count:.4f}"
        if image_count
        else "Mean predicted boxes: 0.0000"
    )
    print("Images with multiple predicted boxes:", multi_box_images)
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Median IoU: {median_iou:.4f}")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--yolo_conf", type=float, default=0.25)
    parser.add_argument("--yolo_nms_iou", type=float, default=0.50)
    parser.add_argument("--max_det", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--yolo_batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max_images", type=int, default=-1)
    args = parser.parse_args()

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"YOLO weights not found: {args.weights}")

    names = load_split(args.split)
    if args.max_images > 0:
        names = names[: args.max_images]

    split_name = os.path.splitext(os.path.basename(args.split))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(
        args.out_dir,
        f"sam3_yolov8n_box_{split_name}.csv",
    )

    print("Split:", args.split)
    print("Number of images:", len(names))
    print("YOLO confidence threshold:", args.yolo_conf)
    print("YOLO NMS IoU threshold:", args.yolo_nms_iou)
    print("Maximum boxes per image:", args.max_det)
    print("CSV output:", csv_path)

    yolo_predictions = predict_yolo_boxes(names, args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = build_sam3_processor(device)
    rows, ious = evaluate_sam3(names, yolo_predictions, processor)

    fieldnames = [
        "filename",
        "num_yolo_boxes",
        "yolo_scores",
        "boxes_xyxy",
        "boxes_cxcywh",
        "sam3_boxes_succeeded",
        "total_sam3_masks",
        "mean_sam3_score",
        "iou",
        "detected",
        "status",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print_summary(rows, ious, split_name, csv_path)


if __name__ == "__main__":
    main()
