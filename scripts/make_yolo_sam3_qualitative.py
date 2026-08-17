import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image

from eval_sam3_yolo_box import build_sam3_processor
from eval_sam3_yolo_box import compute_iou
from eval_sam3_yolo_box import get_best_mask
from eval_sam3_yolo_box import xyxy_to_normalized_cxcywh


DEFAULT_DATA_ROOT = Path.home() / "SAM/FoSp/data/SmokeSeg"
DEFAULT_CSV = Path(
    "outputs_fosp_yolo_box/sam3_yolov8n_box_test.csv"
)
DEFAULT_OUT_DIR = Path(
    "outputs_fosp_yolo_box/qualitative_yolo_sam3"
)

BOX_COLORS = ("#00A6A6", "#F28E2B", "#7B61FF", "#E15759")
GT_COLOR = np.array([235, 70, 82], dtype=np.float32)
PRED_COLOR = np.array([0, 166, 166], dtype=np.float32)


def read_rows(csv_path):
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    parsed = {}
    for row in rows:
        row["iou"] = float(row["iou"])
        row["num_yolo_boxes"] = int(row["num_yolo_boxes"])
        row["detected"] = int(row["detected"])
        row["boxes_xyxy"] = json.loads(row["boxes_xyxy"])
        row["yolo_scores"] = json.loads(row["yolo_scores"])
        parsed[row["filename"]] = row
    return parsed


def read_split(path):
    return {
        Path(line.strip()).stem
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def choose_representative(rows, names, used):
    candidates = [
        row
        for name, row in rows.items()
        if name in names
        and name not in used
        and row["detected"] == 1
        and row["num_yolo_boxes"] == 1
    ]
    if not candidates:
        raise RuntimeError("No representative detected sample was found.")

    median_iou = float(np.median([row["iou"] for row in candidates]))
    return min(
        candidates,
        key=lambda row: (
            abs(row["iou"] - median_iou),
            row["filename"],
        ),
    )


def choose_multi_box_case(rows, used):
    candidates = [
        row
        for row in rows.values()
        if row["filename"] not in used
        and row["num_yolo_boxes"] > 1
        and row["detected"] == 1
    ]
    if not candidates:
        raise RuntimeError("No multi-box sample was found.")

    median_iou = float(np.median([row["iou"] for row in candidates]))
    return min(
        candidates,
        key=lambda row: (
            abs(row["iou"] - median_iou),
            -row["num_yolo_boxes"],
            row["filename"],
        ),
    )


def select_samples(rows, split_root, explicit_names):
    if explicit_names:
        selected = []
        for name in explicit_names:
            if name not in rows:
                raise KeyError(f"Sample is absent from CSV: {name}")
            selected.append(("Selected", rows[name]))
        return selected

    split_files = {
        "Small smoke": split_root / "test_small.txt",
        "Medium smoke": split_root / "test_medium.txt",
        "Large smoke": split_root / "test_large.txt",
    }

    selected = []
    used = set()
    for label, split_path in split_files.items():
        row = choose_representative(rows, read_split(split_path), used)
        selected.append((label, row))
        used.add(row["filename"])

    multi_row = choose_multi_box_case(rows, used)
    selected.append(("Multi-box case", multi_row))
    return selected


def overlay_mask(image, mask, color, alpha=0.48):
    output = np.asarray(image).astype(np.float32).copy()
    output[mask] = (
        output[mask] * (1.0 - alpha) + color * alpha
    )
    return np.clip(output, 0, 255).astype(np.uint8)


def make_error_map(image, prediction, ground_truth):
    output = np.asarray(image).astype(np.float32) * 0.44
    true_positive = np.logical_and(prediction, ground_truth)
    false_positive = np.logical_and(prediction, ~ground_truth)
    false_negative = np.logical_and(~prediction, ground_truth)

    output[true_positive] = [37, 180, 112]
    output[false_positive] = [206, 72, 166]
    output[false_negative] = [245, 166, 35]
    return np.clip(output, 0, 255).astype(np.uint8)


def draw_boxes(axis, image, boxes, scores):
    axis.imshow(image)
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = [float(value) for value in box]
        color = BOX_COLORS[index % len(BOX_COLORS)]
        rectangle = Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            linewidth=2.2,
            edgecolor=color,
        )
        axis.add_patch(rectangle)
        score = scores[index] if index < len(scores) else None
        if score is not None:
            axis.text(
                x1 + 3,
                max(y1 - 5, 14),
                f"{score:.2f}",
                color="white",
                fontsize=8,
                fontweight="bold",
                bbox={
                    "facecolor": color,
                    "edgecolor": "none",
                    "pad": 1.5,
                    "alpha": 0.94,
                },
            )


def predict_from_boxes(processor, image, gt_size, boxes_xyxy):
    width, height = image.size
    union_prediction = np.zeros(
        (gt_size[1], gt_size[0]),
        dtype=bool,
    )

    for box_xyxy in boxes_xyxy:
        box = xyxy_to_normalized_cxcywh(
            box_xyxy,
            width,
            height,
        )
        with torch.no_grad():
            state = processor.set_image(image)
            output = processor.add_geometric_prompt(
                box=box,
                label=True,
                state=state,
            )
        mask, _, _ = get_best_mask(output, gt_size)
        if mask is not None:
            union_prediction = np.logical_or(
                union_prediction,
                mask,
            )
    return union_prediction


def render_row(
    axes,
    label,
    row,
    processor,
    image_dir,
    mask_dir,
):
    name = row["filename"]
    image = Image.open(image_dir / f"{name}.jpg").convert("RGB")
    gt_image = Image.open(mask_dir / f"{name}.png").convert("L")
    ground_truth = np.asarray(gt_image) > 0
    boxes = row["boxes_xyxy"]
    scores = row["yolo_scores"]

    prediction = predict_from_boxes(
        processor,
        image,
        gt_image.size,
        boxes,
    )
    iou = compute_iou(prediction, ground_truth)

    axes[0].imshow(image)
    draw_boxes(axes[1], image, boxes, scores)
    axes[2].imshow(
        overlay_mask(image, ground_truth, GT_COLOR)
    )
    axes[3].imshow(
        overlay_mask(image, prediction, PRED_COLOR)
    )
    axes[4].imshow(
        make_error_map(image, prediction, ground_truth)
    )

    axes[0].set_ylabel(
        f"{label}\nIoU {iou:.3f}",
        fontsize=10,
        fontweight="bold",
        labelpad=9,
    )
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#D5DAE2")
            spine.set_linewidth(0.8)

    return {
        "category": label,
        "filename": name,
        "num_yolo_boxes": len(boxes),
        "csv_iou": row["iou"],
        "rendered_iou": float(iou),
    }


def save_figure(fig, path):
    fig.savefig(
        path,
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--data_root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
    )
    parser.add_argument(
        "--samples",
        default="",
        help="Optional comma-separated image IDs.",
    )
    args = parser.parse_args()

    image_dir = args.data_root / "JPEGImages"
    mask_dir = args.data_root / "SegmentationClass"
    split_root = (
        args.data_root / "SmokeSeg_ImageSets/Segmentation"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.csv)
    explicit_names = [
        item.strip()
        for item in args.samples.split(",")
        if item.strip()
    ]
    selected = select_samples(
        rows,
        split_root,
        explicit_names,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = build_sam3_processor(device)

    column_titles = (
        "Input image",
        "YOLOv8n boxes",
        "Ground truth",
        "YOLOv8n + SAM3",
        "Error map",
    )

    summary_rows = []
    combined_fig, combined_axes = plt.subplots(
        len(selected),
        len(column_titles),
        figsize=(15.2, 3.0 * len(selected)),
        constrained_layout=True,
    )
    if len(selected) == 1:
        combined_axes = np.expand_dims(combined_axes, axis=0)

    for column, title in enumerate(column_titles):
        combined_axes[0, column].set_title(
            title,
            fontsize=11,
            fontweight="bold",
            pad=7,
        )

    for row_index, (label, row) in enumerate(selected):
        summary = render_row(
            combined_axes[row_index],
            label,
            row,
            processor,
            image_dir,
            mask_dir,
        )
        summary_rows.append(summary)

        individual_fig, individual_axes = plt.subplots(
            1,
            len(column_titles),
            figsize=(15.2, 3.1),
            constrained_layout=True,
        )
        for column, title in enumerate(column_titles):
            individual_axes[column].set_title(
                title,
                fontsize=11,
                fontweight="bold",
                pad=7,
            )
        render_row(
            individual_axes,
            label,
            row,
            processor,
            image_dir,
            mask_dir,
        )
        output_name = (
            f"{row_index + 1:02d}_"
            f"{label.lower().replace(' ', '_').replace('-', '_')}.png"
        )
        save_figure(
            individual_fig,
            args.out_dir / output_name,
        )
        print(
            f"Saved {output_name}: {row['filename']} "
            f"IoU={summary['rendered_iou']:.4f}"
        )

    combined_fig.text(
        0.5,
        0.003,
        "Error map: green = true positive, "
        "magenta = false positive, orange = false negative.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#4C5564",
    )
    combined_path = (
        args.out_dir / "yolov8n_sam3_qualitative_grid.png"
    )
    save_figure(combined_fig, combined_path)

    summary_path = args.out_dir / "selected_samples.csv"
    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "category",
                "filename",
                "num_yolo_boxes",
                "csv_iou",
                "rendered_iou",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nQualitative figures saved to:", args.out_dir)
    print("Combined figure:", combined_path)
    print("Selection summary:", summary_path)


if __name__ == "__main__":
    main()
