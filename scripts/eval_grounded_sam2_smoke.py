import argparse
import csv
import inspect
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


SPLITS = {
    "test": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test.txt",
    "test_small": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test_small.txt",
    "test_medium": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test_medium.txt",
    "test_large": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test_large.txt",
}


def expand(path):
    return Path(os.path.expanduser(path))


def load_split(split_path):
    names = []
    with open(split_path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(Path(name).stem)
    return names


def compute_iou(pred_mask, gt_mask):
    pred = pred_mask > 0
    gt = gt_mask > 0
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / union) if union > 0 else 0.0


def detect_boxes(processor, model, image, prompt, device, box_threshold, text_threshold):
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
        results = post_process(outputs, inputs.input_ids, **kwargs)[0]
    else:
        results = post_process(outputs, **kwargs)[0]
    boxes = results["boxes"].detach().cpu().numpy()
    scores = results["scores"].detach().cpu().numpy()
    labels = results.get("labels", [])
    return boxes, scores, labels


def sam2_masks(predictor, image, boxes):
    if len(boxes) == 0:
        return None
    predictor.set_image(np.array(image.convert("RGB")))
    masks, scores, _ = predictor.predict(
        box=boxes.astype(np.float32),
        multimask_output=False,
    )
    masks = np.asarray(masks)
    if masks.ndim == 4:
        masks = masks[:, 0]
    elif masks.ndim == 2:
        masks = masks[None, :, :]
    return masks.astype(bool), np.asarray(scores).reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=sorted(SPLITS))
    parser.add_argument("--prompt", default="smoke")
    parser.add_argument("--image-dir", default="~/SAM/FoSp/data/SmokeSeg/JPEGImages")
    parser.add_argument("--gt-dir", default="~/SAM/FoSp/data/SmokeSeg/SegmentationClass")
    parser.add_argument("--out-dir", default="outputs_grounded_sam2")
    parser.add_argument("--grounding-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    parser.add_argument("--sam2-checkpoint", default="~/SAM/sam2/checkpoints/sam2.1_hiera_small.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    print("Split:", args.split)
    print("Prompt:", args.prompt)

    image_dir = expand(args.image_dir)
    gt_dir = expand(args.gt_dir)
    split_path = expand(SPLITS[args.split])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"grounded_sam2_{args.prompt.replace(' ', '_')}_{args.split}.csv"

    names = load_split(split_path)

    print("Loading GroundingDINO:", args.grounding_model)
    gd_processor = AutoProcessor.from_pretrained(args.grounding_model)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(args.grounding_model).to(device)
    gd_model.eval()

    print("Loading SAM2:", args.sam2_checkpoint)
    sam2_model = build_sam2(args.sam2_config, str(expand(args.sam2_checkpoint)), device=device)
    predictor = SAM2ImagePredictor(sam2_model)

    rows = []
    ious = []
    detected = 0
    missing = 0

    for idx, name in enumerate(names, 1):
        img_path = image_dir / f"{name}.jpg"
        gt_path = gt_dir / f"{name}.png"
        if not img_path.exists() or not gt_path.exists():
            missing += 1
            rows.append({"filename": name, "num_boxes": 0, "best_box_score": "", "iou": "", "status": "missing_file"})
            print(f"[{idx}/{len(names)}] {name} | missing")
            continue

        image = Image.open(img_path).convert("RGB")
        gt = Image.open(gt_path).convert("L")

        boxes, box_scores, labels = detect_boxes(
            gd_processor, gd_model, image, args.prompt, device, args.box_threshold, args.text_threshold
        )
        iou = 0.0
        status = "no_box"
        best_score = float(box_scores.max()) if len(box_scores) else ""

        if len(boxes) > 0:
            masks_and_scores = sam2_masks(predictor, image, boxes)
            if masks_and_scores is not None:
                masks, _ = masks_and_scores
                pred = np.any(masks, axis=0)
                pred_img = Image.fromarray((pred.astype(np.uint8) * 255)).resize(gt.size)
                iou = compute_iou(np.array(pred_img) > 0, np.array(gt) > 0)
                detected += 1
                status = "ok"

        ious.append(iou)
        rows.append({
            "filename": name,
            "prompt": args.prompt,
            "num_boxes": len(boxes),
            "best_box_score": best_score,
            "iou": iou,
            "status": status,
        })
        print(f"[{idx}/{len(names)}] {name} | boxes={len(boxes)} | IoU={iou:.4f} | {status}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "prompt", "num_boxes", "best_box_score", "iou", "status"])
        writer.writeheader()
        writer.writerows(rows)

    arr = np.asarray(ious, dtype=np.float32)
    print("==============================")
    print("CSV:", csv_path)
    print("Images:", len(names))
    print("Missing:", missing)
    print("Detected:", detected)
    print("Detection rate:", detected / len(arr) if len(arr) else 0.0)
    print("Mean IoU:", float(arr.mean()) if len(arr) else 0.0)
    print("Median IoU:", float(np.median(arr)) if len(arr) else 0.0)
    print("==============================")


if __name__ == "__main__":
    main()
