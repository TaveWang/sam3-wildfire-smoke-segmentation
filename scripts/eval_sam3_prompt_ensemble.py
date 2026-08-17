import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


SPLITS = {
    "test": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test.txt",
    "test_small": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test_small.txt",
    "test_medium": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test_medium.txt",
    "test_large": "~/SAM/FoSp/data/SmokeSeg/SmokeSeg_ImageSets/Segmentation/test_large.txt",
}

DEFAULT_PROMPTS = [
    "smoke",
    "wildfire smoke",
    "white smoke",
    "black smoke",
    "smoke plume",
    "fire smoke",
]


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


def run_sam3_prompt(processor, image, gt_size, prompt):
    state = processor.set_image(image)
    output = processor.set_text_prompt(state=state, prompt=prompt)

    if "masks" not in output or output["masks"].shape[0] == 0:
        return None, 0, ""

    masks = output["masks"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy() if "scores" in output else None

    if scores is not None and len(scores) > 0:
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
    else:
        best_idx = 0
        best_score = ""

    pred = masks[best_idx, 0] > 0
    pred_img = Image.fromarray((pred.astype(np.uint8) * 255)).resize(gt_size)
    return np.array(pred_img) > 0, int(masks.shape[0]), best_score


def summarize(rows, key):
    ious = np.array([float(r[key]) for r in rows], dtype=np.float32)
    detected = sum(1 for r in rows if r[f"{key}_detected"] == "1")
    return {
        "method": key,
        "images": len(rows),
        "detected": detected,
        "detection_rate": detected / len(rows) if rows else 0.0,
        "mean_iou": float(ious.mean()) if len(ious) else 0.0,
        "median_iou": float(np.median(ious)) if len(ious) else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=sorted(SPLITS))
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    parser.add_argument("--image-dir", default="~/SAM/FoSp/data/SmokeSeg/JPEGImages")
    parser.add_argument("--gt-dir", default="~/SAM/FoSp/data/SmokeSeg/SegmentationClass")
    parser.add_argument("--out-dir", default="outputs_sam3_prompt_ensemble")
    parser.add_argument("--checkpoint", default="~/SAM/sam3/checkpoints/sam3.pt")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    print("Split:", args.split)
    print("Prompts:", args.prompts)

    image_dir = expand(args.image_dir)
    gt_dir = expand(args.gt_dir)
    split_path = expand(SPLITS[args.split])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_suffix = ""
    if args.num_shards > 1:
        if not 0 <= args.shard_index < args.num_shards:
            raise ValueError("--shard-index must be in [0, --num-shards)")
        shard_suffix = f"_shard{args.shard_index:02d}_of_{args.num_shards:02d}"

    rows_csv = out_dir / f"sam3_prompt_ensemble_{args.split}{shard_suffix}.csv"
    summary_csv = out_dir / f"sam3_prompt_ensemble_{args.split}{shard_suffix}_summary.csv"

    bpe_path = os.path.join(
        os.path.dirname(sam3.__file__),
        "assets",
        "bpe_simple_vocab_16e6.txt.gz",
    )

    print("Loading SAM3 model...")
    model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=str(expand(args.checkpoint)),
        load_from_HF=False,
    )
    model = model.to(device).float()
    model.eval()
    processor = Sam3Processor(model, confidence_threshold=args.confidence_threshold)

    all_names = load_split(split_path)
    names = all_names[args.shard_index :: args.num_shards]
    print(f"Shard: {args.shard_index}/{args.num_shards}")
    print(f"Images in full split: {len(all_names)}")
    print(f"Images in this shard: {len(names)}")
    prompt_keys = [p.replace(" ", "_") for p in args.prompts]
    method_keys = prompt_keys + ["ensemble_majority", "ensemble_union", "ensemble_mean_033"]

    rows = []
    for idx, name in enumerate(names, 1):
        img_path = image_dir / f"{name}.jpg"
        gt_path = gt_dir / f"{name}.png"

        row = {"filename": name}
        for key in method_keys:
            row[key] = 0.0
            row[f"{key}_detected"] = "0"

        if not img_path.exists() or not gt_path.exists():
            row["status"] = "missing_file"
            rows.append(row)
            print(f"[{idx}/{len(names)}] {name} | missing")
            continue

        image = Image.open(img_path).convert("RGB")
        gt = Image.open(gt_path).convert("L")
        gt_np = np.array(gt) > 0

        pred_masks = []
        detected_prompts = 0

        for prompt, key in zip(args.prompts, prompt_keys):
            pred, n_masks, best_score = run_sam3_prompt(processor, image, gt.size, prompt)
            row[f"{key}_num_masks"] = n_masks
            row[f"{key}_best_score"] = best_score

            if pred is None:
                pred = np.zeros_like(gt_np, dtype=bool)
            else:
                row[f"{key}_detected"] = "1"
                detected_prompts += 1

            row[key] = compute_iou(pred, gt_np)
            pred_masks.append(pred)

        stack = np.stack(pred_masks, axis=0).astype(np.float32)
        mean_mask = stack.mean(axis=0)
        majority = mean_mask >= 0.5
        union = mean_mask > 0.0
        mean_033 = mean_mask >= (1.0 / 3.0)

        ensembles = {
            "ensemble_majority": majority,
            "ensemble_union": union,
            "ensemble_mean_033": mean_033,
        }
        for key, pred in ensembles.items():
            row[key] = compute_iou(pred, gt_np)
            row[f"{key}_detected"] = "1" if pred.any() else "0"

        row["detected_prompts"] = detected_prompts
        row["status"] = "ok"
        rows.append(row)

        print(
            f"[{idx}/{len(names)}] {name} | "
            f"detected_prompts={detected_prompts}/{len(args.prompts)} | "
            f"smoke={row.get('smoke', 0.0):.4f} | "
            f"maj={row['ensemble_majority']:.4f} | "
            f"union={row['ensemble_union']:.4f}"
        )

    fieldnames = ["filename", "status", "detected_prompts"]
    for key in prompt_keys:
        fieldnames.extend([key, f"{key}_detected", f"{key}_num_masks", f"{key}_best_score"])
    for key in ["ensemble_majority", "ensemble_union", "ensemble_mean_033"]:
        fieldnames.extend([key, f"{key}_detected"])

    with open(rows_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    summaries = [summarize(rows, key) for key in method_keys]
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "images", "detected", "detection_rate", "mean_iou", "median_iou"],
        )
        writer.writeheader()
        writer.writerows(summaries)

    print("==============================")
    print("Rows CSV:", rows_csv)
    print("Summary CSV:", summary_csv)
    for item in summaries:
        print(
            f"{item['method']:20s} | det={item['detection_rate']:.4f} | "
            f"mean={item['mean_iou']:.4f} | median={item['median_iou']:.4f}"
        )
    print("==============================")


if __name__ == "__main__":
    main()
