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


def expand(path):
    return Path(os.path.expanduser(path))


def load_names(path):
    return [
        Path(line.strip()).stem
        for line in path.read_text().splitlines()
        if line.strip()
    ]


@torch.inference_mode()
def get_raw_scores(processor, image, prompt):
    state = processor.set_image(image)
    text_outputs = processor.model.backbone.forward_text(
        [prompt], device=processor.device
    )
    state["backbone_out"].update(text_outputs)
    state["geometric_prompt"] = processor.model._get_dummy_prompt()

    outputs = processor.model.forward_grounding(
        backbone_out=state["backbone_out"],
        find_input=processor.find_stage,
        geometric_prompt=state["geometric_prompt"],
        find_target=None,
    )

    class_probs = outputs["pred_logits"].sigmoid()
    presence_probs = outputs["presence_logit_dec"].sigmoid()
    combined_probs = (
        class_probs * presence_probs.unsqueeze(1)
    ).squeeze(-1)

    class_probs = class_probs.detach().float().cpu().reshape(-1).numpy()
    presence_probs = (
        presence_probs.detach().float().cpu().reshape(-1).numpy()
    )
    combined_probs = (
        combined_probs.detach().float().cpu().reshape(-1).numpy()
    )

    return {
        "presence": float(presence_probs.max()),
        "class_max": float(class_probs.max()),
        "combined_max": float(combined_probs.max()),
        "count_ge_030": int((combined_probs >= 0.30).sum()),
        "count_ge_010": int((combined_probs >= 0.10).sum()),
        "count_ge_005": int((combined_probs >= 0.05).sum()),
        "count_ge_001": int((combined_probs >= 0.01).sum()),
        "top5": np.sort(combined_probs)[-5:][::-1].tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test_large", choices=sorted(SPLITS))
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=["smoke", "fire smoke", "wildfire smoke", "wildfire smoke."],
    )
    parser.add_argument(
        "--image-dir", default="~/SAM/FoSp/data/SmokeSeg/JPEGImages"
    )
    parser.add_argument("--checkpoint", default="~/SAM/sam3/checkpoints/sam3.pt")
    parser.add_argument(
        "--out-csv", default="outputs_prompt_raw_scores/raw_scores.csv"
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_dir = expand(args.image_dir)
    names = load_names(expand(SPLITS[args.split]))
    if args.max_images > 0:
        names = names[: args.max_images]

    bpe_path = os.path.join(
        os.path.dirname(sam3.__file__),
        "assets",
        "bpe_simple_vocab_16e6.txt.gz",
    )
    model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=str(expand(args.checkpoint)),
        load_from_HF=False,
    )
    model = model.to(device).float().eval()
    processor = Sam3Processor(model, device=device, confidence_threshold=0.30)

    print("Device:", device)
    print("Split:", args.split)
    print("Images:", len(names))
    print("Prompts:", args.prompts)
    print("The processor keeps candidates when combined_score > threshold.")

    rows = []
    for image_index, name in enumerate(names, 1):
        image = Image.open(image_dir / f"{name}.jpg").convert("RGB")
        print(f"\n[{image_index}/{len(names)}] {name}")
        for prompt in args.prompts:
            stats = get_raw_scores(processor, image, prompt)
            row = {"filename": name, "prompt": prompt, **stats}
            row["top5"] = " ".join(f"{x:.8f}" for x in stats["top5"])
            rows.append(row)
            print(
                f"  {prompt:18s} "
                f"presence={stats['presence']:.8f} "
                f"class_max={stats['class_max']:.8f} "
                f"combined_max={stats['combined_max']:.8f} "
                f"counts(0.30/0.10/0.05/0.01)="
                f"{stats['count_ge_030']}/{stats['count_ge_010']}/"
                f"{stats['count_ge_005']}/{stats['count_ge_001']}"
            )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nCSV saved to:", out_csv)
    for prompt in args.prompts:
        values = np.array(
            [row["combined_max"] for row in rows if row["prompt"] == prompt],
            dtype=np.float64,
        )
        print(
            f"{prompt:18s} max-score summary: "
            f"mean={values.mean():.8f} median={np.median(values):.8f} "
            f"min={values.min():.8f} max={values.max():.8f}"
        )


if __name__ == "__main__":
    main()
