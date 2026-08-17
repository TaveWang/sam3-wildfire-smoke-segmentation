# SAM3 for Wildfire Smoke Segmentation

Research code and reported results for evaluating frozen SAM3 under text,
multi-prompt, one-exemplar, YOLOv8n box, and GroundingDINO box prompting on
SmokeSeg and Smoke5K.

## Repository layout

- `scripts/`: evaluation, analysis, and figure-generation scripts.
- `results/`: final metrics reported in the manuscript and selected raw CSVs.
- `figures/`: main method and qualitative comparison figures.
- `examples/`: additional YOLOv8n-to-SAM3 qualitative examples.

Datasets, model checkpoints, detector weights, and training runs are not
included. They are intentionally excluded because of size and upstream licence
requirements.

## Environment

The experiments used Python 3.11, PyTorch 2.5.1 with CUDA 12.1, SAM3, SAM2,
Ultralytics, and Hugging Face Transformers. Install SAM3 and SAM2 from their
official repositories first, then install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

The evaluation scripts use SAM3's default confidence threshold of `0.5`, which
matches the final reported protocol. GroundingDINO uses a box threshold of
`0.30` and text threshold of `0.25`; YOLOv8n uses confidence `0.25`, NMS IoU
`0.50`, and at most eight boxes per image.

## Data layout

The scripts currently default to the directory layout used during the study:

```text
~/SAM/FoSp/data/SmokeSeg/
  JPEGImages/
  SegmentationClass/
  SmokeSeg_ImageSets/Segmentation/

~/SAM/Smoke5K/SMOKE5K/
  train/img/
  train/gt/
  test/img/
  test/gt_/
```

Most paths can be overridden with command-line arguments. Run a script with
`--help` before evaluation.

## Main evaluations

```bash
# Text prompts and five-prompt aggregation on SmokeSeg
python scripts/eval_sam3_prompt_ensemble.py --split test

# SmokeSeg-trained YOLOv8n boxes followed by SAM3
python scripts/eval_sam3_yolo_box.py --split test

# GroundingDINO boxes followed by SAM3 on Smoke5K
python scripts/eval_smoke5k_groundingdino_sam3.py

# Stitched-canvas one-exemplar PCS on Smoke5K
python scripts/eval_smoke5k_pcs_one_exemplar.py
```

Large evaluations can be split with the sharding arguments supported by the
prompt-ensemble script. The final paper values are collected in
`results/reported_metrics.csv`.

## Notes

- SmokeSeg contains 500 test images: 179 small, 177 medium, and 144 large.
- Smoke5K contains 400 test images. The study's pixel-area scale split contains
  242 small, 99 medium, and 59 large images.
- The five-prompt ensemble uses `smoke`, `white smoke`, `black smoke`,
  `smoke plume`, and `fire smoke`. `wildfire smoke` is reported separately and
  excluded from aggregation because it retained no masks at threshold `0.5`.

