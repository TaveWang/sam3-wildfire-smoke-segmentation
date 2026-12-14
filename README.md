# Evaluating Promptable Concept Segmentation for Wildfire Smoke Segmentation

**Yuzhuo Wang, Weihao Li, Nick Barnes** · AJCAI 2026

[Paper on Springer](https://doi.org/10.1007/978-981-92-8964-6_23) ·
[Reported metrics](results/reported_metrics.csv) ·
[Citation](#citation)

How much does the choice of prompt change the accuracy of a frozen SAM 3
model? We compare text, visual exemplars and detector boxes on SmokeSeg and
Smoke5K. Among the five prompting strategies, boxes from a YOLOv8n detector
trained on SmokeSeg give the highest mean intersection over union (IoU)
on both test sets.

![Text, exemplar and bounding-box prompts for segmenting smoke in the same image](figures/smoke_segmentation.png)

## Main results

Each value is the mean per-image IoU (%) across the full test split.
We kept SAM 3 frozen throughout and used the same SmokeSeg-trained detector
on Smoke5K without retraining.

| Prompt | SmokeSeg (500 images) | Smoke5K (400 images) |
| --- | ---: | ---: |
| Text (`smoke`) | 37.02 | 35.02 |
| Union of five text prompts | 37.37 | 35.15 |
| One visual exemplar | 39.59 | 34.30 |
| GroundingDINO boxes | 29.02 | 18.87 |
| YOLOv8n boxes | **58.25** | **56.85** |

Compare the predicted masks on [SmokeSeg](figures/figure2_smokeseg_comparison_final.png)
and [Smoke5K](figures/figure3_smoke5k_comparison_final.png).
The [per-image YOLOv8n + SAM 3 results](results/raw/smokeseg_yolov8n_sam3/sam3_yolov8n_box_test.csv)
include all 500 SmokeSeg test images, including those with no detected box.

## Repository layout

- [Scripts](scripts/) for selected evaluations, analysis and figures.
- [Results](results/) with the paper's metrics and selected per-image CSVs.
- [Figures](figures/) illustrating the method and qualitative comparisons.
- [Examples](examples/) of YOLOv8n boxes and SAM 3 masks.

Obtain the datasets, model checkpoints and detector weights separately.
The repository excludes these files and the training runs.

## Environment

The experiments used Python 3.11 and PyTorch 2.5.1 with CUDA 12.1. Install
SAM 3 from its official repository. The Grounded SAM 2 baseline also
requires SAM 2. Run the following command to install the remaining packages.

```bash
python -m pip install -r requirements.txt
```

The study used a SAM 3 confidence threshold of `0.5`. GroundingDINO uses a
box threshold of `0.30` and a text threshold of `0.25`.
YOLOv8n uses confidence `0.25`, NMS IoU
`0.50`, and at most eight boxes per image.

## Data layout

The scripts use the following paths by default.

```text
~/SAM/FoSp/data/SmokeSeg/
  JPEGImages/
  SegmentationClass/
  SmokeSeg_ImageSets/Segmentation/test.txt

~/SAM/Smoke5K/SMOKE5K/
  test.txt
  train/img/
  train/gt/
  test/img/
  test/gt_/
```

The SmokeSeg text evaluation expects `~/SAM/sam3/checkpoints/sam3.pt`
or a path supplied with `--checkpoint`. The YOLOv8n evaluation expects
`~/SAM/yolo_runs/smoke_yolov8n/weights/best.pt` or a trained detector
supplied with `--weights`. Run each script with `--help` for its path options.

## Main evaluations

```bash
# Compare the six individual prompts on SmokeSeg
python scripts/eval_sam3_prompt_ensemble.py --split test \
  --out-dir outputs/smokeseg_prompts

# Compute union and voting with the five prompts used for aggregation
python scripts/eval_sam3_prompt_ensemble.py --split test \
  --prompts smoke "white smoke" "black smoke" "smoke plume" "fire smoke" \
  --out-dir outputs/smokeseg_aggregation

# Use the default SmokeSeg test.txt file for YOLOv8n boxes followed by SAM 3
python scripts/eval_sam3_yolo_box.py --out_dir outputs/smokeseg_yolo

# GroundingDINO boxes followed by SAM 3 on Smoke5K
python scripts/eval_smoke5k_groundingdino_sam3.py --out-dir outputs/smoke5k_dino

# Stitched-canvas one-exemplar PCS on Smoke5K
python scripts/eval_smoke5k_pcs_one_exemplar.py --out-dir outputs/smoke5k_exemplar
```

Large evaluations can be split with the sharding arguments supported by the
prompt-ensemble script. The final paper values are collected in
`results/reported_metrics.csv`.

## Notes

- The small, medium and large smoke subsets of SmokeSeg contain 179, 177
  and 144 test images, respectively.
- Smoke5K contains 400 test images. The study's pixel-area scale split contains
  242 small, 99 medium, and 59 large images.
- The five-prompt ensemble uses `smoke`, `white smoke`, `black smoke`,
  `smoke plume`, and `fire smoke`. `wildfire smoke` is reported separately and
  excluded from aggregation because it retained no masks at threshold `0.5`.

## Citation

Springer published the paper online on 6 December 2026 and lists 2027 as
the citation year for the proceedings.

```bibtex
@inproceedings{wang2027evaluating,
  author    = {Wang, Yuzhuo and Li, Weihao and Barnes, Nick},
  title     = {Evaluating Promptable Concept Segmentation for Wildfire Smoke Segmentation},
  booktitle = {{AI} 2026: Advances in Artificial Intelligence},
  series    = {Lecture Notes in Computer Science},
  volume    = {17354},
  pages     = {291--302},
  year      = {2027},
  publisher = {Springer},
  address   = {Singapore},
  doi       = {10.1007/978-981-92-8964-6_23}
}
```
