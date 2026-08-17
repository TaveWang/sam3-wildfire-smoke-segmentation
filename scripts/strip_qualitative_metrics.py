from pathlib import Path
from shutil import copy2

from PIL import Image, ImageDraw, ImageFont


FIGURES = {
    "figure2_smokeseg_comparison_final.png": {
        "bottom_band": (0, 900, 3000, 1046),
        "bottom_y": 980,
    },
    "figure3_smoke5k_comparison_final.png": {
        "bottom_band": (0, 720, 3000, 865),
        "bottom_y": 800,
    },
}

FONT = ImageFont.truetype(
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    48,
)
TOP_TITLES = [
    (375, "(a) Input image"),
    (1125, "(b) Text prompt: smoke"),
    (1875, "(c) Five-prompt union"),
    (2625, "(d) One-exemplar PCS"),
]
BOTTOM_TITLES = [
    (750, "(e) YOLOv8n box prompt"),
    (1500, "(f) GroundingDINO + SAM3"),
    (2250, "(g) Ground truth"),
]


for filename, layout in FIGURES.items():
    path = Path(filename)
    backup = path.with_name(f"{path.stem}_with_iou{path.suffix}")
    if not backup.exists():
        copy2(path, backup)

    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 3000, 131), fill="white")
    draw.rectangle(layout["bottom_band"], fill="white")

    for x, title in TOP_TITLES:
        draw.text((x, 65), title, font=FONT, fill="#111827", anchor="mm")
    for x, title in BOTTOM_TITLES:
        draw.text(
            (x, layout["bottom_y"]),
            title,
            font=FONT,
            fill="#111827",
            anchor="mm",
        )
    image.save(path, optimize=True)
    print(f"Removed metric labels from {path}")
