from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
FONT_PATH = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


FIGURES = [
    {
        "source": ROOT / "outputs_paper_qualitative/smokeseg/02_20200905_ValleyFire_sm-e-mobo-c__1599342989_+01620.png",
        "output": ROOT / "figure2_smokeseg_comparison_final.png",
        "top_y": (305, 1117),
        "bottom_y": (1295, 2107),
        "panel_width": 812,
        "target_panel_height": 540,
        "titles": [
            "(a) Input image",
            "(b) Text prompt: smoke",
            "(c) Five-prompt union",
            "(d) One-exemplar PCS",
            "(e) YOLOv8n box prompt",
            "(f) GroundingDINO + SAM3",
            "(g) Ground truth",
        ],
    },
    {
        "source": ROOT / "outputs_paper_qualitative/smoke5k/03_ckb390xxrr8fo0753j63pdhmd.png",
        "output": ROOT / "figure3_smoke5k_comparison_final.png",
        "top_y": (376, 1045),
        "bottom_y": (1366, 2036),
        "panel_width": 893,
        "titles": [
            "(a) Input image",
            "(b) Text prompt: smoke",
            "(c) Five-prompt union",
            "(d) One-exemplar PCS",
            "(e) YOLOv8n box prompt",
            "(f) GroundingDINO + SAM3",
            "(g) Ground truth",
        ],
    },
]


def centered_multiline(draw, box, text, font):
    left, top, right, bottom = box
    spacing = 4
    text_box = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing)
    width = text_box[2] - text_box[0]
    height = text_box[3] - text_box[1]
    x = left + (right - left - width) / 2
    y = top + (bottom - top - height) / 2 - text_box[1]
    draw.multiline_text(
        (x, y), text, fill=(18, 24, 32), font=font, spacing=spacing, align="center"
    )


def compose(spec):
    source = Image.open(spec["source"]).convert("RGB")
    top_x = [36, 963, 1890, 2817]
    bottom_x = [499, 1426, 2353]
    panels = []
    for x in top_x:
        panels.append(
            source.crop((x, spec["top_y"][0], x + spec["panel_width"], spec["top_y"][1]))
        )
    for x in bottom_x:
        panels.append(
            source.crop(
                (x, spec["bottom_y"][0], x + spec["panel_width"], spec["bottom_y"][1])
            )
        )

    canvas_width = 3000
    margin_x = 22
    column_gap = 24
    panel_width = (canvas_width - 2 * margin_x - 3 * column_gap) // 4
    title_height = 132
    row_gap = 62
    panel_height = spec.get(
        "target_panel_height",
        round(panels[0].height * panel_width / panels[0].width),
    )
    canvas_height = 2 * (title_height + panel_height) + row_gap + 24
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT_PATH, 48)

    top_positions = [
        margin_x + index * (panel_width + column_gap) for index in range(4)
    ]
    bottom_start = (canvas_width - (3 * panel_width + 2 * column_gap)) // 2
    bottom_positions = [
        bottom_start + index * (panel_width + column_gap) for index in range(3)
    ]
    image_y = title_height
    second_title_y = title_height + panel_height + row_gap
    second_image_y = second_title_y + title_height

    for index, (panel, x) in enumerate(zip(panels[:4], top_positions)):
        centered_multiline(
            draw, (x, 0, x + panel_width, title_height), spec["titles"][index], font
        )
        resized = panel.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x, image_y))

    for offset, (panel, x) in enumerate(zip(panels[4:], bottom_positions), start=4):
        centered_multiline(
            draw,
            (x, second_title_y, x + panel_width, second_image_y),
            spec["titles"][offset],
            font,
        )
        resized = panel.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x, second_image_y))

    canvas.save(spec["output"], dpi=(300, 300), optimize=True)
    print(spec["output"], canvas.size)


for figure in FIGURES:
    compose(figure)
