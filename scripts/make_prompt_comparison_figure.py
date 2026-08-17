from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT_PNG = ROOT / "prompt_wording_comparison.png"
OUT_PDF = ROOT / "prompt_wording_comparison.pdf"

PROMPTS = ["smoke", "white smoke", "black smoke", "smoke plume", "fire smoke"]

# Verified SAM3 default-parameter results supplied by the experiment logs.
DATA = {
    "Mean IoU": {
        "SmokeSeg": [0.3702, 0.1528, 0.0993, 0.2420, 0.0993],
        "Smoke5K": [0.3502, 0.1558, 0.0319, 0.1704, 0.0400],
    },
    "Detection rate": {
        "SmokeSeg": [0.794, 0.354, 0.166, 0.480, 0.192],
        "Smoke5K": [0.595, 0.245, 0.045, 0.235, 0.050],
    },
}

INK = "#19232d"
MUTED = "#66717d"
GRID = "#dce2e7"
PANEL = "#fbfcfd"
BLUE = "#3559a6"
BLUE_SOFT = "#9db1df"
ORANGE = "#e57b00"
ORANGE_SOFT = "#efbb78"

FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def rounded(draw, box, fill, outline=GRID, radius=24, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text(draw, xy, value, size, fill=INK, bold=False, anchor=None):
    draw.text(xy, value, font=font(size, bold), fill=fill, anchor=anchor)


def metric_panel(draw, box, title, data, percent=False):
    x1, y1, x2, y2 = box
    rounded(draw, box, PANEL)
    text(draw, (x1 + 42, y1 + 34), title, 38, bold=True)

    legend_y = y1 + 104
    draw.rounded_rectangle((x1 + 44, legend_y, x1 + 76, legend_y + 18), 6, fill=BLUE)
    text(draw, (x1 + 88, legend_y - 9), "SmokeSeg", 24, fill=MUTED)
    draw.rounded_rectangle((x1 + 252, legend_y, x1 + 284, legend_y + 18), 6, fill=ORANGE)
    text(draw, (x1 + 296, legend_y - 9), "Smoke5K", 24, fill=MUTED)

    label_x = x1 + 44
    chart_x = x1 + 310
    chart_w = x2 - chart_x - 105
    row_top = y1 + 180
    row_gap = 166
    bar_h = 32
    scale_max = 0.85 if percent else 0.42

    for tick in range(5):
        frac = tick / 4
        gx = chart_x + chart_w * frac
        draw.line((gx, row_top - 20, gx, y2 - 82), fill=GRID, width=2)
        value = scale_max * frac
        tick_label = f"{value * 100:.0f}%" if percent else f"{value:.2f}"
        text(draw, (gx, y2 - 54), tick_label, 20, fill=MUTED, anchor="mm")

    for index, prompt in enumerate(PROMPTS):
        cy = row_top + index * row_gap
        is_primary = index == 0
        text(draw, (label_x, cy + 20), f'"{prompt}"', 27, bold=is_primary, anchor="lm")

        for offset, dataset in [(-25, "SmokeSeg"), (25, "Smoke5K")]:
            value = data[dataset][index]
            fill = (BLUE if is_primary else BLUE_SOFT) if dataset == "SmokeSeg" else (ORANGE if is_primary else ORANGE_SOFT)
            bar_y = cy + offset
            bar_end = chart_x + chart_w * value / scale_max
            draw.rounded_rectangle((chart_x, bar_y, bar_end, bar_y + bar_h), 10, fill=fill)
            value_label = f"{value * 100:.1f}%" if percent else f"{value:.4f}"
            text(draw, (bar_end + 14, bar_y + bar_h / 2), value_label, 21, fill=INK, bold=is_primary, anchor="lm")


def main():
    canvas = Image.new("RGB", (2800, 1550), "white")
    draw = ImageDraw.Draw(canvas)

    text(draw, (90, 62), "Prompt wording changes SAM3's smoke segmentation", 58, bold=True)
    text(
        draw,
        (90, 140),
        "Same model and default settings; only the text prompt changes.",
        32,
        fill=MUTED,
    )

    metric_panel(draw, (70, 245, 1370, 1335), "Segmentation quality", DATA["Mean IoU"])
    metric_panel(draw, (1430, 245, 2730, 1335), "How often a mask is returned", DATA["Detection rate"], percent=True)

    rounded(draw, (430, 1385, 2370, 1475), "#f4f7f8", outline=GRID, radius=20, width=2)
    text(
        draw,
        (1400, 1430),
        'The broad prompt "smoke" is the most reliable on both datasets.',
        31,
        bold=True,
        anchor="mm",
    )

    canvas.save(OUT_PNG, dpi=(300, 300))
    canvas.save(OUT_PDF, "PDF", resolution=300)
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
