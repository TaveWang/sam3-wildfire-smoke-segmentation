from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SOURCE = (
    ROOT
    / "outputs_paper_qualitative"
    / "smokeseg"
    / "01_20200822_BrattonFire_lp-e-mobo-c__1598126823_+00660.png"
)
OUT_PNG = ROOT / "figure1_core_story.png"
OUT_PDF = ROOT / "figure1_core_story.pdf"

INK = "#19232d"
MUTED = "#66717d"
LINE = "#aeb6bf"
CARD = "#fbfcfd"
TEXT_BLUE = "#3559a6"
TEXT_FILL = "#eef2ff"
TEAL = "#008f88"
TEAL_FILL = "#e7f7f5"
ORANGE = "#e57b00"
ORANGE_FILL = "#fff4e5"
MAGENTA = "#d83f82"

FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def crop_panels(source):
    return (
        source.crop((35, 305, 843, 1113)),
        source.crop((957, 305, 1765, 1113)),
        source.crop((496, 1285, 1304, 2093)),
        source.crop((2338, 1285, 3146, 2093)),
    )


def centered(draw, box, text, text_font, fill=INK):
    x1, y1, x2, y2 = box
    bounds = draw.textbbox((0, 0), text, font=text_font)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    draw.text(
        ((x1 + x2 - width) / 2, (y1 + y2 - height) / 2 - bounds[1]),
        text,
        font=text_font,
        fill=fill,
    )


def card(draw, box, outline="#d7dde2", fill=CARD, radius=24, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def paste_image(canvas, image, box, outline=LINE, width=3):
    x1, y1, x2, y2 = box
    target_w, target_h = x2 - x1, y2 - y1
    fitted = image.copy()
    fitted.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
    px = x1 + (target_w - fitted.width) // 2
    py = y1 + (target_h - fitted.height) // 2
    canvas.paste(fitted, (px, py))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(box, radius=10, outline=outline, width=width)


def arrow(draw, start, end, color="#7c8792", width=6, tip=18):
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2 - tip, y2), fill=color, width=width)
    draw.polygon(
        [(x2, y2), (x2 - tip, y2 - tip // 2), (x2 - tip, y2 + tip // 2)],
        fill=color,
    )


def prompt_card(draw, box, title, detail, edge, fill):
    card(draw, box, outline=edge, fill=fill, radius=18, width=4)
    x1, y1, x2, y2 = box
    centered(draw, (x1, y1 + 18, x2, y1 + 68), title, font(25, True), edge)
    centered(draw, (x1, y1 + 72, x2, y2 - 12), detail, font(33, True), INK)


def model_card(draw, box):
    card(draw, box, outline=TEAL, fill=TEAL_FILL, radius=18, width=4)
    centered(draw, box, "SAM3", font(45, True), INK)


def detector_card(draw, box):
    card(draw, box, outline=ORANGE, fill=ORANGE_FILL, radius=18, width=4)
    centered(draw, box, "YOLOv8n", font(37, True), INK)


def make_box_prompt(input_image, guided_output):
    """Transfer the real detector box from the saved result to the clean image."""
    guided = np.asarray(guided_output)
    orange = (
        (guided[:, :, 0] > 180)
        & (guided[:, :, 1] > 65)
        & (guided[:, :, 1] < 190)
        & (guided[:, :, 2] < 120)
    )
    # The source panel also has an orange outer frame. The detector rectangle is
    # recovered from its long horizontal and vertical line segments.
    row_counts = orange.sum(axis=1)
    col_counts = orange.sum(axis=0)
    ys = np.where(row_counts > 100)[0]
    xs = np.where(col_counts > 100)[0]
    boxed = input_image.copy()
    boxed_draw = ImageDraw.Draw(boxed)
    if len(xs) and len(ys):
        boxed_draw.rectangle(
            (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
            outline=ORANGE,
            width=10,
        )
    return boxed


def remove_box_overlay(input_image, guided_output):
    """Remove the displayed detector rectangle from the final mask panel."""
    clean = np.asarray(guided_output).copy()
    source = np.asarray(input_image)
    orange = (
        (clean[:, :, 0] > 180)
        & (clean[:, :, 1] > 65)
        & (clean[:, :, 1] < 190)
        & (clean[:, :, 2] < 120)
    )
    clean[orange] = source[orange]
    return Image.fromarray(clean)


def make_mask_preview(output_image, size=(720, 520)):
    """Render the cyan prediction as a clean semantic-mask silhouette."""
    rgb = np.asarray(output_image)
    mask = (
        (rgb[:, :, 0] < 115)
        & (rgb[:, :, 1] > 115)
        & (rgb[:, :, 2] > 100)
        & ((rgb[:, :, 1] - rgb[:, :, 0]) > 45)
    )
    ys, xs = np.where(mask)
    preview = Image.new("RGB", size, "white")
    if not len(xs):
        return preview

    pad_x = max(12, int((xs.max() - xs.min()) * 0.12))
    pad_y = max(12, int((ys.max() - ys.min()) * 0.12))
    x1 = max(0, int(xs.min()) - pad_x)
    y1 = max(0, int(ys.min()) - pad_y)
    x2 = min(mask.shape[1], int(xs.max()) + pad_x + 1)
    y2 = min(mask.shape[0], int(ys.max()) + pad_y + 1)
    crop = Image.fromarray((mask[y1:y2, x1:x2] * 255).astype(np.uint8))
    crop.thumbnail((size[0] - 120, size[1] - 100), Image.Resampling.NEAREST)
    px = (size[0] - crop.width) // 2
    py = (size[1] - crop.height) // 2
    colour = Image.new("RGB", crop.size, "#20aaa6")
    preview.paste(colour, (px, py), crop)
    return preview


def main():
    source = Image.open(SOURCE).convert("RGB")
    input_image, text_output, yolo_output, _ = crop_panels(source)
    box_prompt = make_box_prompt(input_image, yolo_output)
    guided_output = remove_box_overlay(input_image, yolo_output)
    text_mask = make_mask_preview(text_output)
    guided_mask = make_mask_preview(guided_output)

    canvas = Image.new("RGB", (3000, 1050), "white")
    draw = ImageDraw.Draw(canvas)

    # Column guides give the figure a compact, editorial rhythm.
    for x in (730, 1430, 1960):
        draw.line((x, 120, x, 980), fill="#e4e8ec", width=3)
    centered(draw, (80, 45, 670, 100), "INPUT", font(28, True), MUTED)
    centered(draw, (770, 45, 1390, 100), "PROMPT", font(28, True), MUTED)
    centered(draw, (1470, 45, 1920, 100), "SEGMENT", font(28, True), MUTED)
    centered(draw, (2010, 45, 2920, 100), "OUTPUT MASK", font(28, True), MUTED)

    paste_image(canvas, input_image, (105, 250, 645, 790), outline=LINE, width=4)
    centered(draw, (105, 820, 645, 870), "Wildfire camera image", font(28), MUTED)

    # The input branches once; each route then follows the same left-to-right grammar.
    draw.line((665, 520, 700, 520), fill="#7c8792", width=7)
    draw.line((700, 320, 700, 755), fill="#7c8792", width=7)
    draw.ellipse((685, 505, 715, 535), fill="#7c8792")
    arrow(draw, (700, 320), (790, 320))
    arrow(draw, (700, 755), (790, 755))

    # Semantic cue.
    card(draw, (810, 165, 1360, 470), outline="#b8c8e8", fill="#f5f7ff", radius=24, width=3)
    draw.rounded_rectangle((845, 195, 1095, 250), radius=16, fill=TEXT_BLUE)
    centered(draw, (845, 195, 1095, 250), "TEXT PROMPT", font(25, True), "white")
    centered(draw, (845, 280, 1325, 370), '"smoke"', font(49, True), INK)
    centered(draw, (845, 392, 1325, 438), "what to find", font(27), MUTED)
    arrow(draw, (1360, 320), (1490, 320))
    model_card(draw, (1510, 230, 1870, 410))
    arrow(draw, (1870, 320), (2010, 320))
    paste_image(canvas, text_mask, (2040, 145, 2520, 495), outline="#b8c8e8", width=4)
    draw.rounded_rectangle((2585, 275, 2635, 315), radius=10, fill="#20aaa6")
    draw.text((2660, 278), "predicted smoke", font=font(27), fill=MUTED)

    # Spatial cue.
    card(draw, (810, 585, 1360, 925), outline="#e6c89f", fill="#fff8ef", radius=24, width=3)
    draw.rounded_rectangle((845, 615, 1095, 670), radius=16, fill=ORANGE)
    centered(draw, (845, 615, 1095, 670), "BOX PROMPT", font(25, True), "white")
    detector_card(draw, (845, 720, 1085, 865))
    arrow(draw, (1105, 792), (1160, 792), width=5, tip=14)
    paste_image(canvas, box_prompt, (1175, 685, 1325, 835), outline=ORANGE, width=4)
    centered(draw, (845, 875, 1325, 912), "where to look", font(27), MUTED)
    arrow(draw, (1360, 755), (1490, 755))
    model_card(draw, (1510, 665, 1870, 845))
    arrow(draw, (1870, 755), (2010, 755))
    paste_image(canvas, guided_mask, (2040, 580, 2520, 930), outline="#b8c8e8", width=4)
    draw.rounded_rectangle((2585, 710, 2635, 750), radius=10, fill="#20aaa6")
    draw.text((2660, 713), "predicted smoke", font=font(27), fill=MUTED)

    canvas.save(OUT_PNG, dpi=(300, 300))
    canvas.save(OUT_PDF, "PDF", resolution=300)
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
