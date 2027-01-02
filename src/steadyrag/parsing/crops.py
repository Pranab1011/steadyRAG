"""Cut pictures and tables out of a page as PNG images.

The page is drawn first and then cut, so charts made of lines and shapes come out too, not
only images stored in the file. Pictures under 1% of the page (icons, bullets, small logos)
are skipped; every table is kept.
"""

import io

DPI = 150
MIN_PICTURE = 0.01  # share of the page
MARGIN = 0.01  # added on each side, as the layout model's boxes can be tight


def area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def to_pixels(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    return (
        int(max(0.0, left - MARGIN) * width), int(max(0.0, top - MARGIN) * height),
        round(min(1.0, right + MARGIN) * width), round(min(1.0, bottom + MARGIN) * height),
    )


def crop_page(page, pictures: list[list[float]], tables: list[list[float]]) -> list[dict]:
    """{"kind", "box", "png"} for each crop of a pypdfium2 page."""
    wanted = [("picture", b) for b in pictures if area(b) >= MIN_PICTURE] + [("table", b) for b in tables if area(b) > 0]
    if not wanted:
        return []
    image = page.render(scale=DPI / 72).to_pil().convert("RGB")
    crops = []
    for kind, box in wanted:
        out = io.BytesIO()
        image.crop(to_pixels(box, *image.size)).save(out, "PNG")
        crops.append({"kind": kind, "box": box, "png": out.getvalue()})
    return crops
