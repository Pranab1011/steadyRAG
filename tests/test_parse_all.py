"""Tests for the full parsing run's plan and crops."""

import io

from PIL import Image

from steadyrag.parsing.batches import count_pages, make_batches
from steadyrag.parsing.crops import MARGIN, crop_page, to_pixels

PAGES = [{"doc": f"d{d}", "page": n, "kind": "no-text" if (d + n) % 4 == 0 else "digital"} for d in range(9) for n in range(7 * d + 1)]


def test_every_page_is_in_exactly_one_batch():
    batches = make_batches(PAGES, size=10)
    seen = [(u["doc"], n, b["mode"]) for b in batches for u in b["units"] for n in u["pages"]]
    assert sorted(seen) == sorted((p["doc"], p["page"], "full" if p["kind"] == "no-text" else "layout") for p in PAGES)
    assert max(map(count_pages, batches)) <= 10
    assert all(len(u["pages"]) == 1 for b in batches if b["mode"] == "full" for u in b["units"])


def test_plan_is_repeatable_and_starts_mixed():
    first, second = make_batches(PAGES, size=10), make_batches(PAGES, size=10)
    assert first == second
    assert len({b["id"] for b in first}) == len(first)
    assert [b["mode"] for b in first[:3]] == ["full", "layout", "layout"]


class FakePage:
    """400 x 200, left half black."""

    def render(self, scale):
        image = Image.new("RGB", (400, 200), "white")
        image.paste("black", (0, 0, 200, 200))
        self.to_pil = lambda: image
        return self


def test_crops_cut_the_right_area_and_skip_small_pictures():
    crops = crop_page(FakePage(), [[0.1, 0.1, 0.4, 0.9], [0, 0, 0.05, 0.05]], [[0.6, 0.5, 0.65, 0.55]])
    assert [c["kind"] for c in crops] == ["picture", "table"]
    picture, table = (Image.open(io.BytesIO(c["png"])) for c in crops)
    assert picture.getextrema() == ((0, 0),) * 3 and table.getextrema() == ((255, 255),) * 3
    assert picture.size == (128, 164)
    assert crop_page(None, [], []) == []


def test_margin_stays_inside_the_page():
    assert to_pixels([0, 0, 1, 1], 100, 50) == (0, 0, 100, 50)
    assert to_pixels([0.5, 0.5, 0.6, 0.6], 1000, 1000) == (490, 490, round((0.6 + MARGIN) * 1000), 610)
