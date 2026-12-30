"""Draw the README's charts as SVG, one light and one dark copy each, into reports/figures/.

The numbers are the measured held-out results written up in reports/report.md:
retrieval from stages 4, 7, 9 and 13; per-step server time from stage 9; load from stage 12.

Usage: python scripts/readme_figures.py
"""

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "reports" / "figures"

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "accent": "#257de0", "context": "#a8a8a8"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#262c36",
             "axis": "#474747", "accent": "#338ced", "context": "#6b6b6b"},
}
FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'


def bar_path(x0, y0, length, thickness, horizontal=True, r=4):
    """A bar anchored at the baseline, with only its data end rounded."""
    r = min(r, length / 2, thickness / 2)
    if horizontal:
        x1, y1 = x0 + length, y0 + thickness
        return (f"M{x0},{y0} H{x1 - r} A{r},{r} 0 0 1 {x1},{y0 + r} V{y1 - r} "
                f"A{r},{r} 0 0 1 {x1 - r},{y1} H{x0} Z")
    x1, ytop = x0 + thickness, y0 - length
    return (f"M{x0},{y0} V{ytop + r} A{r},{r} 0 0 1 {x0 + r},{ytop} H{x1 - r} "
            f"A{r},{r} 0 0 1 {x1},{ytop + r} V{y0} Z")


def svg(width, height, theme, title, subtitle, body):
    t = THEMES[theme]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family=\'{FONT}\' role="img" aria-label="{title}">\n'
            f'<rect width="{width}" height="{height}" rx="8" fill="{t["surface"]}"/>\n'
            f'<text x="24" y="34" font-size="16" font-weight="600" fill="{t["ink"]}">{title}</text>\n'
            f'<text x="24" y="56" font-size="12.5" fill="{t["ink2"]}">{subtitle}</text>\n'
            f"{body}</svg>\n")


def hbars(theme, rows, *, title, subtitle, xmax, ticks, fmt, vfmt=None, unit="", width=760, label_w=250):
    """rows: (label, value, highlighted)."""
    t = THEMES[theme]
    vfmt = vfmt or fmt
    top, row_h, bar_h = 84, 34, 20
    plot_x, plot_w = 24 + label_w, width - 24 - label_w - 70
    height = top + row_h * len(rows) + 40
    scale = plot_w / xmax
    parts = []
    for tick in ticks:
        x = plot_x + tick * scale
        parts.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{top + row_h * len(rows)}" '
                     f'stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + row_h * len(rows) + 18}" font-size="11.5" '
                     f'fill="{t["ink2"]}" text-anchor="middle">{fmt(tick)}{unit}</text>')
    for i, (label, value, hot) in enumerate(rows):
        y = top + i * row_h + (row_h - bar_h) / 2
        colour = t["accent"] if hot else t["context"]
        weight = "600" if hot else "400"
        parts.append(f'<text x="{plot_x - 12}" y="{y + bar_h / 2 + 4.5}" font-size="13" font-weight="{weight}" '
                     f'fill="{t["ink"]}" text-anchor="end">{label}</text>')
        parts.append(f'<path d="{bar_path(plot_x, y, value * scale, bar_h)}" fill="{colour}"/>')
        parts.append(f'<text x="{plot_x + value * scale + 8}" y="{y + bar_h / 2 + 4.5}" font-size="13" '
                     f'font-weight="{weight}" fill="{t["ink"]}" style="font-variant-numeric:tabular-nums">'
                     f'{vfmt(value)}{unit}</text>')
    parts.append(f'<line x1="{plot_x}" y1="{top - 8}" x2="{plot_x}" y2="{top + row_h * len(rows)}" '
                 f'stroke="{t["axis"]}" stroke-width="1"/>')
    return svg(width, height, theme, title, subtitle, "\n".join(parts) + "\n")


def vbars(theme, cols, *, title, subtitle, ymax, ticks, width=760, height=330):
    """cols: (x label, value, note under the label)."""
    t = THEMES[theme]
    top, bottom, left = 84, height - 58, 64
    plot_h, plot_w = bottom - top, width - left - 24
    slot = plot_w / len(cols)
    bar_w = min(64, slot * 0.45)
    scale = plot_h / ymax
    parts = []
    for tick in ticks:
        y = bottom - tick * scale
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - 24}" y2="{y:.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="11.5" fill="{t["ink2"]}" text-anchor="end">{tick:g} s</text>')
    for i, (label, value, note) in enumerate(cols):
        cx = left + slot * (i + 0.5)
        parts.append(f'<path d="{bar_path(cx - bar_w / 2, bottom, value * scale, bar_w, horizontal=False)}" fill="{t["accent"]}"/>')
        parts.append(f'<text x="{cx}" y="{bottom - value * scale - 8:.1f}" font-size="13" font-weight="600" '
                     f'fill="{t["ink"]}" text-anchor="middle">{value:.2f} s</text>')
        parts.append(f'<text x="{cx}" y="{bottom + 20}" font-size="13" fill="{t["ink"]}" text-anchor="middle">{label}</text>')
        parts.append(f'<text x="{cx}" y="{bottom + 38}" font-size="11.5" fill="{t["ink2"]}" text-anchor="middle">{note}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{width - 24}" y2="{bottom}" stroke="{t["axis"]}" stroke-width="1"/>')
    return svg(width, height, theme, title, subtitle, "\n".join(parts) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    retrieval = [
        ("BM25, keywords only", 0.5300, False),
        ("Hybrid: BM25 + bge-m3 (RRF)", 0.6992, False),
        ("bge-m3 vector search", 0.7429, False),
        ("Hybrid + reranker, served", 0.8160, True),
        ("Served with bge-m3 down", 0.8161, True),
    ]
    latency = [
        ("bge-reranker-v2-m3, top 50", 670.6, True),
        ("bge-m3 question embedding", 19.4, False),
        ("Qdrant HNSW search", 7.5, False),
        ("BM25", 5.1, False),
        ("Reciprocal rank fusion", 4.3, False),
    ]
    load = [("1 user", 3.99, "no queue"), ("10 users", 6.40, "1.39 answers/s"),
            ("16 users", 10.85, "1.35 answers/s"), ("20 users", 13.62, "1.20 answers/s")]
    for theme in THEMES:
        (OUT / f"retrieval-{theme}.svg").write_text(hbars(
            theme, retrieval, title="Retrieval quality: held-out nDCG@10",
            subtitle="399 MIRACL-en questions over 100,000 passages · the last row falls back to e5 + SteadyVec's translator",
            xmax=1.0, ticks=[0, 0.25, 0.5, 0.75, 1.0], fmt=lambda v: f"{v:g}", vfmt=lambda v: f"{v:.4f}"))
        (OUT / f"latency-{theme}.svg").write_text(hbars(
            theme, latency, title="Where a search's 721 ms goes",
            subtitle="Server time per step, p50 over 399 searches on one NVIDIA T4 (Modal)",
            xmax=750, ticks=[0, 250, 500, 750], fmt=lambda v: f"{v:g}", unit=" ms"))
        (OUT / f"load-{theme}.svg").write_text(vbars(
            theme, load, title="Chat latency under load, p50",
            subtitle="Concurrent users, 5 uncached chats each, 0 errors at every level · one T4 caps out near 1.2–1.4 answers/s",
            ymax=15, ticks=[0, 5, 10, 15]))
    print(f"wrote {len(list(OUT.glob('*.svg')))} figures to {OUT}")


if __name__ == "__main__":
    main()
