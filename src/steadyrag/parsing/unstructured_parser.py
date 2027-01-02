"""Unstructured: partition_pdf with its hi_res strategy, on CPU cores.

hi_res runs a layout model (YOLOX), Tesseract for text that isn't stored, and a table
model. These are the library's defaults for hi_res; only English is requested for OCR.
"""

import io

from steadyrag.parsing.tables import html_tables, to_markdown


def parse_page(pdf: bytes) -> dict:
    """{"text", "tables", "pictures"} for a one-page PDF."""
    from unstructured.partition.pdf import partition_pdf

    elements = partition_pdf(file=io.BytesIO(pdf), strategy="hi_res", infer_table_structure=True, languages=["eng"])
    parts, tables, pictures = [], [], []
    for e in elements:
        rows = html_tables(e.metadata.text_as_html or "") if e.category == "Table" else []
        tables += rows
        parts.append("\n".join(map(to_markdown, rows)) if rows else e.text)
        if e.category == "Image" and (where := e.metadata.coordinates):
            xs, ys = zip(*where.points)
            w, h = where.system.width, where.system.height
            pictures.append([round(float(v), 4) for v in (min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h)])
    return {"text": "\n\n".join(p for p in parts if p), "tables": tables, "pictures": pictures}
