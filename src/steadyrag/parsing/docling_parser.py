"""Docling: a layout model, OCR where text isn't stored, and a table model, on a GPU.

layout_only runs just the layout model, to find pictures and tables on pages whose stored
text we keep.

- OCR is RapidOCR on ONNX Runtime, named here so a run doesn't depend on what Docling finds
  installed. Docling applies it only to regions without stored text. Its PyTorch backend
  doesn't work with torch 2.16, which refuses the old file format of RapidOCR's weights.
- Tables use TableFormer in its accurate mode, Docling's default.
- Page headers and footers are kept: they often name the company or the report.
- Words inside pictures are kept too (chart titles, axis labels), which Docling's Markdown
  leaves out unless asked.
"""

import io
import math
from functools import lru_cache


@lru_cache(maxsize=2)
def build_converter(layout_only: bool = False, batch_size: int = 32):
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import RapidOcrOptions, ThreadedPdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = ThreadedPdfPipelineOptions(
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CUDA),
        ocr_options=RapidOcrOptions(backend="onnxruntime", lang=["iso:en"]),
        do_ocr=not layout_only,
        do_table_structure=not layout_only,
        ocr_batch_size=batch_size,
        layout_batch_size=batch_size,
    )
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    converter.initialize_pipeline(InputFormat.PDF)
    return converter


def table_rows(table) -> list[list[str]]:
    """The cell grid, with a spanning cell's text only where it starts."""
    return [
        [c.text if (c.start_row_offset_idx, c.start_col_offset_idx) == (i, j) else "" for j, c in enumerate(row)]
        for i, row in enumerate(table.data.grid)
    ]


def page_box(doc, item) -> list[float]:
    size = doc.pages[item.prov[0].page_no].size
    box = item.prov[0].bbox.to_top_left_origin(size.height)
    return [round(v, 4) for v in (box.l / size.width, box.t / size.height, box.r / size.width, box.b / size.height)]


def parse(converter, pdf: bytes) -> list[dict]:
    """One {"text", "tables", "pictures", "table_boxes", "ocr_score"} per page.

    Boxes are [left, top, right, bottom] as shares of the page. ocr_score is the OCR's own
    confidence, 0 to 1, or None where nothing was read by OCR.
    """
    from docling.datamodel.base_models import DocumentStream
    from docling_core.types.doc import ContentLayer

    result = converter.convert(DocumentStream(name="input.pdf", stream=io.BytesIO(pdf)))
    doc = result.document
    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    pages = {
        n: {
            "text": doc.export_to_markdown(
                page_no=n, included_content_layers=layers, traverse_pictures=True, image_placeholder="",
                compact_tables=True, escape_html=False, escape_underscores=False,
            ),
            "tables": [],
            "pictures": [],
            "table_boxes": [],
        }
        for n in sorted(doc.pages)
    }
    for table in doc.tables:
        page = pages[table.prov[0].page_no]
        page["tables"].append(table_rows(table))
        page["table_boxes"].append(page_box(doc, table))
    for picture in doc.pictures:
        pages[picture.prov[0].page_no]["pictures"].append(page_box(doc, picture))
    for n, page in pages.items():
        score = result.confidence.pages[n].ocr_score
        page["ocr_score"] = None if math.isnan(score) else round(float(score), 4)
    return [pages[n] for n in sorted(pages)]
