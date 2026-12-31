"""Measure what each page costs to store and embed, visual vs text.

The spec asks for the cost of the visual pipeline to be tracked and compared
with a text pipeline, because the page image as the unit is the project's
main trade-off.  :func:`measure_cost` takes one PDF and an embedder and
reports, for every page:

- ``image_bytes``: the PNG that ``POST /ingest`` writes for the page and
  ``/ask`` later sends to the vision model.
- ``n_vectors`` and ``vector_bytes``: the patch vectors stored in the
  page's Qdrant point.  Bytes are ``n_vectors * dim * 4`` because the
  collection stores float32 with no quantization.  Qdrant's HNSW graph and
  the payload come on top and are not counted.
- ``text_bytes``: the UTF-8 text layer the text-pipeline baseline
  (:mod:`facsimile.bench.text_pipeline`) keeps for the same page.

It also times the embedder over the whole document.

The numbers depend on the embedder.  The stub emits 16 vectors per page;
ColPali and ColQwen2 emit many more (hundreds to over a thousand, depending
on the model and the page size), so run it with the model you deploy:

    python -m facsimile.bench.measure report.pdf --embedder colpali
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path

from facsimile.bench.text_pipeline import extract_page_texts
from facsimile.ingest.embed import Embedder
from facsimile.ingest.rasterize import DEFAULT_DPI, rasterize_pdf

FLOAT32_BYTES = 4
"""Bytes per vector component as the Qdrant collection stores it."""


@dataclass(frozen=True)
class PageCost:
    """Storage for one page in each pipeline."""

    page_num: int
    image_bytes: int
    n_vectors: int
    vector_bytes: int
    text_bytes: int

    @property
    def visual_bytes(self) -> int:
        """Page image plus patch vectors: what the visual pipeline keeps."""
        return self.image_bytes + self.vector_bytes


@dataclass(frozen=True)
class CostReport:
    """Per-page costs for one document, with totals."""

    doc_path: str
    dpi: int
    embedder: str
    embed_seconds: float
    pages: list[PageCost] = field(default_factory=list)

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    @property
    def total_image_bytes(self) -> int:
        return sum(p.image_bytes for p in self.pages)

    @property
    def total_vector_bytes(self) -> int:
        return sum(p.vector_bytes for p in self.pages)

    @property
    def total_visual_bytes(self) -> int:
        return self.total_image_bytes + self.total_vector_bytes

    @property
    def total_text_bytes(self) -> int:
        return sum(p.text_bytes for p in self.pages)

    @property
    def embed_seconds_per_page(self) -> float:
        return self.embed_seconds / self.n_pages if self.pages else 0.0

    @property
    def visual_to_text_ratio(self) -> float | None:
        """How many times more the visual pipeline stores than the text one.

        ``None`` when the PDF has no text layer at all (a scan), since the
        text pipeline then keeps nothing and cannot answer from it either.
        """
        if self.total_text_bytes == 0:
            return None
        return self.total_visual_bytes / self.total_text_bytes


def png_size(image) -> int:
    """Size in bytes of *image* saved as PNG, the way ``POST /ingest`` saves it."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.tell()


def measure_cost(
    pdf_path: str | Path,
    embedder: Embedder,
    dpi: int = DEFAULT_DPI,
) -> CostReport:
    """Rasterize, embed and text-extract *pdf_path*; report what each page costs.

    Nothing is stored: the PDF is processed in memory and the index and
    ``DATA_DIR`` are not touched.

    Args:
        pdf_path: The PDF to measure.
        embedder: The embedder whose vectors would be stored.  Use the model
            you deploy; the stub's 16 vectors per page understate the cost.
        dpi: Rasterization resolution, as for ingest (default 150).

    Raises:
        ValueError: the embedder returned a different number of pages than
            the PDF has.
    """
    path = Path(pdf_path)
    images = rasterize_pdf(path, dpi=dpi)
    started = time.perf_counter()
    vectors_per_page = embedder.embed_images(images)
    embed_seconds = time.perf_counter() - started
    if len(vectors_per_page) != len(images):
        raise ValueError(
            f"Embedder returned {len(vectors_per_page)} pages for a "
            f"{len(images)}-page PDF"
        )
    texts = dict(extract_page_texts(path))

    pages = []
    for i, (image, vectors) in enumerate(zip(images, vectors_per_page)):
        page_num = i + 1
        dim = len(vectors[0]) if vectors else 0
        pages.append(
            PageCost(
                page_num=page_num,
                image_bytes=png_size(image),
                n_vectors=len(vectors),
                vector_bytes=len(vectors) * dim * FLOAT32_BYTES,
                text_bytes=len(texts.get(page_num, "").encode("utf-8")),
            )
        )
    return CostReport(
        doc_path=str(path),
        dpi=dpi,
        embedder=type(embedder).__name__,
        embed_seconds=embed_seconds,
        pages=pages,
    )


def _kb(n: int) -> str:
    return f"{n / 1024:,.1f} KB"


def format_report(report: CostReport) -> str:
    """Render *report* as a plain-text table with totals."""
    lines = [
        (
            f"{report.doc_path}: {report.n_pages} pages at {report.dpi} DPI, "
            f"embedder {report.embedder}"
        ),
        "",
        (
            f"{'page':>4}  {'image (PNG)':>12}  {'vectors':>7}  {'vector bytes':>12}  "
            f"{'text':>10}"
        ),
    ]
    for p in report.pages:
        lines.append(
            f"{p.page_num:>4}  {_kb(p.image_bytes):>12}  {p.n_vectors:>7}  "
            f"{_kb(p.vector_bytes):>12}  {_kb(p.text_bytes):>10}"
        )
    n = report.n_pages or 1
    lines += [
        "",
        (
            f"Visual pipeline: {_kb(report.total_visual_bytes)} "
            f"({_kb(report.total_image_bytes)} images + "
            f"{_kb(report.total_vector_bytes)} vectors), "
            f"{_kb(report.total_visual_bytes // n)} per page"
        ),
        (
            f"Text pipeline:   {_kb(report.total_text_bytes)}, "
            f"{_kb(report.total_text_bytes // n)} per page"
        ),
    ]
    ratio = report.visual_to_text_ratio
    if ratio is None:
        lines.append("Ratio: no text layer, so the text pipeline has nothing to store")
    else:
        lines.append(f"Ratio: the visual pipeline stores {ratio:,.0f}x the text pipeline")
    lines.append(
        f"Embedding: {report.embed_seconds:.2f} s in all, "
        f"{report.embed_seconds_per_page:.3f} s per page"
    )
    lines.append(
        "Vector bytes are float32 as stored; Qdrant's index and payload are not counted."
    )
    return "\n".join(lines)
