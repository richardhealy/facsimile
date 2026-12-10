"""End-to-end ingest pipeline: PDF → page images → embeddings → store."""

from __future__ import annotations

from pathlib import Path

from collections.abc import Sequence

from PIL import Image
from qdrant_client import QdrantClient

from facsimile.index.store import (
    COLLECTION_NAME,
    PageRecord,
    delete_other_pages,
    upsert_pages,
)
from facsimile.ingest.embed import Embedder
from facsimile.ingest.rasterize import rasterize_pdf


def embed_pages(
    images: Sequence[Image.Image],
    embedder: Embedder,
    doc_id: str,
    doc_path: str,
) -> list[PageRecord]:
    """Embed already-rasterized page images; return one record per page.

    Page numbers are 1-based, in the order of *images*.  Use this instead of
    :func:`ingest_pdf` when the caller has the images already (``POST /ingest``
    keeps them to save as PNGs), so the PDF is not rasterized a second time.

    Args:
        images: One PIL image per page, in page order.
        embedder: Any :class:`facsimile.ingest.embed.Embedder` implementation.
        doc_id: Stable identifier for the document.
        doc_path: Where the document came from, stored for display.
    """
    vectors_per_page = embedder.embed_images(list(images))
    return [
        PageRecord(
            doc_id=doc_id,
            page_num=i + 1,
            doc_path=doc_path,
            vectors=vecs,
        )
        for i, vecs in enumerate(vectors_per_page)
    ]


def store_records(
    client: QdrantClient,
    records: Sequence[PageRecord],
    doc_id: str,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Store *records* as the full set of pages for *doc_id*.

    The records are upserted first, then any other point stored for that
    ``doc_id`` (pages the new version lacks, or points from an older ID
    scheme) is deleted.  If the upsert fails, nothing is deleted.
    """
    upsert_pages(client, list(records), collection_name=collection_name)
    delete_other_pages(
        client,
        doc_id,
        [r.page_num for r in records],
        collection_name=collection_name,
    )


def ingest_pdf(
    pdf_path: str | Path,
    embedder: Embedder,
    doc_id: str | None = None,
    dpi: int = 150,
) -> list[PageRecord]:
    """Rasterize *pdf_path* and embed each page; return the resulting records.

    The records are **not** stored: pass them to :func:`store_records`.

    Args:
        pdf_path: Path to the PDF file.
        embedder: Any :class:`facsimile.ingest.embed.Embedder` implementation.
        doc_id: Stable identifier for the document.  Defaults to the file stem.
        dpi: Rasterization resolution (higher = larger images, slower embedding).
    """
    path = Path(pdf_path)
    resolved_doc_id = doc_id or path.stem
    images = rasterize_pdf(path, dpi=dpi)
    return embed_pages(images, embedder, doc_id=resolved_doc_id, doc_path=str(path))


def ingest_and_store(
    pdf_path: str | Path,
    embedder: Embedder,
    client: QdrantClient,
    doc_id: str | None = None,
    dpi: int = 150,
    collection_name: str = COLLECTION_NAME,
) -> list[PageRecord]:
    """Ingest a PDF and store the resulting records in Qdrant.

    Re-ingesting a ``doc_id`` replaces it: the new pages are upserted first,
    then any other point stored for that ``doc_id`` (pages the new version
    lacks, or points from an older ID scheme) is deleted.

    Returns the list of :class:`~facsimile.index.store.PageRecord` objects so
    callers can inspect cost / patch counts without a second round-trip.
    """
    resolved_doc_id = doc_id or Path(pdf_path).stem
    records = ingest_pdf(pdf_path, embedder, doc_id=resolved_doc_id, dpi=dpi)
    store_records(client, records, resolved_doc_id, collection_name=collection_name)
    return records
