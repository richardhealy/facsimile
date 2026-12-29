"""Qdrant multivector store for per-page ColPali/ColQwen embeddings.

Each document page is stored as a single Qdrant point whose vector is a
*list* of patch-level vectors (one per image patch produced by the visual
encoder). Qdrant's MaxSim comparator implements the late-interaction scoring
directly inside the ANN index, so retrieval is a single query call.

Payload schema per point:
  {
    "doc_id":   str,   # stable identifier for the source document
    "page_num": int,   # 1-based page number within the document
    "doc_path": str,   # original file path (for display)
  }
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    MatchValue,
    MultiVectorComparator,
    MultiVectorConfig,
    PointStruct,
    ScoredPoint,
    VectorParams,
)

COLLECTION_NAME = "facsimile_pages"
# ColPali / ColQwen2 project 128-dimensional patch vectors.
VECTOR_DIM = 128


@dataclass
class PageRecord:
    """One indexed page: its document coordinates plus its multi-patch vectors.

    Attributes:
        doc_id: Stable identifier for the source document (e.g. the filename stem).
        page_num: 1-based page number within the document.
        doc_path: Original file-system path to the PDF, stored for display.
        vectors: Multi-patch embedding matrix, shape ``(n_patches, VECTOR_DIM)``.
    """

    doc_id: str
    page_num: int
    doc_path: str
    vectors: list[list[float]]  # shape (n_patches, VECTOR_DIM)


def get_client(url: str = "http://localhost:6333") -> QdrantClient:
    """Return a QdrantClient pointed at *url*."""
    return QdrantClient(url=url)


def get_memory_client() -> QdrantClient:
    """Return an in-memory QdrantClient (no server required; useful for tests)."""
    return QdrantClient(":memory:")


def ensure_collection(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
    vector_dim: int = VECTOR_DIM,
) -> None:
    """Create the multivector collection if it does not already exist."""
    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_dim,
            distance=Distance.COSINE,
            multivector_config=MultiVectorConfig(
                comparator=MultiVectorComparator.MAX_SIM,
            ),
        ),
    )


def upsert_pages(
    client: QdrantClient,
    records: Sequence[PageRecord],
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Upsert page records into the collection.

    The point ID is derived deterministically from (doc_id, page_num) so that
    upserting the same page again, in this process or a later one, overwrites
    the existing point.
    """
    points = [
        PointStruct(
            id=_page_id(r.doc_id, r.page_num),
            vector=r.vectors,
            payload={
                "doc_id": r.doc_id,
                "page_num": r.page_num,
                "doc_path": r.doc_path,
            },
        )
        for r in records
    ]
    client.upsert(collection_name=collection_name, points=points)


def delete_other_pages(
    client: QdrantClient,
    doc_id: str,
    keep_page_nums: Sequence[int],
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Delete every point stored for *doc_id* except the pages in *keep_page_nums*.

    Called after re-ingesting a document, this removes pages the new version
    no longer has and any points written under an earlier ID scheme, so the
    index holds exactly one point per current page.
    """
    must_not = []
    if keep_page_nums:
        keep_ids = [_page_id(doc_id, n) for n in keep_page_nums]
        must_not.append(HasIdCondition(has_id=keep_ids))
    client.delete(
        collection_name=collection_name,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))],
                must_not=must_not,
            )
        ),
    )


def query_pages(
    client: QdrantClient,
    query_vectors: list[list[float]],
    top_k: int = 5,
    collection_name: str = COLLECTION_NAME,
    doc_id: str | None = None,
) -> list[ScoredPoint]:
    """Return the top-k pages scored by MaxSim against *query_vectors*.

    With *doc_id*, only that document's pages are scored.
    """
    query_filter = None
    if doc_id is not None:
        query_filter = Filter(
            must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
        )
    return client.query_points(
        collection_name=collection_name,
        query=query_vectors,
        query_filter=query_filter,
        limit=top_k,
    ).points


def _page_id(doc_id: str, page_num: int) -> int:
    """Stable unsigned 64-bit point ID for (doc_id, page_num).

    Built from SHA-256 rather than ``hash()``: Python salts string hashes per
    process, so a ``hash()``-based ID changes on every restart.
    """
    key = json.dumps([doc_id, page_num]).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
