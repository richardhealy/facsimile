"""Tests for facsimile.ingest.embed and facsimile.ingest.pipeline."""

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

import facsimile.ingest.embed as embed_module
from facsimile.ingest.embed import (
    COLPALI_DIM,
    EMBEDDER_NAMES,
    Embedder,
    StubEmbedder,
    make_embedder,
)
from facsimile.ingest.pipeline import embed_pages, ingest_and_store, ingest_pdf, store_records
from facsimile.ingest.rasterize import rasterize_pdf
from facsimile.index.store import COLLECTION_NAME, ensure_collection, get_memory_client


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _blank_image(width: int = 612, height: int = 792) -> Image.Image:
    return Image.new("RGB", (width, height), color=(255, 255, 255))


def _make_pdf_bytes(n_pages: int = 2) -> bytes:
    doc = pdfium.PdfDocument.new()
    for _ in range(n_pages):
        doc.new_page(width=612, height=792)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pdf_file(n_pages: int = 2) -> Path:
    data = _make_pdf_bytes(n_pages)
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.write(data)
    tmp.close()
    return Path(tmp.name)


# ---------------------------------------------------------------------------
# StubEmbedder
# ---------------------------------------------------------------------------

class TestStubEmbedder:
    def test_implements_embedder_protocol(self):
        assert isinstance(StubEmbedder(), Embedder)

    def test_returns_one_result_per_image(self):
        emb = StubEmbedder()
        images = [_blank_image() for _ in range(3)]
        results = emb.embed_images(images)
        assert len(results) == 3

    def test_each_result_has_correct_patch_count(self):
        emb = StubEmbedder(n_patches=8)
        images = [_blank_image()]
        results = emb.embed_images(images)
        assert len(results[0]) == 8

    def test_each_patch_has_correct_dim(self):
        emb = StubEmbedder(dim=COLPALI_DIM)
        images = [_blank_image()]
        results = emb.embed_images(images)
        assert all(len(v) == COLPALI_DIM for v in results[0])

    def test_deterministic_with_same_seed(self):
        emb_a = StubEmbedder(seed=99)
        emb_b = StubEmbedder(seed=99)
        images = [_blank_image()]
        assert emb_a.embed_images(images) == emb_b.embed_images(images)

    def test_different_seeds_give_different_vectors(self):
        emb_a = StubEmbedder(seed=1)
        emb_b = StubEmbedder(seed=2)
        images = [_blank_image()]
        assert emb_a.embed_images(images) != emb_b.embed_images(images)

    def test_vectors_are_floats(self):
        emb = StubEmbedder(n_patches=4)
        images = [_blank_image()]
        patches = emb.embed_images(images)[0]
        assert all(isinstance(v, float) for v in patches[0])

    def test_empty_image_list(self):
        emb = StubEmbedder()
        assert emb.embed_images([]) == []


# ---------------------------------------------------------------------------
# make_embedder (picks the embedder by name, used by the API at startup)
# ---------------------------------------------------------------------------


class _FakeModelEmbedder:
    """Stands in for ColPaliEmbedder / ColQwenEmbedder without torch or a download."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def embed_images(self, images):
        return [[[0.0] * COLPALI_DIM] for _ in images]

    def embed_queries(self, texts):
        return [[[0.0] * COLPALI_DIM] for _ in texts]


class TestMakeEmbedder:
    def test_names_cover_every_shipped_embedder(self):
        assert EMBEDDER_NAMES == ("stub", "colpali", "colqwen")

    def test_stub_is_the_default(self):
        assert isinstance(make_embedder(), StubEmbedder)

    def test_name_is_case_and_space_insensitive(self, monkeypatch):
        monkeypatch.setattr(embed_module, "ColPaliEmbedder", _FakeModelEmbedder)
        assert isinstance(make_embedder("  ColPali "), _FakeModelEmbedder)

    def test_colpali_gets_device_and_keeps_its_default_model(self, monkeypatch):
        monkeypatch.setattr(embed_module, "ColPaliEmbedder", _FakeModelEmbedder)
        emb = make_embedder("colpali", device="mps")
        assert emb.kwargs == {"device": "mps"}

    def test_colqwen_gets_model_name_and_device(self, monkeypatch):
        monkeypatch.setattr(embed_module, "ColQwenEmbedder", _FakeModelEmbedder)
        emb = make_embedder("colqwen", model_name="vidore/colqwen2.5-v0.2", device="cuda")
        assert emb.kwargs == {"model_name": "vidore/colqwen2.5-v0.2", "device": "cuda"}

    def test_empty_model_name_keeps_the_default_model(self, monkeypatch):
        monkeypatch.setattr(embed_module, "ColQwenEmbedder", _FakeModelEmbedder)
        emb = make_embedder("colqwen", model_name="")
        assert emb.kwargs == {"device": "cpu"}

    def test_unknown_name_is_rejected_with_the_valid_names(self):
        with pytest.raises(ValueError, match="'colbert'.*stub, colpali, colqwen"):
            make_embedder("colbert")

    def test_model_name_with_stub_is_rejected(self):
        with pytest.raises(ValueError, match="stub"):
            make_embedder("stub", model_name="vidore/colpali-v1.2")

    @pytest.mark.skipif(
        __import__("importlib.util").util.find_spec("colpali_engine") is not None,
        reason="colpali-engine is installed, so the missing-extra error cannot happen",
    )
    def test_colpali_without_the_embed_extra_says_how_to_install_it(self):
        with pytest.raises(ImportError, match=r"pip install facsimile\[embed\]"):
            make_embedder("colpali")


# ---------------------------------------------------------------------------
# ingest_pdf pipeline
# ---------------------------------------------------------------------------

class TestIngestPdf:
    def test_returns_one_record_per_page(self):
        path = _make_pdf_file(3)
        try:
            records = ingest_pdf(path, StubEmbedder())
            assert len(records) == 3
        finally:
            path.unlink(missing_ok=True)

    def test_page_numbers_are_one_based(self):
        path = _make_pdf_file(2)
        try:
            records = ingest_pdf(path, StubEmbedder())
            assert [r.page_num for r in records] == [1, 2]
        finally:
            path.unlink(missing_ok=True)

    def test_doc_id_defaults_to_file_stem(self):
        path = _make_pdf_file(1)
        try:
            records = ingest_pdf(path, StubEmbedder())
            assert records[0].doc_id == path.stem
        finally:
            path.unlink(missing_ok=True)

    def test_custom_doc_id(self):
        path = _make_pdf_file(1)
        try:
            records = ingest_pdf(path, StubEmbedder(), doc_id="annual_2023")
            assert all(r.doc_id == "annual_2023" for r in records)
        finally:
            path.unlink(missing_ok=True)

    def test_doc_path_stored(self):
        path = _make_pdf_file(1)
        try:
            records = ingest_pdf(path, StubEmbedder())
            assert records[0].doc_path == str(path)
        finally:
            path.unlink(missing_ok=True)

    def test_vectors_shape(self):
        path = _make_pdf_file(1)
        try:
            records = ingest_pdf(path, StubEmbedder(n_patches=16, dim=COLPALI_DIM))
            assert len(records[0].vectors) == 16
            assert len(records[0].vectors[0]) == COLPALI_DIM
        finally:
            path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# embed_pages and store_records
# ---------------------------------------------------------------------------

class TestEmbedPages:
    def test_one_record_per_image_with_one_based_numbers(self):
        records = embed_pages(
            [_blank_image(), _blank_image(), _blank_image()],
            StubEmbedder(),
            doc_id="report",
            doc_path="report.pdf",
        )
        assert [(r.doc_id, r.page_num, r.doc_path) for r in records] == [
            ("report", 1, "report.pdf"),
            ("report", 2, "report.pdf"),
            ("report", 3, "report.pdf"),
        ]

    def test_matches_ingest_pdf_for_the_same_pages(self):
        path = _make_pdf_file(2)
        try:
            from_pdf = ingest_pdf(path, StubEmbedder(), doc_id="report")
            from_images = embed_pages(
                rasterize_pdf(path), StubEmbedder(), doc_id="report", doc_path=str(path)
            )
            assert from_images == from_pdf
        finally:
            path.unlink(missing_ok=True)


class TestStoreRecords:
    def _records(self, n_pages: int, doc_id: str = "report"):
        return embed_pages(
            [_blank_image()] * n_pages, StubEmbedder(), doc_id=doc_id, doc_path=f"{doc_id}.pdf"
        )

    def test_replaces_a_longer_version_of_the_document(self):
        client = get_memory_client()
        ensure_collection(client)
        store_records(client, self._records(3), "report")
        store_records(client, self._records(1), "report")
        assert _stored_pages(client) == [("report", 1)]

    def test_failed_upsert_deletes_nothing(self):
        client = get_memory_client()
        ensure_collection(client)
        store_records(client, self._records(3), "report")
        with (
            patch.object(client, "upsert", side_effect=RuntimeError("index failed")),
            pytest.raises(RuntimeError),
        ):
            store_records(client, self._records(1), "report")
        assert _stored_pages(client) == [("report", 1), ("report", 2), ("report", 3)]


# ---------------------------------------------------------------------------
# ingest_and_store (end-to-end round-trip)
# ---------------------------------------------------------------------------

class TestIngestAndStore:
    def test_pages_appear_in_qdrant(self):
        path = _make_pdf_file(3)
        client = get_memory_client()
        ensure_collection(client)
        try:
            records = ingest_and_store(path, StubEmbedder(), client)
            count = client.count(collection_name="facsimile_pages").count
            assert count == 3
        finally:
            path.unlink(missing_ok=True)

    def test_returns_page_records(self):
        path = _make_pdf_file(2)
        client = get_memory_client()
        ensure_collection(client)
        try:
            records = ingest_and_store(path, StubEmbedder(), client)
            assert len(records) == 2
            assert all(hasattr(r, "vectors") for r in records)
        finally:
            path.unlink(missing_ok=True)

    def test_re_ingest_is_idempotent(self):
        path = _make_pdf_file(2)
        client = get_memory_client()
        ensure_collection(client)
        try:
            ingest_and_store(path, StubEmbedder(), client)
            ingest_and_store(path, StubEmbedder(), client)
            count = client.count(collection_name="facsimile_pages").count
            assert count == 2
        finally:
            path.unlink(missing_ok=True)

    def test_re_ingest_shorter_document_drops_removed_pages(self):
        long_path, short_path = _make_pdf_file(3), _make_pdf_file(2)
        client = get_memory_client()
        ensure_collection(client)
        try:
            ingest_and_store(long_path, StubEmbedder(), client, doc_id="report")
            ingest_and_store(short_path, StubEmbedder(), client, doc_id="report")
            assert _stored_pages(client) == [("report", 1), ("report", 2)]
        finally:
            long_path.unlink(missing_ok=True)
            short_path.unlink(missing_ok=True)

    def test_re_ingest_replaces_points_stored_under_other_ids(self):
        """Points left by an older ID scheme are replaced, not kept alongside."""
        path = _make_pdf_file(2)
        client = get_memory_client()
        ensure_collection(client)
        try:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=123456789,
                        vector=StubEmbedder().embed_images([_blank_image()])[0],
                        payload={"doc_id": "report", "page_num": 1, "doc_path": "/old/report.pdf"},
                    )
                ],
            )
            ingest_and_store(path, StubEmbedder(), client, doc_id="report")
            assert _stored_pages(client) == [("report", 1), ("report", 2)]
        finally:
            path.unlink(missing_ok=True)

    def test_re_ingest_leaves_other_documents_alone(self):
        path = _make_pdf_file(2)
        client = get_memory_client()
        ensure_collection(client)
        try:
            ingest_and_store(path, StubEmbedder(), client, doc_id="a")
            ingest_and_store(path, StubEmbedder(), client, doc_id="b")
            ingest_and_store(path, StubEmbedder(), client, doc_id="a")
            assert _stored_pages(client) == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]
        finally:
            path.unlink(missing_ok=True)

    def test_re_ingest_in_new_process_does_not_duplicate_pages(self, tmp_path):
        """Two separate processes ingest the same PDF into one on-disk Qdrant."""
        pdf = tmp_path / "report.pdf"
        pdf.write_bytes(_make_pdf_bytes(3))
        db = tmp_path / "qdrant"
        code = (
            "import sys\n"
            "from qdrant_client import QdrantClient\n"
            "from facsimile.index.store import ensure_collection\n"
            "from facsimile.ingest.embed import StubEmbedder\n"
            "from facsimile.ingest.pipeline import ingest_and_store\n"
            "client = QdrantClient(path=sys.argv[1])\n"
            "ensure_collection(client)\n"
            "ingest_and_store(sys.argv[2], StubEmbedder(), client)\n"
            "client.close()\n"
        )
        for seed in ("1", "2"):
            subprocess.run(
                [sys.executable, "-c", code, str(db), str(pdf)],
                env={**os.environ, "PYTHONHASHSEED": seed},
                check=True,
            )
        client = QdrantClient(path=str(db))
        try:
            assert _stored_pages(client) == [("report", 1), ("report", 2), ("report", 3)]
        finally:
            client.close()


def _stored_pages(client) -> list[tuple[str, int]]:
    points, _ = client.scroll(collection_name=COLLECTION_NAME, limit=100, with_payload=True)
    return sorted((p.payload["doc_id"], p.payload["page_num"]) for p in points)
