"""Tests for the per-page storage and embedding cost report."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import pypdfium2 as pdfium
import pytest
from PIL import Image

from facsimile.bench import CostReport, PageCost, format_report, measure_cost
from facsimile.bench.cost import FLOAT32_BYTES, png_size
from facsimile.bench.measure import main
from facsimile.ingest.embed import StubEmbedder
from facsimile.ingest.rasterize import rasterize_pdf


def _write_pdf(tmp_path: Path, n_pages: int = 2, name: str = "doc.pdf") -> Path:
    doc = pdfium.PdfDocument.new()
    for _ in range(n_pages):
        doc.new_page(width=612, height=792)
    buf = io.BytesIO()
    doc.save(buf)
    path = tmp_path / name
    path.write_bytes(buf.getvalue())
    return path


class _ShortEmbedder:
    """Returns one page fewer than it was given."""

    def embed_images(self, images):
        return [[[0.0] * 128] for _ in images[1:]]

    def embed_queries(self, texts):
        return [[[0.0] * 128] for _ in texts]


class TestPngSize:
    def test_matches_saved_png(self, tmp_path):
        img = Image.new("RGB", (40, 30), "white")
        out = tmp_path / "p.png"
        img.save(out, format="PNG")
        assert png_size(img) == out.stat().st_size


class TestMeasureCost:
    def test_one_entry_per_page(self, tmp_path):
        report = measure_cost(_write_pdf(tmp_path, 3), StubEmbedder())
        assert report.n_pages == 3
        assert [p.page_num for p in report.pages] == [1, 2, 3]

    def test_vector_bytes_are_float32_of_every_vector(self, tmp_path):
        report = measure_cost(_write_pdf(tmp_path, 2), StubEmbedder(n_patches=7, dim=128))
        for page in report.pages:
            assert page.n_vectors == 7
            assert page.vector_bytes == 7 * 128 * FLOAT32_BYTES
        assert report.total_vector_bytes == 2 * 7 * 128 * FLOAT32_BYTES

    def test_image_bytes_are_the_ingest_png(self, tmp_path):
        pdf = _write_pdf(tmp_path, 1)
        report = measure_cost(pdf, StubEmbedder())
        (image,) = rasterize_pdf(pdf, dpi=150)
        assert report.pages[0].image_bytes == png_size(image)
        assert report.pages[0].image_bytes > 0

    def test_higher_dpi_gives_bigger_images(self, tmp_path):
        pdf = _write_pdf(tmp_path, 1)
        low = measure_cost(pdf, StubEmbedder(), dpi=50)
        high = measure_cost(pdf, StubEmbedder(), dpi=150)
        assert low.dpi == 50
        assert high.total_image_bytes > low.total_image_bytes

    def test_text_bytes_count_utf8(self, tmp_path):
        pdf = _write_pdf(tmp_path, 2)
        texts = [(1, "Revenue 4.2"), (2, "Umsatz €4,2")]
        with patch("facsimile.bench.cost.extract_page_texts", return_value=texts):
            report = measure_cost(pdf, StubEmbedder())
        assert report.pages[0].text_bytes == len("Revenue 4.2")
        # The euro sign is three bytes in UTF-8.
        assert report.pages[1].text_bytes == len("Umsatz €4,2") + 2
        assert report.total_text_bytes == 11 + 13

    def test_ratio_compares_visual_with_text(self, tmp_path):
        pdf = _write_pdf(tmp_path, 1)
        with patch("facsimile.bench.cost.extract_page_texts", return_value=[(1, "x" * 100)]):
            report = measure_cost(pdf, StubEmbedder())
        page = report.pages[0]
        assert report.visual_to_text_ratio == pytest.approx(
            (page.image_bytes + page.vector_bytes) / 100
        )

    def test_ratio_is_none_without_a_text_layer(self, tmp_path):
        report = measure_cost(_write_pdf(tmp_path, 2), StubEmbedder())
        assert report.total_text_bytes == 0
        assert report.visual_to_text_ratio is None

    def test_names_the_embedder_and_times_it(self, tmp_path):
        report = measure_cost(_write_pdf(tmp_path, 2), StubEmbedder())
        assert report.embedder == "StubEmbedder"
        assert report.embed_seconds >= 0
        assert report.embed_seconds_per_page == pytest.approx(report.embed_seconds / 2)

    def test_page_count_mismatch_raises(self, tmp_path):
        with pytest.raises(ValueError, match="1 pages for a 2-page PDF"):
            measure_cost(_write_pdf(tmp_path, 2), _ShortEmbedder())

    def test_stores_nothing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        pdf = _write_pdf(tmp_path, 1)
        measure_cost(pdf, StubEmbedder())
        assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.pdf"]


class TestReport:
    def _report(self) -> CostReport:
        return CostReport(
            doc_path="a.pdf",
            dpi=150,
            embedder="StubEmbedder",
            embed_seconds=0.5,
            pages=[
                PageCost(1, image_bytes=2048, n_vectors=4, vector_bytes=2048, text_bytes=1024),
                PageCost(2, image_bytes=4096, n_vectors=4, vector_bytes=2048, text_bytes=1024),
            ],
        )

    def test_totals(self):
        r = self._report()
        assert r.total_image_bytes == 6144
        assert r.total_vector_bytes == 4096
        assert r.total_visual_bytes == 10240
        assert r.pages[0].visual_bytes == 4096
        assert r.visual_to_text_ratio == pytest.approx(5.0)

    def test_empty_report(self):
        r = CostReport(doc_path="a.pdf", dpi=150, embedder="x", embed_seconds=0.0)
        assert r.n_pages == 0
        assert r.embed_seconds_per_page == 0.0
        assert r.visual_to_text_ratio is None

    def test_format_lists_pages_and_totals(self):
        text = format_report(self._report())
        assert "a.pdf: 2 pages at 150 DPI, embedder StubEmbedder" in text
        assert "Visual pipeline: 10.0 KB (6.0 KB images + 4.0 KB vectors), 5.0 KB per page" in text
        assert "Text pipeline:   2.0 KB, 1.0 KB per page" in text
        assert "stores 5x the text pipeline" in text
        assert "0.250 s per page" in text

    def test_format_without_text_layer(self):
        r = CostReport(
            doc_path="scan.pdf",
            dpi=150,
            embedder="x",
            embed_seconds=0.0,
            pages=[PageCost(1, 100, 1, 512, 0)],
        )
        assert "no text layer" in format_report(r)


class TestMain:
    def test_prints_report(self, tmp_path, capsys):
        assert main([str(_write_pdf(tmp_path, 2))]) == 0
        out, err = capsys.readouterr()
        assert "2 pages at 150 DPI, embedder StubEmbedder" in out
        assert "stub embedder emits 16 vectors" in err

    def test_dpi_option(self, tmp_path, capsys):
        main([str(_write_pdf(tmp_path, 1)), "--dpi", "72"])
        assert "1 pages at 72 DPI" in capsys.readouterr().out

    def test_missing_file_exits(self, tmp_path):
        with pytest.raises(SystemExit) as exc:
            main([str(tmp_path / "nope.pdf")])
        assert exc.value.code == 2

    def test_bad_dpi_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            main([str(_write_pdf(tmp_path, 1)), "--dpi", "0"])

    def test_unknown_embedder_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            main([str(_write_pdf(tmp_path, 1)), "--embedder", "clip"])
