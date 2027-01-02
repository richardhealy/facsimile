# Progress

## Implementation

- [x] **M0 — Scaffold**: project structure, PDF rasterization (`ingest/rasterize.py`), Qdrant multivector store (`index/store.py`), CI (GitHub Actions), 18 tests passing.
- [x] **M1 — Visual embedding**: `Embedder` protocol, `StubEmbedder` (tests/CI), `ColPaliEmbedder` + `ColQwenEmbedder` (optional `embed` extra); `ingest_pdf` / `ingest_and_store` pipeline; 35 tests passing.
- [x] **M2 — Retrieval**: `embed_queries` on Embedder protocol; `Retriever` class (query → embed → Qdrant MaxSim → `RetrievedPage` list); 14 new tests, 59 total.
- [x] **M3 — Vision synthesis**: `synthesize()` feeds retrieved page images to a Claude vision model; returns `Answer` with grounded text and `[Page N]`-cited page numbers; 21 new tests, 80 total.
- [x] **M4 — Benchmark**: `BenchQuestion` schema + `load_questions`; `text_retrieve` (keyword-overlap text pipeline as baseline); `run_benchmark` (visual vs text, per-question results); `summarize_results` (accuracy by pipeline and question type); `bench/sample_questions.json`; 45 new tests, 125 total.
- [x] **M5 — Ship**: FastAPI endpoints (`/ingest`, `/retrieve`, `/ask`, `/pages`, `/viewer`), page-highlight viewer (HTML SPA with cited-page border), `python-multipart` dependency; 27 new tests, 152 total.

## Documentation

- [x] Inline doc comments across the public surface.
- [x] API reference (OpenAPI spec + `docs/api.md`).
- [x] Architecture dossier (`docs/architecture.md`).
- [x] Integration guide (`docs/integration.md`), 2026-12-26: HTTP and library use, settings, errors, testing without a model, and the missing dispatch adapter.
- [x] How-to guide (`docs/howto.md`) and `docs/` index (`docs/README.md`), 2027-01-02: benchmarking your own PDF, searching one document, removing a document, switching to a real embedder, checking storage cost. Recipes run against the 12-page assay dossier PDF with the stub embedder.
- [ ] Final README pass.
- [ ] Project dossier PDF (`docs/dossier/`).
- [x] Cost per page (README section and `docs/architecture.md`), 2026-12-31.

## Maintenance

- [x] 2026-10-06: page point IDs no longer depend on Python's per-process string hash salt, and re-ingesting a document replaces its points. Before this, each re-ingest after a restart added another copy of every page to a persistent Qdrant, and a document that got shorter kept its old pages. 9 regression tests, 161 total.
- [x] 2026-11-08: the API picks its embedder from `FACSIMILE_EMBEDDER` (`stub`, `colpali` or `colqwen`), with `FACSIMILE_EMBED_MODEL` and `FACSIMILE_EMBED_DEVICE`, through the new `make_embedder()`. Before this the server always used the stub, whatever was set, and nothing said its retrieval was random. An unknown name or a missing `embed` extra now stops startup, and the stub logs a warning. 13 new tests, 174 total.
- [x] 2026-11-09: re-ingesting a shorter document through `POST /ingest` now deletes the page images beyond its new last page, once the index update has succeeded, so `GET /pages` stops serving pages the document no longer has. Before this, a 3-page `report.pdf` re-ingested as 1 page still served pages 2 and 3. The same change refuses an upload whose filename stem is only dots: `...pdf` had the doc_id `..`, so its page images were written to the folder above `DATA_DIR`, and `GET /pages/%2E%2E/1` served a `page_0001.png` from there. 10 new tests, 184 total.
- [x] 2026-12-11: `POST /ingest` now embeds and indexes a document before it writes any page image, and rasterizes the PDF once instead of twice. Before this, a re-ingest that failed while embedding or indexing had already overwritten the page images, so `/pages` and `/ask` showed the new version's pages next to the old version's vectors. New `embed_pages()` and `store_records()` in `facsimile/ingest/pipeline.py` split the pipeline so the endpoint can reuse its images. `doc_path` for uploaded documents is now the uploaded filename rather than the path of a deleted temporary file. 9 new tests, 193 total.
- [x] 2026-12-20: answers over pages from more than one document now say which document each cited page came from. Each image is labelled with its document and page, the model is asked to cite `[doc_id, Page N]`, and `/ask` returns the cited pages with their documents in a new `cited` field, which the viewer uses for its highlight. Before this, page 7 of two reports were both labelled `--- Page 7 ---`, the model could only cite `[Page 7]`, and the viewer highlighted both. `cited_pages` is unchanged. 16 new tests, 209 total.
- [x] 2026-12-21: `POST /ingest` writes every new page image under a hidden temporary name before it embeds and indexes, and renames them into place once the index holds the new version. Before this, the images were written only after indexing, so a write that failed partway (a full disk) left the index on the new version with page 1 new and later pages old. Now a failed write stops the ingest before the index changes and removes the files it wrote; a failed embed or index removes them too. 6 new tests (2 fail on the old code), 215 total.

- [x] 2026-12-27: `run_benchmark` retrieves only the benchmarked PDF's pages (new `doc_id=`, defaulting to the file stem), and raises `ValueError` when the index holds none. Before this, with a second document in the index, its page 1 was shown to the vision model as a duplicate of the benchmarked PDF's page 1 and its later pages were dropped. `Retriever.retrieve()` and `query_pages()` gained an optional `doc_id` filter. 6 new tests (5 fail on the old code), 221 total.

- [x] 2026-12-31: per-page cost is measured, as the spec asks ("Cost and storage per page tracked and compared to a text pipeline"). New `measure_cost()` in `facsimile/bench/cost.py` reports each page's PNG size, patch-vector count and float32 bytes, and text-layer bytes, with totals, the visual-to-text ratio and embedding time; `python -m facsimile.bench.measure PDF` prints it. On the 11-page assay dossier with the stub: 282.3 KB a page visual, 1.8 KB text, 158 times. 20 new tests, 241 total.

## Known issues

- The API still defaults to `StubEmbedder` (random vectors) when `FACSIMILE_EMBEDDER` is not set, so a default server returns arbitrary pages from `/retrieve` and `/ask`. Startup now warns about it. Whether the default should become a real model (torch and a multi-GB download in the default install) is an open decision.
- If the model ignores the prompt and cites a bare `[Page N]` while the retrieved pages come from more than one document, `cited` lists every retrieved page numbered N. Not checked against a live model in CI: the tests use a mocked client.
- dispatch cannot route to facsimile yet. Its HTTP adapter expects `GET /healthz` and `POST /query` returning `answer`, `confidence`, `cost_usd`, `citations` and `abstained`; facsimile serves `/health` and `/ask`. An adapter needs a confidence figure facsimile does not have (MaxSim scores depend on query length, and the model reports none), so how to derive one is an open decision. See `docs/integration.md` section 5.
- If renaming the staged page images into place fails partway (a permissions change on `DATA_DIR` between staging and the rename, say), the index holds the new version while some served images are still the old ones. Re-ingesting once the cause is fixed puts them back in step. A full disk no longer causes this: every image is written before the index changes.
- Cost per page has only been measured with the stub embedder, which emits 16 vectors a page. The ColPali and ColQwen2 vector bytes and embedding time are not measured: that needs the `embed` extra (torch and a multi-GB model) and ideally a GPU.
