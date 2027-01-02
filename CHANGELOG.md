# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Added: 2027-01-02 (how-to guide and docs index)
- New `docs/howto.md` with five recipes: benchmark your own PDF against the text baseline (question file, `load_questions`, `run_benchmark`, reading the numbers), search one document with `doc_id=`, remove a document (`delete_other_pages(client, doc_id, [])` plus its `DATA_DIR` folder, points first), switch from the stub to ColPali or ColQwen2, and check storage cost with `python -m facsimile.bench.measure`. The benchmark, search, removal and cost outputs come from runs against the 12-page assay dossier PDF with the stub embedder; the benchmark run had no API key, so it used a stand-in synthesizer and the guide says only the text figures mean anything.
- The guide records that the text pipeline's "answer" is the full text of its top three pages, so short, common expected answers favour it over the visual pipeline, and that the visual page hit counts cited pages, not retrieved ones.
- New `docs/README.md` index saying which guide to read for what; the README links it and the how-to guide.
- New `tests/test_docs.py`: relative links in the README and every `docs/*.md` point at files that exist, the index lists every guide, and the how-to's question file loads with `load_questions`. 8 new tests; 249 total.

### Added: 2026-12-31 (cost per page)
- New `facsimile/bench/cost.py`: `measure_cost(pdf, embedder, dpi=150)` returns a `CostReport` with, for each page, the size of the PNG that `POST /ingest` writes, the number of patch vectors and their float32 bytes, and the UTF-8 bytes of the text layer the text baseline keeps, plus totals, the visual-to-text ratio and the time the embedder took. It stores nothing. `format_report()` renders it as a table. All four are exported from `facsimile.bench`.
- New command line: `python -m facsimile.bench.measure PDF [--embedder stub|colpali|colqwen] [--model] [--device] [--dpi]`. With the stub it warns that its 16 vectors a page understate the real cost.
- The spec's design rule says cost per page "is tracked and stated", and nothing measured it. The README gains a Cost per page section with a real run (11-page assay dossier, stub: 282.3 KB a page visual, 1.8 KB text, 158 times), and `docs/architecture.md` replaces its unmeasured "300 to 600 KB" PNG estimate with the measured 99 to 426 KB.
- Not measured: ColPali and ColQwen2 vector cost and embedding time (README known limit).
- 20 new tests; 241 total.

### Fixed: 2026-12-27 (benchmark over a shared index)
- `run_benchmark` now retrieves only the benchmarked PDF's pages. Before, it searched the whole index and matched each retrieved page to the PDF's images by page number alone, so with a second document indexed, that document's page 1 was shown to the vision model as a second copy of the benchmarked PDF's page 1, and its pages beyond the PDF's length were dropped. Visual accuracy then measured the wrong pages without any warning.
- New `doc_id=` argument on `run_benchmark` (defaults to the file stem, as `ingest_and_store` and `POST /ingest` use), and `run_benchmark` raises `ValueError` naming the `doc_id` when the index holds no pages for it, instead of scoring every question as a visual miss.
- `Retriever.retrieve()` and `query_pages()` take an optional `doc_id` that limits the search to one document with a Qdrant payload filter. The API still searches every document.
- The README benchmark example now ingests the PDF before benchmarking it; it would raise the new error otherwise.
- 6 new tests (5 fail on the old code); 221 total.

### Added: 2026-12-26 (integration guide)
- New `docs/integration.md`: installing, running the service and what each setting does when left out, keeping the Qdrant index and `DATA_DIR` page images together, calling the API over HTTP (document identity, scores, `/ask`, the errors to handle), using the modules as a library, bringing your own embedder, and testing an integration without a model or API key. Every example was run and its output copied from the run.
- The guide records that dispatch cannot reach facsimile yet: dispatch's HTTP adapter calls `GET /healthz` and `POST /query` and needs a `confidence`, and facsimile serves `/health` and `/ask`. The README lists this under Known limits and links the docs.
- Docs only; no code change. 215 tests, unchanged.

### Fixed: 2026-12-21 (page images written before indexing)
- `POST /ingest` now writes each new page image to a hidden temporary file in the document's folder (`.ingest-<token>-page_NNNN.png`) before embedding and indexing, and renames them over the served images only once the index holds the new version. Before, the images were written after indexing, so a write that failed partway (a full disk, say) left the index on the new version while page 1 was new and the later pages were the old ones.
- A failed image write now returns `500` before the index changes, and the files written so far are deleted. A failed embed or index also deletes the temporary files. A first ingest that fails leaves no empty page folder behind.
- `docs/api.md` and `docs/architecture.md` describe the new order; the `PROGRESS.md` known issue is narrowed to a rename failing partway.
- 6 new tests (2 fail on the old code); 215 total.

### Fixed: 2026-12-20 (citations across documents)
- `synthesize()` accepts `(doc_id, page_num, path)` triples as well as `(page_num, path)` pairs. When the pages span more than one document, each image is labelled `--- doc_id, Page N ---` instead of `--- Page N ---`, and the system prompt asks for `[doc_id, Page N]` citations. Before, page 7 of `report-a` and page 7 of `report-b` got the same label, so neither the model nor the caller could tell them apart.
- New `PageRef(doc_id, page_num)` and `Answer.cited`: the shown pages the answer cites, in the order they were passed in. A qualified citation gives that page (quotes and case tolerated, document names matched literally); a bare `[Page N]` gives every shown page numbered N; citations of pages not shown are left out. `Answer.cited_pages` still lists every cited page number and now includes those from qualified citations.
- `POST /ask` passes each page's `doc_id` to `synthesize()` and returns a new `cited` field (`[{doc_id, page_num}]`). `cited_pages` is unchanged.
- The viewer highlights a page only when its document and page number are both cited (it used to match on page number alone, so page 7 of every retrieved document lit up), and its badge names the document.
- `docs/api.md`, `docs/openapi.json`, `docs/architecture.md` and the README describe the new field and citation form; the README known limit about bare page numbers is replaced by the narrower one that remains.
- 16 new tests; 209 total.

### Fixed: 2026-12-11 (ingest order)
- `POST /ingest` now writes a document's page images only after its new version has been embedded and indexed. Before, it saved the images first, so a re-ingest that failed while embedding or indexing left `GET /pages` and `/ask` showing the new pages while the index still held the old vectors (a 1-page `report.pdf` re-ingested with a different page size kept serving the new 625 x 625 image after a 500). Now a failed re-ingest leaves the images on disk unchanged.
- `POST /ingest` rasterizes the PDF once and embeds those same images, instead of rendering it a second time inside `ingest_and_store()` from a temporary copy.
- New `embed_pages(images, embedder, doc_id, doc_path)` and `store_records(client, records, doc_id)` in `facsimile/ingest/pipeline.py`, exported from `facsimile.ingest`. `ingest_pdf()` and `ingest_and_store()` are built on them and behave as before.
- `doc_path` for documents uploaded through the API is now the uploaded filename (`report.pdf`). Before, it was the path of the temporary file the endpoint had already deleted.
- `docs/architecture.md`, `docs/api.md` and the README examples describe the new order and `doc_path`.
- 9 new tests (5 API tests fail on the previous code, one existing test now patches `store_records`); 193 total.

### Fixed: 2026-11-09 (stale page images)
- Re-ingesting a shorter document through `POST /ingest` now deletes its page images numbered beyond the new last page, so `GET /pages/{doc_id}/{n}` returns 404 for pages the document no longer has (a 3-page `report.pdf` re-ingested as 1 page kept serving pages 2 and 3). Other files in the document's folder, including PNGs not named `page_<number>.png`, are left alone, and the cleanup runs only after the index update succeeds, so a failed re-ingest keeps the images of the pages the index still holds.
- `POST /ingest` refuses with 422 a filename whose stem is only dots. `Path("...pdf").stem` is `..`, so such an upload wrote its page images to the folder above `DATA_DIR` (and the new cleanup would have deleted files there); `..pdf` used `DATA_DIR` itself as the document folder.
- `GET /pages/{doc_id}/{n}` returns 404 for a `doc_id` of `.` or `..`; before, `GET /pages/%2E%2E/1` served a `page_0001.png` from the folder above `DATA_DIR`.
- `docs/api.md`, `docs/architecture.md` and `docs/openapi.json` describe the re-ingest behaviour and the new 422; the README drops the stale-images known limit.
- 10 new tests (7 fail on the previous code); 184 total.

### Fixed: 2026-11-08 (embedder setting)
- The API now picks its embedder at startup from `FACSIMILE_EMBEDDER`: `stub` (the default), `colpali` or `colqwen`. `FACSIMILE_EMBED_MODEL` overrides the Hugging Face checkpoint and `FACSIMILE_EMBED_DEVICE` sets the torch device (`cpu` by default). Before this the server always used `StubEmbedder`, so `/retrieve` and `/ask` returned arbitrary pages whatever was configured, and `docs/architecture.md` described a setting that did not exist.
- New `make_embedder(name, model_name=None, device="cpu")` and `EMBEDDER_NAMES` in `facsimile/ingest/embed.py`, exported from `facsimile.ingest`.
- Startup fails with a clear error for an unknown embedder name, for a model name given with the stub, and for `colpali` or `colqwen` without `pip install -e ".[embed]"`, rather than quietly running the stub.
- With the stub, startup logs a warning that retrieval is random and names the setting to change.
- README, `docs/api.md` and `docs/architecture.md` document the three variables and the need to re-ingest after changing the embedder.
- 13 new tests (9 for `make_embedder`, 4 for startup); 174 total.

### Fixed: 2026-10-06 (re-ingest)
- Page point IDs are now the first 8 bytes of a SHA-256 hash of `[doc_id, page_num]` instead of Python's `hash()`. Python salts string hashes per process, so the old IDs changed on every restart and each re-ingest into a persistent Qdrant added a second copy of every page (three re-ingests of a 3-page PDF left 9 points, and the top 4 results were copies of page 1).
- `ingest_and_store()` now deletes any other point stored for the document after upserting the new pages, using the new `delete_other_pages()` in `facsimile/index/store.py`. A document that gets shorter no longer keeps its removed pages, and duplicates left by the old ID scheme are cleared the first time a document is re-ingested.
- `docs/architecture.md` no longer claims the `hash()`-based IDs were stable across runs.
- 9 regression tests, including one that ingests the same PDF from two processes with different hash seeds into an on-disk Qdrant; 161 total.

### Added — 2026-06-30 (architecture)
- Architecture dossier at `docs/architecture.md`: component map, ingest and query data-flow Mermaid diagrams, key design decisions and trade-offs (late-interaction MaxSim, Embedder protocol, vision-LLM synthesis, idempotent point IDs), external dependency table, milestone-to-code mapping, and deployment topology.

### Added — 2026-06-30 (api-reference)
- API reference documentation: `docs/api.md` — full endpoint reference covering auth, env vars, request/response shapes, path parameters, error cases, and a typical workflow.
- `docs/openapi.json` — machine-readable OpenAPI 3.1 spec generated from the live FastAPI app; importable into Postman, Insomnia, or any OpenAPI-compatible tooling.

### Added — 2026-06-30 (docs)
- Inline documentation pass across the entire public surface: `Attributes:` sections on all dataclasses (`PageRecord`, `RetrievedPage`, `Answer`, `BenchResult`, `BenchSummary`); class docstrings and field docs on all Pydantic request/response models; `Args:` block for `StubEmbedder.__init__`; docstring on `_page_image_path` helper.
- `facsimile/ingest/__init__.py` now exports and documents the full ingest public surface (`Embedder`, `StubEmbedder`, `ColPaliEmbedder`, `ColQwenEmbedder`, rasterize functions, pipeline functions).
- `facsimile/index/__init__.py` now exports and documents the full index public surface (`PageRecord`, `ensure_collection`, `upsert_pages`, `query_pages`, client helpers).
- `facsimile/viewer/__init__.py` now exports `viewer_html`.
- `facsimile/api/__init__.py` updated with usage example (import path and uvicorn invocation).

### Added — 2026-06-30 (M5)
- M5 ship: `POST /ingest` — upload PDF, rasterize pages to `DATA_DIR`, embed and index via Qdrant.
- `POST /retrieve` — query the visual index; return scored `PageInfo` objects.
- `POST /ask` — retrieve top pages, load their rasterized PNGs, pass to `synthesize()`, return `AskResponse` with answer text, cited pages, and retrieved page metadata.
- `GET /pages/{doc_id}/{page_num}` — serve a rasterized page image as PNG.
- `GET /viewer` — interactive page-highlight viewer: dark-mode HTML SPA that calls `/ask`, renders retrieved page images, and highlights cited pages with a gold border.
- `facsimile/viewer/app.py` — `viewer_html()` function returning the full single-page application template.
- `python-multipart>=0.0.12` added to core dependencies (required for FastAPI file upload).
- 27 new tests covering all new endpoints; 152 total.

### Added — 2026-06-30 (M4)
- M4 benchmark: `facsimile/bench/questions.py` — `BenchQuestion` dataclass and `load_questions()` JSON loader.
- `facsimile/bench/text_pipeline.py` — keyword-overlap text pipeline (`_tokenize`, `_score`, `extract_page_texts`, `text_retrieve`) as the comparison baseline for visual retrieval.
- `facsimile/bench/runner.py` — `run_benchmark()` evaluates each question through the visual and text pipelines and returns `BenchResult` per question; `summarize_results()` aggregates into `BenchSummary` with overall and per-type accuracy metrics.
- `facsimile/bench/__init__.py` updated to export the full public surface.
- `bench/sample_questions.json` — sample annual-report question set (5 table/chart questions).
- 45 new tests covering all benchmark modules; 125 total.

### Added — 2026-06-30 (M3)
- M3 vision synthesis: `facsimile/answer/synthesizer.py` — `synthesize()` encodes retrieved page images as base64 PNG, sends them with a grounded-answer system prompt to a Claude vision model, extracts `[Page N]` citations from the response, and returns an `Answer(text, cited_pages, model)` dataclass.
- `facsimile/answer/__init__.py` now exports `Answer` and `synthesize`.
- `anthropic>=0.40` added to core dependencies.
- 21 new tests covering citation extraction, multi-page batching, error handling, and mock-API round-trips; 80 total.

### Added — 2026-06-29 (M2)
- M2 retrieval: `embed_queries` method added to `Embedder` protocol, `StubEmbedder`, `ColPaliEmbedder`, and `ColQwenEmbedder`.
- `facsimile/retrieve/retriever.py`: `Retriever` class and `RetrievedPage` dataclass — query text → Qdrant MaxSim → scored page list.
- `facsimile/retrieve/__init__.py` now exports the public retrieval surface.
- 14 new tests covering query embedding, protocol compliance, and end-to-end retrieval; 59 total.

### Added — 2026-06-29
- M1 visual embedding: `Embedder` protocol; `StubEmbedder` (deterministic, no model required); `ColPaliEmbedder` and `ColQwenEmbedder` wrappers (optional `pip install facsimile[embed]`).
- `facsimile/ingest/pipeline.py`: `ingest_pdf` and `ingest_and_store` — single-call PDF → embeddings → Qdrant pipeline.
- 17 new tests covering embedding shape, determinism, and end-to-end ingest round-trips; 35 total.
- M0 scaffold: project layout (`ingest/`, `index/`, `retrieve/`, `answer/`, `bench/`, `api/`, `viewer/`).
- `facsimile/ingest/rasterize.py`: PDF → PIL Images via pypdfium2 (`rasterize_pdf`, `rasterize_bytes`, `page_count`).
- `facsimile/index/store.py`: Qdrant multivector collection setup with MaxSim comparator, `upsert_pages`, `query_pages`.
- 18 tests covering rasterization and the multivector store (in-memory Qdrant, no server required).
- GitHub Actions CI workflow.
