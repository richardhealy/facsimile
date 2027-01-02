# facsimile

Visual document RAG using late-interaction page-image embeddings.

**Problem:** Text extraction destroys exactly what carries meaning in real business documents — a table's structure, a chart's values, a form's layout. `facsimile` skips the OCR step entirely and retrieves over page images directly.

**How it works:**
1. Each PDF page is rasterized to an image.
2. A visual encoder (ColPali/ColQwen) turns each page into a set of patch-level vectors.
3. Patch vectors are stored in Qdrant with multivector/MaxSim support — late-interaction scoring at query time.
4. The top-matching pages are fed to a vision LLM which reads the table or chart as rendered and cites the page.

## Status

M0–M5 complete: Scaffold, Visual embedding, Retrieval, Vision synthesis, Benchmark, and Ship. See [PROGRESS.md](PROGRESS.md) for the full roadmap.

Known limits (details in [PROGRESS.md](PROGRESS.md)):

- The API defaults to the stub embedder, so retrieval over HTTP is random until you set `FACSIMILE_EMBEDDER` (see [Environment variables](#environment-variables)).
- If the model cites a bare `[Page N]` while the retrieved pages come from more than one document, `cited` lists every retrieved page numbered N, since the citation does not say which one. The model is asked to cite `[doc_id, Page N]` in that case.
- Cost per page is measured with the stub embedder only; the ColPali and ColQwen2 vector cost and embedding time have not been run here (see [Cost per page](#cost-per-page)).
- [dispatch](https://github.com/richardhealy/dispatch) cannot route to facsimile yet: it expects `GET /healthz` and `POST /query`, and facsimile serves `/health` and `/ask` (see [docs/integration.md](docs/integration.md#5-routing-from-dispatch)).

## Documentation

The [docs index](docs/README.md) says which guide to read for what.

- [docs/howto.md](docs/howto.md): recipes for benchmarking your own PDF, searching one document, removing a document, switching to a real embedder and checking storage cost.
- [docs/integration.md](docs/integration.md): running the service, calling it over HTTP or as a library, errors to handle, and testing an integration without a model.
- [docs/api.md](docs/api.md): every endpoint, request and response ([OpenAPI spec](docs/openapi.json)).
- [docs/architecture.md](docs/architecture.md): how the parts fit together and why.

## Quickstart

```bash
pip install -e ".[dev]"

# Start the API (in-memory Qdrant; add QDRANT_URL for a persistent server).
# With no FACSIMILE_EMBEDDER set it uses the stub embedder, whose vectors are
# random, so retrieval returns arbitrary pages. Fine for trying the endpoints.
uvicorn facsimile.api.main:app --reload

# For real retrieval, install the model extra and pick ColPali or ColQwen2
# (the first start downloads the model weights from Hugging Face, several GB):
#   pip install -e ".[embed]"
#   FACSIMILE_EMBEDDER=colpali uvicorn facsimile.api.main:app

# Ingest a PDF
curl -X POST http://localhost:8000/ingest \
  -F "file=@annual_report.pdf"
# → {"doc_id": "annual_report", "pages": 42}

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What was total revenue?", "top_k": 3}'
# → {"answer": "Total revenue was $4.2B [Page 7].", "cited_pages": [7],
#    "cited": [{"doc_id": "annual_report", "page_num": 7}], ...}

# Open the visual viewer
open http://localhost:8000/viewer
```

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Liveness check |
| `POST` | `/ingest` | Upload a PDF; rasterize, embed, and index every page |
| `POST` | `/retrieve` | Query the index; return top matching pages with scores |
| `POST` | `/ask` | Retrieve pages and synthesize a vision-LLM answer |
| `GET`  | `/pages/{doc_id}/{page_num}` | Serve a rasterized page image as PNG |
| `GET`  | `/viewer` | Interactive page-highlight viewer (HTML) |

### POST /ingest

```json
// multipart/form-data: file=<PDF bytes>
// Response:
{ "doc_id": "annual_report", "pages": 42 }
```

### POST /retrieve

```json
// Request:
{ "query": "What was EBITDA?", "top_k": 5 }
// Response:
{ "pages": [{ "doc_id": "annual_report", "page_num": 7, "score": 0.821, "doc_path": "annual_report.pdf" }] }
```

### POST /ask

```json
// Request:
{ "query": "What was total revenue?", "top_k": 3 }
// Response:
{
  "answer": "Total revenue was $4.2B as shown in the income statement [Page 7].",
  "cited_pages": [7],
  "cited": [{ "doc_id": "annual_report", "page_num": 7 }],
  "model": "claude-opus-4-8",
  "retrieved_pages": [{ "doc_id": "annual_report", "page_num": 7, "score": 0.821, "doc_path": "annual_report.pdf" }]
}
```

When the retrieved pages come from more than one document, the answer cites `[doc_id, Page N]` and `cited` names the document of each cited page, so page 7 of two reports can be told apart. The viewer highlights cited pages by document and page number.

## Benchmark

`facsimile` includes a built-in benchmark comparing the visual pipeline against a text-extraction baseline on table and chart questions.

| Metric | Visual pipeline | Text pipeline |
|--------|----------------|---------------|
| Answer accuracy | Expected substring in vision-LLM answer | Expected substring in extracted page text |
| Page accuracy | Correct page cited by vision LLM | Correct page in keyword-ranked top-k |

The text pipeline uses keyword-overlap scoring over raw `pypdfium2` text extraction — the approach most text RAG systems use. The visual pipeline uses late-interaction MaxSim retrieval and vision-LLM synthesis, so it reads tables and charts as rendered rather than as mangled text.

```python
from facsimile.bench import BenchQuestion, run_benchmark, summarize_results
from facsimile.retrieve.retriever import Retriever
from facsimile.ingest.embed import StubEmbedder  # replace with ColPaliEmbedder for real inference
from facsimile.index.store import get_memory_client, ensure_collection
from facsimile.ingest.pipeline import ingest_and_store

client = get_memory_client()
ensure_collection(client)
embedder = StubEmbedder()
ingest_and_store("annual_report.pdf", embedder, client)  # doc_id "annual_report"
retriever = Retriever(client, embedder)

questions = [
    BenchQuestion("What was total revenue?", "revenue", correct_page=4, question_type="table"),
]
results = run_benchmark(questions, "annual_report.pdf", retriever)
summary = summarize_results(results)
print(f"Visual answer accuracy: {summary.visual_answer_accuracy:.0%}")
print(f"Text answer accuracy:   {summary.text_answer_accuracy:.0%}")
```

The index can hold other documents as well: the visual pipeline only retrieves pages of the PDF being benchmarked, found by its `doc_id`. That defaults to the file stem, as `ingest_and_store` and `POST /ingest` use; pass `doc_id=` if you ingested it under another name. If the index holds no pages for that `doc_id`, `run_benchmark` raises `ValueError`. `Retriever.retrieve(query, top_k, doc_id=...)` limits any search to one document in the same way.

A ready-to-use question template is at [`bench/sample_questions.json`](bench/sample_questions.json).

## Cost per page

Keeping the page image as the unit costs storage. `python -m facsimile.bench.measure` reports, for one PDF, what each page costs the visual pipeline (the PNG that `POST /ingest` writes, plus the patch vectors in its Qdrant point as float32) and what the text baseline keeps (the page's UTF-8 text layer), and times the embedder. It stores nothing.

```bash
python -m facsimile.bench.measure annual_report.pdf                      # stub embedder
python -m facsimile.bench.measure annual_report.pdf --embedder colpali   # needs the embed extra
```

On the 11-page A4 assay dossier PDF with the stub embedder (31 December 2026):

```
Visual pipeline: 3,104.9 KB (3,016.9 KB images + 88.0 KB vectors), 282.3 KB per page
Text pipeline:   19.6 KB, 1.8 KB per page
Ratio: the visual pipeline stores 158x the text pipeline
```

Page images ran from 99 KB (the title page) to 426 KB at 150 DPI. The stub emits 16 vectors a page, so its vector figure is a floor: ColPali v1.2 reads a 448 x 448 image in 14-pixel patches, which is over 1,000 vectors (about 0.5 MB as float32) a page. That model figure has not been measured in this repo; run the command with `--embedder colpali` to get it. Qdrant's HNSW index and the payload are not counted. From Python, `facsimile.bench.measure_cost(pdf, embedder)` returns the same numbers as a `CostReport`.

## Requirements

- Python ≥ 3.11
- [Qdrant](https://qdrant.tech/) (Docker: `docker run -p 6333:6333 qdrant/qdrant`) — optional; defaults to in-memory mode

## Install

```bash
# Core + tests
pip install -e ".[dev]"

# With real ColPali/ColQwen inference (requires GPU for practical speed)
pip install -e ".[embed]"
```

## Run tests

```bash
pytest
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_URL` | *(in-memory)* | Qdrant server URL, e.g. `http://localhost:6333` |
| `DATA_DIR` | `facsimile_data` | Directory where rasterized page images are stored |
| `ANTHROPIC_API_KEY` | *(required for /ask)* | API key for the Claude vision model |
| `FACSIMILE_EMBEDDER` | `stub` | Page and query embedder: `stub` (random vectors, no model), `colpali` or `colqwen` (both need `pip install -e ".[embed]"`). An unknown name stops startup. |
| `FACSIMILE_EMBED_MODEL` | *(model default)* | Hugging Face checkpoint for `colpali` (default `vidore/colpali-v1.2`) or `colqwen` (default `vidore/colqwen2-v1.0`). Setting it with the stub stops startup. |
| `FACSIMILE_EMBED_DEVICE` | `cpu` | Torch device for the model, e.g. `cuda` or `mps`. |

Vectors from different embedders cannot be compared, so after changing `FACSIMILE_EMBEDDER` or `FACSIMILE_EMBED_MODEL` against a persistent Qdrant, re-ingest your documents.

## Architecture

```
facsimile/
  ingest/    # PDF → page images (rasterize.py) + visual embeddings (embed.py)
  index/     # Qdrant multivector store (store.py)
  retrieve/  # late-interaction MaxSim scoring (retriever.py, scorer.py)
  answer/    # vision-LLM synthesis + citations (synthesizer.py)
  bench/     # table/chart benchmark vs text pipeline; per-page cost report (cost.py, measure.py)
  api/       # FastAPI application (main.py)
  viewer/    # page-highlight viewer HTML template (app.py)
```
