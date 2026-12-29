# facsimile: integration guide

This guide is for someone putting facsimile inside another system. There are
two ways in:

- **Over HTTP**: run the FastAPI service and call `/ingest`, `/retrieve`,
  `/ask` and `/pages`. Use this when the caller is another service or another
  language.
- **As a Python library**: import the ingest, index, retrieve and answer
  modules directly. Use this when the caller is Python and you want to own
  storage, page images and the Claude client yourself.

Every example below was run against the code on this branch. Outputs are
copied from those runs. They use the stub embedder, so the retrieval scores and
page order are not meaningful, only the shapes are.

For the full request and response schemas see [api.md](api.md). For how the
parts fit together see [architecture.md](architecture.md).

---

## 1. Install

```bash
git clone https://github.com/richardhealy/facsimile.git
cd facsimile

# Core, API and tests. No torch, no model download.
pip install -e ".[dev]"

# Real visual retrieval (ColPali or ColQwen2). Pulls in torch, and the first
# start downloads several GB of model weights from Hugging Face.
pip install -e ".[embed]"
```

Python 3.11 or later. CI runs 3.12.

---

## 2. Run the service

```bash
FACSIMILE_EMBEDDER=colpali \
QDRANT_URL=http://localhost:6333 \
DATA_DIR=/var/lib/facsimile/pages \
ANTHROPIC_API_KEY=... \
uvicorn facsimile.api.main:app --host 0.0.0.0 --port 8000
```

What each setting does, and what happens when it is left out:

| Variable | Left out | Notes |
|---|---|---|
| `FACSIMILE_EMBEDDER` | `stub`: random vectors, so retrieval returns arbitrary pages. Startup logs a warning. | `colpali` or `colqwen` need the `embed` extra. An unknown name stops startup with a `ValueError`. |
| `FACSIMILE_EMBED_MODEL` | The class default (`vidore/colpali-v1.2` or `vidore/colqwen2-v1.0`). | Setting it with the stub stops startup. |
| `FACSIMILE_EMBED_DEVICE` | `cpu` | `cuda` or `mps` for practical speed. |
| `QDRANT_URL` | In-memory Qdrant inside the process. The index is lost on every restart. | Point it at a Qdrant server to keep the index. |
| `DATA_DIR` | `facsimile_data` in the working directory. | Page PNGs live here: `{DATA_DIR}/{doc_id}/page_NNNN.png`. |
| `ANTHROPIC_API_KEY` | `/ask` fails with `500` (see section 3.4). | Only `/ask` needs it. |

### Keep the index and the page images together

facsimile keeps state in two places: the vectors in Qdrant and the page
images in `DATA_DIR`. `/ask` needs both, because it retrieves from Qdrant and
then sends the matching PNGs to Claude. Persist both, or neither.

With the default in-memory Qdrant, a restart empties the index but leaves the
images on disk. Restarting the server after the ingests in section 3 gave:

```text
POST /retrieve  {"pages":[]}
POST /ask       {"answer":"No pages are indexed. Ingest a document first.","cited_pages":[],"cited":[],"model":"none","retrieved_pages":[]}
GET  /pages/annual_report/2   200
```

So `/pages` still serves images for a document the index no longer holds.
Re-ingest after a restart, or set `QDRANT_URL`. The reverse case (index kept,
images gone) makes `/ask` return a message asking you to re-ingest the
document, with `model` set to `"none"`.

### Changing the embedder

Vectors from different embedders cannot be compared. After changing
`FACSIMILE_EMBEDDER` or `FACSIMILE_EMBED_MODEL` against a persistent Qdrant,
re-ingest every document.

### What the service does not do

- **No authentication.** Put it behind a reverse proxy or gateway that handles
  auth before exposing it.
- **No choice of Claude model over HTTP.** `/ask` always uses the
  `synthesize()` default, `claude-opus-4-8`. Library callers can pass `model=`.
- **No background jobs.** `/ingest` rasterizes, embeds and indexes inside the
  request, so a long document with a real model on CPU holds the request open
  for a long time. Give clients a generous timeout.

---

## 3. Call it over HTTP

This client ingests two PDFs, retrieves pages, fetches one page image and
shows two error responses. It runs against the server from section 2 (here on
port 8417 with the stub embedder):

```python
import httpx

with httpx.Client(base_url="http://localhost:8417", timeout=120) as fx:
    # 1. Ingest. The doc_id is the filename stem.
    for name in ("annual_report.pdf", "pitch_deck.pdf"):
        with open(name, "rb") as f:
            r = fx.post("/ingest", files={"file": (name, f, "application/pdf")})
        r.raise_for_status()
        print("ingest", r.json())

    # 2. Retrieve the best pages for a question.
    r = fx.post("/retrieve", json={"query": "What was revenue?", "top_k": 3})
    r.raise_for_status()
    for p in r.json()["pages"]:
        print("page", p["doc_id"], p["page_num"], round(p["score"], 3))

    # 3. Fetch one page image to show next to an answer.
    first = r.json()["pages"][0]
    png = fx.get(f"/pages/{first['doc_id']}/{first['page_num']}")
    print("png", png.status_code, png.headers["content-type"], len(png.content), "bytes")

    # 4. Errors come back as JSON with a detail field.
    with open("notes.txt", "rb") as f:
        bad = fx.post("/ingest", files={"file": ("notes.txt", f, "text/plain")})
    print("bad upload", bad.status_code, bad.json())
    missing = fx.get("/pages/annual_report/9")
    print("missing page", missing.status_code, missing.json())
```

Output:

```text
ingest {'doc_id': 'annual_report', 'pages': 3}
ingest {'doc_id': 'pitch_deck', 'pages': 2}
page annual_report 2 2.562
page pitch_deck 1 2.397
page annual_report 1 2.388
png 200 image/png 44437 bytes
bad upload 422 {'detail': 'Only PDF files are accepted'}
missing page 404 {'detail': "Page 9 of 'annual_report' not found"}
```

### 3.1 Document identity

- The `doc_id` is the uploaded filename's stem, with any folder part dropped:
  `sub/Annual Report.pdf` becomes `Annual Report`. URL-encode it when you
  build a `/pages` path (`/pages/Annual%20Report/1` returns `200`).
- Uploading a file with the same stem **replaces** that document: its points
  are upserted, pages the new version lacks are deleted, and its images are
  swapped in. Two different files called `report.pdf` from two folders
  therefore overwrite each other. If your system can have that, rename files
  to something unique (a content hash, or your own document ID) before upload.
- A filename whose stem is only dots (`...pdf`) is refused with `422`.

### 3.2 Scores

`score` is Qdrant's MaxSim: for each query token, the cosine similarity of
the closest patch on the page, summed over the query's tokens. It is not a
probability, and its ceiling is the number of query tokens, which changes from
question to question. Do not compare scores across different questions or
treat a fixed value as a relevance cut-off.

### 3.3 Asking questions

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What was total revenue?", "top_k": 3}'
```

The response carries the answer text, `cited_pages` (page numbers only),
`cited` (each cited page with its `doc_id`), the model ID and every retrieved
page. Use `cited` to link an answer back to its pages: when the retrieved
pages come from more than one document, page 7 of two reports is only told
apart there. See [api.md](api.md#post-ask) for the full schema.

When nothing is indexed, `/ask` returns `200` with `"model": "none"` and an
explanatory `answer`. Check `model` (or an empty `retrieved_pages`) rather than
the status code to spot this.

### 3.4 Errors to handle

| Status | When | Body |
|---|---|---|
| `422` | Not a `.pdf` filename, a dots-only stem, or a request body that fails validation. | JSON with `detail`. |
| `404` | `/pages` for a page that has no image. | JSON with `detail`. |
| `503` | The store has not finished initialising (only during startup). | JSON with `detail`. |
| `500` | Anything that raises inside the request. Seen in testing: a `.pdf` file that is not a valid PDF, and `/ask` with no `ANTHROPIC_API_KEY`. A failed embed, index or disk write during `/ingest` also lands here. | Plain text `Internal Server Error`, not JSON. |

A failed `/ingest` leaves the previous version of that document in place
(index and images both), so retrying it is safe.

---

## 4. Use it as a library

The API is a thin layer over these functions. Calling them directly lets you
keep your own Qdrant client, store page images where you like, and pass your
own Anthropic client:

```python
from pathlib import Path

from facsimile.answer.synthesizer import synthesize
from facsimile.index.store import ensure_collection, get_memory_client
from facsimile.ingest.embed import make_embedder
from facsimile.ingest.pipeline import ingest_and_store
from facsimile.ingest.rasterize import rasterize_pdf
from facsimile.retrieve.retriever import Retriever

images_dir = Path("page_images")
client = get_memory_client()          # or get_client("http://localhost:6333")
ensure_collection(client)
embedder = make_embedder("stub")      # "colpali" or "colqwen" for real retrieval

for name in ("annual_report.pdf", "pitch_deck.pdf"):
    records = ingest_and_store(name, embedder, client)
    print(name, len(records), "pages,", len(records[0].vectors), "patch vectors per page")
    # The library does not keep page images: save them yourself for synthesis.
    out = images_dir / records[0].doc_id
    out.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(rasterize_pdf(name), start=1):
        img.save(out / f"page_{i:04d}.png")

retriever = Retriever(client, embedder)
pages = retriever.retrieve("What was revenue?", top_k=2)  # add doc_id="..." to search one document
for p in pages:
    print("retrieved", p.doc_id, p.page_num, round(p.score, 3))

answer = synthesize(
    "What was revenue?",
    [(p.doc_id, p.page_num, images_dir / p.doc_id / f"page_{p.page_num:04d}.png") for p in pages],
    anthropic_client=fake,  # leave out to use ANTHROPIC_API_KEY
)
print("answer:", answer.text)
print("cited_pages:", answer.cited_pages)
print("cited:", answer.cited)
```

In the run below, `fake` is a small stand-in for `anthropic.Anthropic()` whose
`messages.create` always replies `Revenue was 4.2bn [annual_report, Page 2].`,
so the example runs without an API key. Everything else is facsimile's own
output, including the labels it sent with each image:

```text
annual_report.pdf 3 pages, 16 patch vectors per page
pitch_deck.pdf 2 pages, 16 patch vectors per page
retrieved annual_report 2 2.562
retrieved pitch_deck 1 2.397
labels sent: ['--- annual_report, Page 2 ---', '--- pitch_deck, Page 1 ---', 'Question: What was revenue?']
answer: Revenue was 4.2bn [annual_report, Page 2].
cited_pages: [2]
cited: [PageRef(doc_id='annual_report', page_num=2)]
```

Points to know when using the library:

- `ingest_and_store()` rasterizes the PDF once for embedding and returns the
  records, but does not return or save the images. The example rasterizes a
  second time to save them. To avoid that, call `rasterize_pdf()` yourself,
  then `embed_pages(images, embedder, doc_id, doc_path)` and
  `store_records(client, records, doc_id)` from `facsimile.ingest.pipeline`,
  which is what `/ingest` does.
- `synthesize()` takes `(doc_id, page_num, image_path)` triples, highest
  relevance first. When they span more than one `doc_id`, each image is
  labelled with its document and the model is asked to cite
  `[doc_id, Page N]`. It also accepts bare `(page_num, image_path)` pairs for
  a single document. It raises `ValueError` on an empty list.
- `synthesize()` takes `model=` and `max_tokens=` (defaults
  `claude-opus-4-8` and `1024`).
- The store functions and `Retriever` take `collection_name=` (default
  `facsimile_pages`), so one Qdrant server can hold separate corpora. The API
  always uses the default.

### Bringing your own embedder

Anything with these two methods satisfies the `Embedder` protocol in
`facsimile/ingest/embed.py`:

```python
class Embedder(Protocol):
    def embed_images(self, images: list[Image.Image]) -> list[list[list[float]]]: ...
    def embed_queries(self, texts: list[str]) -> list[list[list[float]]]: ...
```

Each image or query becomes a list of patch or token vectors. The collection
is created for 128-dimensional vectors (`VECTOR_DIM` in
`facsimile/index/store.py`, the ColPali and ColQwen2 projection size), so a
model with a different width needs a different collection.

---

## 5. Routing from dispatch

The spec places facsimile as the visual branch that
[dispatch](https://github.com/richardhealy/dispatch) routes image-heavy
questions to, and dispatch has a `facsimile` backend with a
`DISPATCH_FACSIMILE_URL` setting. **The two do not connect yet.** dispatch's
HTTP adapter (`src/dispatch/backends/http.py`) expects every backend to serve:

- `GET /healthz`, any `2xx` meaning ready, and
- `POST /query` taking `{"question": ..., "top_n": ...}` and returning
  `{"answer", "confidence", "cost_usd", "citations", "abstained"}`, with
  `confidence` required.

facsimile serves `GET /health` and `POST /ask` with a different body, so
pointing dispatch at it marks the backend unhealthy (`/healthz` is a `404`),
and every question routed to it fails as backend unavailable: dispatch
then escalates to another backend when escalation is on, and returns `503`
when it is off. Closing the gap needs an adapter, either a
`/healthz` and `/query` pair in facsimile or a translating shim in front of
it. It is not built because facsimile has no confidence figure to report: its
MaxSim scores depend on query length (section 3.2) and the model does not
return one. How to
derive one is an open decision.

---

## 6. Testing an integration without a model or API key

The API keeps its components in a module-level `_state` object. Tests can
wire it to an in-memory Qdrant and the stub embedder without running the
startup hook or setting any environment variable, and patch `synthesize` to
skip the Claude call. This test passes against the current code:

```python
import io
from unittest.mock import patch

import pypdfium2 as pdfium
from fastapi.testclient import TestClient

from facsimile.answer.synthesizer import Answer, PageRef
from facsimile.api.main import _state, app
from facsimile.index.store import ensure_collection, get_memory_client
from facsimile.ingest.embed import StubEmbedder


def blank_pdf(pages: int) -> bytes:
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        doc.new_page(width=612, height=792)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_ask_round_trip(tmp_path):
    client = get_memory_client()
    ensure_collection(client)
    _state.initialise(client, StubEmbedder(), tmp_path)  # no lifespan, no env vars
    api = TestClient(app)

    r = api.post("/ingest", files={"file": ("report.pdf", blank_pdf(2), "application/pdf")})
    assert r.json() == {"doc_id": "report", "pages": 2}

    canned = Answer(
        text="Revenue was 4.2bn [Page 1].",
        cited_pages=[1],
        model="stub",
        cited=[PageRef("report", 1)],
    )
    with patch("facsimile.answer.synthesizer.synthesize", return_value=canned):
        body = api.post("/ask", json={"query": "Revenue?", "top_k": 2}).json()

    assert body["cited"] == [{"doc_id": "report", "page_num": 1}]
    assert len(body["retrieved_pages"]) == 2
```

Patch `facsimile.answer.synthesizer.synthesize` (the module attribute), not
the name in your own module: the API calls it through the module, as the
project's own tests in `tests/test_api.py` do.

The stub's vectors come from a seeded random generator, so they depend on the
order of calls, not on the page or query content. Tests that assert which page
ranks first are testing the stub, not your integration.
