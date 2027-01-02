# facsimile: how-to guide

Short recipes for jobs that come up once facsimile is running. Each one says
what to run and what to expect. For running the service and calling it from
another system, see [integration.md](integration.md); for every endpoint, see
[api.md](api.md).

The outputs below were produced by running the code on this branch against
`assay-dossier.pdf`, the 12-page dossier PDF from the
[assay](https://github.com/richardhealy/assay) repository, on 2 January 2027.
They use the stub embedder, whose vectors are random, so which pages the
visual pipeline finds is not meaningful. The text pipeline's results are real.

- [Benchmark your own PDF against the text baseline](#benchmark-your-own-pdf-against-the-text-baseline)
- [Search one document](#search-one-document)
- [Remove a document](#remove-a-document)
- [Switch from the stub to ColPali or ColQwen2](#switch-from-the-stub-to-colpali-or-colqwen2)
- [Check what a PDF will cost to store](#check-what-a-pdf-will-cost-to-store)

---

## Benchmark your own PDF against the text baseline

The benchmark asks each question of both pipelines and records whether each
found the right page and the expected answer. You need a PDF, a question file
and an index that holds the PDF.

**1. Write the question file.** It is a JSON array; each object has the fields
of `BenchQuestion` (`facsimile/bench/questions.py`). `question_type` is
optional and defaults to `"table"`. `expected_answer` is a substring matched
without regard to case, and `correct_page` is 1-based.

```json
[
  {"question": "Which model is cheapest in the world-capitals matrix?",
   "expected_answer": "budget", "correct_page": 10, "question_type": "table"},
  {"question": "Where does the runner live in the code?",
   "expected_answer": "src/runner", "correct_page": 4, "question_type": "table"},
  {"question": "What ExactMatch score did the gate report on pull request 1?",
   "expected_answer": "0.667", "correct_page": 11, "question_type": "text"}
]
```

[`bench/sample_questions.json`](../bench/sample_questions.json) is a template
for a financial report.

**2. Ingest the PDF and run the benchmark.**

```python
from pathlib import Path

from facsimile.bench import load_questions, run_benchmark, summarize_results
from facsimile.index.store import ensure_collection, get_memory_client
from facsimile.ingest.embed import make_embedder
from facsimile.ingest.pipeline import ingest_and_store
from facsimile.retrieve.retriever import Retriever

questions = load_questions(Path("assay_questions.json"))

client = get_memory_client()
ensure_collection(client)
embedder = make_embedder("stub")          # "colpali" or "colqwen" for a real result
ingest_and_store("assay-dossier.pdf", embedder, client)  # doc_id "assay-dossier"
retriever = Retriever(client, embedder)

results = run_benchmark(questions, Path("assay-dossier.pdf"), retriever)
for r in results:
    print(f"{r.question_type:5} p{r.correct_page:<2} text pages {r.text_retrieved_pages} "
          f"hit={r.text_page_hit} correct={r.text_correct} | visual cited {r.visual_cited_pages}")

s = summarize_results(results)
print(f"text:   answer {s.text_answer_accuracy:.0%}, page {s.text_page_accuracy:.0%}")
print(f"visual: answer {s.visual_answer_accuracy:.0%}, page {s.visual_page_accuracy:.0%}")
print("by type:", {t: round(v["text_page_accuracy"], 2) for t, v in s.by_type.items()})
```

As written, the visual side calls Claude once per question, so it needs
`ANTHROPIC_API_KEY`. The run below had no key: it passed
`synthesizer_fn=first_page_only`, a stand-in that cites the first page it is
shown and answers nothing. So the visual figures are the stub's random pages,
and only the text figures mean anything:

```text
table p10 text pages [10, 7, 3] hit=True correct=True | visual cited [8]
table p4  text pages [11, 4, 8] hit=True correct=True | visual cited [4]
text  p11 text pages [8, 10, 11] hit=True correct=True | visual cited [8]
text:   answer 100%, page 100%
visual: answer 0%, page 33%
by type: {'table': 1.0, 'text': 1.0}
```

Things to know when reading the numbers:

- The text pipeline's answer is the full text of its top three pages joined
  together, so "correct" means the expected substring appears anywhere on
  those pages. The visual pipeline's answer is one or two sentences from the
  model. Short, common expected answers ("revenue", "budget") therefore favour
  the text side. Use specific values (`0.667`, a figure from a table) to make
  the comparison fair.
- The visual page hit counts the pages the model *cites*, not the pages
  retrieved. A model that answers correctly without a citation scores a page
  miss.
- The text pipeline only sees the PDF's text layer. A scanned PDF with no text
  layer gives it nothing, which is the case facsimile is for.
- The index can hold other documents. The visual side only retrieves pages
  whose `doc_id` is the PDF's file stem; pass `doc_id=` if you ingested it
  under another name. With no pages for that `doc_id`, `run_benchmark` raises
  `ValueError`.
- Each question costs one Claude call with up to `top_k` page images
  (default 3).

---

## Search one document

The HTTP API always searches every indexed document. From Python,
`Retriever.retrieve()` and `query_pages()` take `doc_id=` to search one:

```python
retriever = Retriever(client, embedder)   # index holds assay-dossier and old_policy
print("all:", [(p.doc_id, p.page_num) for p in retriever.retrieve("refund window", top_k=4)])
print("one:", [(p.doc_id, p.page_num) for p in retriever.retrieve("refund window", top_k=4, doc_id="old_policy")])
print("unknown doc_id:", retriever.retrieve("refund window", doc_id="no_such_doc"))
```

```text
all: [('old_policy', 2), ('assay-dossier', 8), ('assay-dossier', 6), ('assay-dossier', 4)]
one: [('old_policy', 1), ('old_policy', 2)]
unknown doc_id: []
```

The filter is a Qdrant payload match on `doc_id`, so it is exact and case
sensitive. An unknown `doc_id` returns an empty list, not an error. The page
order differs between the two calls because the stub's vectors depend on the
order of calls, not on the query.

---

## Remove a document

There is no delete endpoint. A document lives in two places, its points in
Qdrant and its page images in `DATA_DIR/<doc_id>/`, and both have to go.

With an empty keep list, `delete_other_pages()` in
`facsimile/index/store.py` deletes every point stored for a `doc_id`:

```python
import shutil
from pathlib import Path

from facsimile.index.store import COLLECTION_NAME, delete_other_pages

print("points before:", client.count(COLLECTION_NAME).count)
delete_other_pages(client, "old_policy", [])
print("points after: ", client.count(COLLECTION_NAME).count)
print("one after removal:", retriever.retrieve("refund window", doc_id="old_policy"))

shutil.rmtree(Path("facsimile_data") / "old_policy")   # the API's page images
```

```text
points before: 14
points after:  12
one after removal: []
```

The run above used an in-memory client, so it ran in the same process as the
ingest. A running server with the default in-memory Qdrant cannot be reached
from outside: its index is private to the process and goes when it stops. With
`QDRANT_URL` set, connect to the same server with
`get_client("http://localhost:6333")` and run the same call. This was not run
against a Qdrant server here.

Delete the points first and the images second. In the other order there is a
window where `/ask` still retrieves the document's pages, finds no images for
them and drops them, so the answer is built from fewer pages than `top_k`, or,
if every retrieved page was that document's, is a message asking you to
re-ingest it.

To replace a document rather than remove it, upload the new version under the
same filename: `POST /ingest` overwrites its pages, deletes pages the new
version no longer has and swaps the images in (see
[integration.md, section 3.1](integration.md#31-document-identity)).

---

## Switch from the stub to ColPali or ColQwen2

The steps, from `facsimile/api/main.py` and `facsimile/ingest/embed.py`. This
has not been run here: it needs torch and a download of several GB.

1. Install the model extra: `pip install -e ".[embed]"`.
2. Set `FACSIMILE_EMBEDDER=colpali` (checkpoint `vidore/colpali-v1.2`) or
   `colqwen` (`vidore/colqwen2-v1.0`). `FACSIMILE_EMBED_MODEL` picks another
   checkpoint, and `FACSIMILE_EMBED_DEVICE` sets the torch device (`cuda` or
   `mps`; the default is `cpu`, which is slow).
3. Restart the server. The first start downloads the weights. If the extra is
   missing, or the name is unknown, startup stops with an error instead of
   falling back to the stub.
4. Re-ingest every document. Vectors from different embedders cannot be
   compared, and until a document is re-ingested its old vectors stay in the
   index and keep coming back in searches. Re-ingesting overwrites each page's
   point, since point IDs depend only on `doc_id` and page number. If you
   cannot re-ingest everything at once, point `QDRANT_URL` at an empty Qdrant
   instead, so old and new vectors never mix.

---

## Check what a PDF will cost to store

Before ingesting a large set, measure one typical PDF. This stores nothing:

```bash
python -m facsimile.bench.measure assay-dossier.pdf                      # stub
python -m facsimile.bench.measure assay-dossier.pdf --embedder colpali   # needs the embed extra
```

`--dpi` changes the rasterization resolution (default 150, as `POST /ingest`
uses). The stub's vector figure is a floor: it emits 16 vectors a page, and
ColPali v1.2's 448 x 448 input in 14-pixel patches comes to over 1,000 (not
measured here). On the 12-page PDF above the stub run printed:

```text
Visual pipeline: 3,366.1 KB (3,270.1 KB images + 96.0 KB vectors), 280.5 KB per page
Text pipeline:   21.5 KB, 1.8 KB per page
Ratio: the visual pipeline stores 156x the text pipeline
```

The README's
[Cost per page](../README.md#cost-per-page) section has a full run and how to
read it.
