"""Vision-LLM synthesis over retrieved page images.

The public entry point is :func:`synthesize`. It feeds up to *top_k* page
images to a Claude vision model and returns a grounded answer that cites
the page numbers the model drew from.

Page-citation extraction is light-weight: the model is prompted to emit
citations as ``[Page N]`` markers in its answer text, and we scan for them
with a regex.  The raw text is returned unchanged so the caller can render
or reformat it however they like.

When the pages come from more than one document, each image is labelled with
its document as well as its page number, and the model is asked to cite
``[doc_id, Page N]``.  Without that, page 7 of two reports carried the same
label and the same citation, and nothing could say which one was meant.
"""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class PageRef:
    """One page of one document.

    Attributes:
        doc_id: The document the page belongs to, or ``None`` when the caller
            passed bare ``(page_number, path)`` pairs to :func:`synthesize`.
        page_num: 1-based page number within the document.
    """

    doc_id: str | None
    page_num: int


@dataclass
class Answer:
    """A vision-grounded answer produced by :func:`synthesize`.

    Attributes:
        text: Raw model response text, including ``[Page N]`` or
            ``[doc_id, Page N]`` citation markers.
        cited_pages: Sorted list of every page number cited in the response
            text, whichever document it names and whether or not that page
            was shown to the model.
        model: Exact model ID string echoed from the API response.
        cited: The shown pages the answer cites, in the order they were
            passed in.  A ``[doc_id, Page N]`` citation gives that page; a
            bare ``[Page N]`` gives every shown page numbered N (one page when
            all pages come from one document, possibly several when they do
            not).  Citations of pages that were not shown are left out.
    """

    text: str
    cited_pages: list[int]
    model: str
    cited: list[PageRef] = field(default_factory=list)


_CITATION_RE = re.compile(r"\[Page\s+(\d+)\]", re.IGNORECASE)

_SYSTEM_PROMPT = (
    "You are a document analysis assistant. "
    "You are shown one or more pages from a document (images). "
    "Answer the user's question using only the information visible in the pages. "
    "Cite every page you draw from using the marker [Page N], e.g. [Page 3]. "
    "If you cannot find the answer in the provided pages, say so clearly."
)

_MULTI_DOC_SYSTEM_PROMPT = (
    "You are a document analysis assistant. "
    "You are shown pages from more than one document (images). "
    "Each image is labelled with its document name and page number. "
    "Answer the user's question using only the information visible in the pages. "
    "Cite every page you draw from with its document name and page number, "
    "written as [document, Page N], e.g. [report-a, Page 3]. "
    "If you cannot find the answer in the provided pages, say so clearly."
)


def _normalise(
    page_images: list[tuple[int, Path]] | list[tuple[str, int, Path]],
) -> list[tuple[str | None, int, Path]]:
    entries: list[tuple[str | None, int, Path]] = []
    for item in page_images:
        if len(item) == 3:
            doc_id, page_num, path = item  # type: ignore[misc]
        else:
            page_num, path = item  # type: ignore[misc]
            doc_id = None
        entries.append((doc_id, int(page_num), Path(path)))
    return entries


def _extract_citations(
    text: str, shown: list[PageRef], multi_doc: bool
) -> tuple[list[int], list[PageRef]]:
    """Return ``(cited_pages, cited)`` for *text*; see :class:`Answer`."""
    numbers: set[int] = set()
    wanted: set[PageRef] = set()

    for m in _CITATION_RE.finditer(text):
        n = int(m.group(1))
        numbers.add(n)
        wanted.update(ref for ref in shown if ref.page_num == n)

    doc_ids = sorted({ref.doc_id for ref in shown if ref.doc_id}, key=len, reverse=True)
    if multi_doc and doc_ids:
        alternatives = "|".join(re.escape(d) for d in doc_ids)
        qualified = re.compile(
            rf"""\[\s*["']?({alternatives})["']?\s*,\s*Page\s+(\d+)\s*\]""",
            re.IGNORECASE,
        )
        by_lower = {d.lower(): d for d in doc_ids}
        for m in qualified.finditer(text):
            n = int(m.group(2))
            numbers.add(n)
            doc_id = m.group(1)
            doc_id = doc_id if doc_id in doc_ids else by_lower.get(doc_id.lower(), doc_id)
            ref = PageRef(doc_id, n)
            if ref in shown:
                wanted.add(ref)

    cited = [ref for ref in dict.fromkeys(shown) if ref in wanted]
    return sorted(numbers), cited


def _image_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def _load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def synthesize(
    question: str,
    page_images: list[tuple[int, Path]] | list[tuple[str, int, Path]],
    model: str = "claude-opus-4-8",
    max_tokens: int = 1024,
    anthropic_client: Any = None,
) -> Answer:
    """Feed retrieved page images to a Claude vision model and return a grounded answer.

    Args:
        question: The natural-language question to answer.
        page_images: Ordered list of ``(doc_id, page_number, image_path)``
            triples (or bare ``(page_number, image_path)`` pairs), highest
            relevance first.  Only paths to existing PNG/JPEG files are
            supported.  When the pages span more than one ``doc_id``, each
            image is labelled with its document and the model is asked to
            cite ``[doc_id, Page N]``.
        model: Claude model ID to use.
        max_tokens: Maximum number of tokens in the response.
        anthropic_client: An ``anthropic.Anthropic`` instance.  If *None*, one
            is constructed from the ``ANTHROPIC_API_KEY`` environment variable.

    Returns:
        :class:`Answer` with the model's response text, the page numbers
        cited in the response, the shown pages it cites, and the model ID used.

    Raises:
        ImportError: If the ``anthropic`` package is not installed.
        ValueError: If *page_images* is empty.
    """
    if not page_images:
        raise ValueError("page_images must contain at least one entry")

    try:
        import anthropic as _anthropic
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic' package is required for vision synthesis. "
            "Run: pip install anthropic"
        ) from exc

    client = anthropic_client or _anthropic.Anthropic()

    entries = _normalise(page_images)
    multi_doc = len({doc_id for doc_id, _, _ in entries}) > 1

    # Build the user message content: interleaved text labels + images.
    content: list[dict] = []
    for doc_id, page_num, img_path in entries:
        label = (
            f"--- {doc_id}, Page {page_num} ---"
            if multi_doc and doc_id
            else f"--- Page {page_num} ---"
        )
        content.append({"type": "text", "text": label})
        img = _load_image(Path(img_path))
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": _image_to_base64(img),
                },
            }
        )

    content.append({"type": "text", "text": f"Question: {question}"})

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=_MULTI_DOC_SYSTEM_PROMPT if multi_doc else _SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )

    text = response.content[0].text
    shown = [PageRef(doc_id, page_num) for doc_id, page_num, _ in entries]
    cited_pages, cited = _extract_citations(text, shown, multi_doc)

    return Answer(text=text, cited_pages=cited_pages, model=response.model, cited=cited)
