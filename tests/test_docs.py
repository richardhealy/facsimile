"""Checks that the docs point at files that exist and that the how-to's examples parse."""

import json
import re
from pathlib import Path

import pytest

from facsimile.bench import BenchQuestion, load_questions

ROOT = Path(__file__).resolve().parent.parent
DOCS = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]
LINK = re.compile(r"\]\(([^)\s]+)\)")


def _relative_links(md: Path) -> list[str]:
    targets = []
    for target in LINK.findall(md.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        targets.append(target.split("#", 1)[0])
    return targets


@pytest.mark.parametrize("md", DOCS, ids=lambda p: p.name)
def test_relative_links_point_at_existing_files(md):
    missing = [t for t in _relative_links(md) if not (md.parent / t).exists()]
    assert missing == []


def test_docs_index_lists_every_guide():
    index = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    for md in DOCS:
        if md.parent.name == "docs" and md.name != "README.md":
            assert f"({md.name})" in index, md.name


def test_howto_question_file_loads(tmp_path):
    howto = (ROOT / "docs" / "howto.md").read_text(encoding="utf-8")
    block = re.search(r"```json\n(.*?)```", howto, re.S).group(1)
    path = tmp_path / "questions.json"
    path.write_text(block, encoding="utf-8")

    questions = load_questions(path)

    assert [q.correct_page for q in questions] == [10, 4, 11]
    assert all(isinstance(q, BenchQuestion) for q in questions)
    assert json.loads(block)[2]["question_type"] == "text"
