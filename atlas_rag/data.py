"""Bundled demonstration corpus and evaluation questions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    source: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    query: str
    gold: tuple[str, ...]
    answer_terms: tuple[str, ...]


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_corpus(path: Path | None = None) -> list[Document]:
    rows = _read_jsonl(path or DATA_DIR / "corpus.jsonl")
    return [
        Document(
            id=str(row["id"]),
            title=str(row["title"]),
            source=str(row["source"]),
            text=str(row["text"]),
        )
        for row in rows
    ]


def load_questions(path: Path | None = None) -> list[Question]:
    rows = _read_jsonl(path or DATA_DIR / "questions.jsonl")
    return [
        Question(
            id=str(row["id"]),
            query=str(row["query"]),
            gold=tuple(str(item) for item in row["gold"]),
            answer_terms=tuple(str(item) for item in row["answer_terms"]),
        )
        for row in rows
    ]
