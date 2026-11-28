"""Byte-pair encoding implemented from scratch with the standard library."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

WORD_RE = re.compile(r"[a-z0-9]+|[^a-z0-9\s]", re.IGNORECASE)
END_OF_WORD = "</w>"

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how in into is it its of on "
    "or that the their this to was what when where which who why with you your".split()
)


def content_words(text: str) -> list[str]:
    """Word tokens with common function words removed."""
    return [
        word
        for word in pre_tokenize(text)
        if word not in STOPWORDS and word.isalnum()
    ]


def pre_tokenize(text: str) -> list[str]:
    """Split text into lowercase words and single punctuation symbols."""
    return [match.lower() for match in WORD_RE.findall(text)]


def _symbols(word: str) -> tuple[str, ...]:
    return tuple(list(word) + [END_OF_WORD])


@dataclass(frozen=True)
class BPETokenizer:
    """A BPE tokenizer with a learned merge list."""

    vocab: frozenset[str]
    merges: tuple[tuple[str, str], ...]

    def encode(self, text: str) -> list[str]:
        ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        tokens: list[str] = []
        for word in pre_tokenize(text):
            pieces = list(_symbols(word))
            while len(pieces) > 1:
                pairs = [(pieces[i], pieces[i + 1]) for i in range(len(pieces) - 1)]
                ranked = [
                    (ranks.get(pair, len(ranks) + 1), index, pair)
                    for index, pair in enumerate(pairs)
                ]
                rank, index, pair = min(ranked, key=lambda item: (item[0], item[1]))
                if rank > len(ranks):
                    break
                pieces[index : index + 2] = [pair[0] + pair[1]]
            tokens.extend(pieces)
        return tokens

    def decode(self, tokens: Iterable[str]) -> str:
        return "".join(tokens).replace(END_OF_WORD, " ").strip()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def to_dict(self) -> dict[str, object]:
        return {
            "vocab": sorted(self.vocab),
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "BPETokenizer":
        merges = tuple(
            (str(pair[0]), str(pair[1]))
            for pair in data["merges"]  # type: ignore[union-attr]
        )
        return cls(vocab=frozenset(data["vocab"]), merges=merges)  # type: ignore[arg-type]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def train_bpe(
    texts: Iterable[str],
    num_merges: int = 128,
    min_frequency: int = 2,
) -> BPETokenizer:
    """Learn ``num_merges`` BPE merge rules from a corpus.

    Ties are broken lexicographically so training is deterministic.
    """
    if num_merges < 0 or min_frequency < 1:
        raise ValueError("num_merges must be >= 0 and min_frequency >= 1")

    word_frequencies: Counter[tuple[str, ...]] = Counter()
    for text in texts:
        for word in pre_tokenize(text):
            word_frequencies[_symbols(word)] += 1

    vocab: set[str] = set()
    for symbols in word_frequencies:
        vocab.update(symbols)

    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for symbols, frequency in word_frequencies.items():
            for index in range(len(symbols) - 1):
                pair_counts[(symbols[index], symbols[index + 1])] += frequency
        if not pair_counts:
            break
        best_pair = min(
            pair_counts, key=lambda pair: (-pair_counts[pair], pair)
        )
        if pair_counts[best_pair] < min_frequency:
            break

        merges.append(best_pair)
        merged_frequencies: Counter[tuple[str, ...]] = Counter()
        for symbols, frequency in word_frequencies.items():
            result: list[str] = []
            index = 0
            while index < len(symbols):
                if (
                    index + 1 < len(symbols)
                    and (symbols[index], symbols[index + 1]) == best_pair
                ):
                    result.append(symbols[index] + symbols[index + 1])
                    index += 2
                else:
                    result.append(symbols[index])
                    index += 1
            merged_frequencies[tuple(result)] += frequency
        word_frequencies = merged_frequencies
        vocab.add(best_pair[0] + best_pair[1])

    return BPETokenizer(vocab=frozenset(vocab), merges=tuple(merges))
