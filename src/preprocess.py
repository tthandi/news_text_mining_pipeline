"""Shared corpus loading and preprocessing utilities."""

from __future__ import annotations

import csv
import html
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_TRAIN_PATH = Path("data/raw/train.csv")
DEFAULT_TEST_PATH = Path("data/raw/test.csv")
DEFAULT_STOPWORDS_PATH = Path("data/stopwords.txt")

TOKEN_PATTERN = re.compile(r"[a-z]+")
WHITESPACE_PATTERN = re.compile(r"\s+")
NOISE_TOKENS = {"amp", "apos", "gt", "lt", "quot"}


@dataclass(frozen=True)
class DocumentRecord:
    """Normalized document container shared across project stages."""

    doc_id: str
    label: str
    title: str
    text: str
    tokens: tuple[str, ...]


def project_root() -> Path:
    """Return the repository root for the rebuilt project."""

    return Path(__file__).resolve().parent.parent


def resolve_project_path(path: str | Path) -> Path:
    """Resolve relative paths against the project root."""

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return project_root() / candidate


def load_stopwords(path: str | Path = DEFAULT_STOPWORDS_PATH) -> set[str]:
    """Load newline-delimited stopwords from disk."""

    stopwords_path = resolve_project_path(path)
    with stopwords_path.open(encoding="utf-8") as handle:
        return {line.strip().lower() for line in handle if line.strip()}


def normalize_text(text: str) -> str:
    """Normalize escaped line breaks and excess whitespace."""

    cleaned = html.unescape(text)
    cleaned = cleaned.replace("&#39;", "'")
    cleaned = cleaned.replace("#39;", "'")
    cleaned = cleaned.replace("\\n", " ").replace("\\", " ")
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned)
    return cleaned.strip()


def tokenize(text: str) -> list[str]:
    """Lowercase and tokenize text using alphabetic tokens only."""

    return TOKEN_PATTERN.findall(text.lower())


def normalize_tokens(
    text: str,
    *,
    remove_stopwords: bool = True,
    stopwords: set[str] | None = None,
) -> list[str]:
    """Tokenize text with the same cleanup rules used for documents."""

    tokens = tokenize(text)
    tokens = [token for token in tokens if token not in NOISE_TOKENS]
    if remove_stopwords:
        active_stopwords = stopwords or set()
        tokens = [token for token in tokens if token not in active_stopwords]
    return tokens


def read_news_csv(
    path: str | Path,
    *,
    label_column: int = 0,
    title_column: int = 1,
    text_column: int = 2,
) -> list[dict[str, str]]:
    """Read the legacy homework CSV files into a common row structure."""

    csv_path = resolve_project_path(path)
    rows: list[dict[str, str]] = []

    with csv_path.open(newline="", encoding="utf-8", errors="ignore") as handle:
        reader = csv.reader(handle)
        for index, row in enumerate(reader):
            if not row:
                continue

            row_length = len(row)
            text_index = text_column if row_length > text_column else title_column
            title = row[title_column].strip() if row_length > title_column else ""
            text = row[text_index].strip() if row_length > text_index else title
            label = row[label_column].strip() if row_length > label_column else ""

            rows.append(
                {
                    "doc_id": str(index),
                    "label": label,
                    "title": normalize_text(title),
                    "text": normalize_text(text),
                }
            )

    return rows


def preprocess_rows(
    rows: Iterable[dict[str, str]],
    *,
    remove_stopwords: bool = True,
    stopwords: set[str] | None = None,
) -> list[DocumentRecord]:
    """Convert raw rows into normalized document records."""

    active_stopwords = stopwords or set()
    records: list[DocumentRecord] = []

    for row in rows:
        tokens = normalize_tokens(
            row["text"],
            remove_stopwords=remove_stopwords,
            stopwords=active_stopwords,
        )

        records.append(
            DocumentRecord(
                doc_id=row["doc_id"],
                label=row["label"],
                title=row["title"],
                text=row["text"],
                tokens=tuple(tokens),
            )
        )

    return records


def load_corpus(
    path: str | Path,
    *,
    remove_stopwords: bool = True,
    stopwords_path: str | Path = DEFAULT_STOPWORDS_PATH,
) -> list[DocumentRecord]:
    """Load and preprocess a legacy corpus file in one step."""

    stopwords = load_stopwords(stopwords_path) if remove_stopwords else set()
    rows = read_news_csv(path)
    return preprocess_rows(rows, remove_stopwords=remove_stopwords, stopwords=stopwords)


def build_vocabulary(
    records: Iterable[DocumentRecord],
    *,
    limit: int = 200,
) -> list[tuple[str, int]]:
    """Return the most common tokens across the corpus."""

    counts: Counter[str] = Counter()
    for record in records:
        counts.update(record.tokens)
    return counts.most_common(limit)


def corpus_summary(records: Iterable[DocumentRecord]) -> dict[str, int | float]:
    """Compute small summary statistics for smoke tests and demos."""

    record_list = list(records)
    doc_count = len(record_list)
    token_count = sum(len(record.tokens) for record in record_list)
    vocabulary_size = len({token for record in record_list for token in record.tokens})
    average_doc_length = (token_count / doc_count) if doc_count else 0.0

    return {
        "documents": doc_count,
        "tokens": token_count,
        "vocabulary_size": vocabulary_size,
        "average_doc_length": round(average_doc_length, 2),
    }
