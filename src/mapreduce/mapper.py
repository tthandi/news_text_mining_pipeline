"""Map stage for local word-frequency aggregation."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from src.preprocess import DocumentRecord


def map_document(record: DocumentRecord) -> list[tuple[str, str, int]]:
    """Emit one `(term, doc_id, count)` tuple per unique term in a document."""

    counts = Counter(record.tokens)
    return [(term, record.doc_id, count) for term, count in sorted(counts.items())]


def map_corpus(records: Iterable[DocumentRecord]) -> list[tuple[str, str, int]]:
    """Map a full corpus into per-document term counts."""

    mapped: list[tuple[str, str, int]] = []
    for record in records:
        mapped.extend(map_document(record))
    return mapped


def format_mapped_rows(rows: Iterable[tuple[str, str, int]]) -> str:
    """Serialize mapped rows in a stable tab-delimited format."""

    return "\n".join(f"{term}\t{doc_id}\t{count}" for term, doc_id, count in rows)
