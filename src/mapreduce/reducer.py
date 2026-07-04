"""Reduce stage for local word-frequency aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def reduce_term_counts(
    mapped_rows: Iterable[tuple[str, str, int]],
) -> dict[str, list[tuple[str, int]]]:
    """Group mapped rows into postings lists keyed by term."""

    postings: defaultdict[str, list[tuple[str, int]]] = defaultdict(list)
    for term, doc_id, count in mapped_rows:
        postings[term].append((doc_id, count))

    return {
        term: sorted(doc_counts, key=lambda item: int(item[0]))
        for term, doc_counts in sorted(postings.items())
    }


def format_reduced_rows(reduced_rows: dict[str, list[tuple[str, int]]]) -> str:
    """Serialize reduced rows using the legacy-friendly postings-list shape."""

    lines: list[str] = []
    for term, postings in reduced_rows.items():
        lines.append(f"{term}\t{postings}")
    return "\n".join(lines)
