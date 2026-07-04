"""Local driver for the MapReduce-style aggregation pipeline."""

from __future__ import annotations

from pathlib import Path

from src.mapreduce.mapper import format_mapped_rows, map_corpus
from src.mapreduce.reducer import format_reduced_rows, reduce_term_counts
from src.preprocess import DEFAULT_TRAIN_PATH, load_corpus, resolve_project_path


DEFAULT_MAPPED_OUTPUT = Path("outputs/mapreduce_mapped.tsv")
DEFAULT_REDUCED_OUTPUT = Path("outputs/mapreduce_word_counts.txt")


def run_local_mapreduce(
    *,
    corpus_path: str | Path = DEFAULT_TRAIN_PATH,
    mapped_output_path: str | Path = DEFAULT_MAPPED_OUTPUT,
    reduced_output_path: str | Path = DEFAULT_REDUCED_OUTPUT,
) -> dict[str, int]:
    """Run the local aggregation pipeline and write both intermediate artifacts."""

    records = load_corpus(corpus_path)
    mapped_rows = map_corpus(records)
    reduced_rows = reduce_term_counts(mapped_rows)

    mapped_output = resolve_project_path(mapped_output_path)
    reduced_output = resolve_project_path(reduced_output_path)
    mapped_output.write_text(format_mapped_rows(mapped_rows), encoding="utf-8")
    reduced_output.write_text(format_reduced_rows(reduced_rows), encoding="utf-8")

    return {
        "documents": len(records),
        "mapped_rows": len(mapped_rows),
        "unique_terms": len(reduced_rows),
    }
