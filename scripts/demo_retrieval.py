"""Run cleaned retrieval demos over the shared corpus loader."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import DEFAULT_TEST_PATH, load_corpus
from src.retrieval.binary_baseline import build_default_binary_retriever
from src.retrieval.bm25_like import build_default_bm25_retriever
from src.retrieval.common import format_hits


QUERIES = [
    "olympic gold athens",
    "reuters stocks friday",
    "investment market prices",
]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "retrieval_examples.md"


def build_markdown_section(query: str, binary_output: str, bm25_output: str) -> str:
    """Format one query block for the checked-in retrieval example file."""

    return "\n".join(
        [
            f"## Query: `{query}`",
            "",
            "### Binary overlap",
            "",
            "```text",
            binary_output,
            "```",
            "",
            "### BM25-like",
            "",
            "```text",
            bm25_output,
            "```",
            "",
        ]
    )


def main() -> None:
    records = load_corpus(DEFAULT_TEST_PATH)
    binary_retriever = build_default_binary_retriever(records)
    bm25_retriever = build_default_bm25_retriever(records)
    markdown_sections = ["# Retrieval Examples", ""]

    for query in QUERIES:
        binary_output = format_hits(binary_retriever.search(query, top_k=5))
        bm25_output = format_hits(bm25_retriever.search(query, top_k=5))

        print(f"Query: {query}")
        print("Binary overlap:")
        print(binary_output)
        print("BM25-like:")
        print(bm25_output)
        print()
        markdown_sections.append(build_markdown_section(query, binary_output, bm25_output))

    OUTPUT_PATH.write_text("\n".join(markdown_sections), encoding="utf-8")


if __name__ == "__main__":
    main()
