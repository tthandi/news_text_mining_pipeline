"""Create a small markdown summary from the local MapReduce outputs."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import resolve_project_path


REDUCED_OUTPUT = Path("outputs/mapreduce_word_counts.txt")
MARKDOWN_OUTPUT = Path("outputs/mapreduce_examples.md")


def main() -> None:
    reduced_path = resolve_project_path(REDUCED_OUTPUT)
    lines = reduced_path.read_text(encoding="utf-8").splitlines()
    preview = "\n".join(lines[:20])

    markdown = "\n".join(
        [
            "# MapReduce Word Count Examples",
            "",
            "This file shows the first 20 lines of the local reduced postings output.",
            "",
            "```text",
            preview,
            "```",
            "",
        ]
    )
    resolve_project_path(MARKDOWN_OUTPUT).write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
