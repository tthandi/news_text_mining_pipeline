"""Run the rebuilt embedding and sequence-modeling experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import resolve_project_path
from src.sequence_modeling import (
    best_sequence_result,
    format_sequence_results,
    run_all_sequence_experiments,
    sequence_results_to_json,
)


TEXT_OUTPUT = Path("outputs/sequence_results.txt")
MARKDOWN_OUTPUT = Path("outputs/sequence_examples.md")
JSON_OUTPUT = Path("outputs/sequence_results.json")


def main() -> None:
    results = run_all_sequence_experiments()
    best_result = best_sequence_result(results)

    text_output = format_sequence_results(results)
    resolve_project_path(TEXT_OUTPUT).write_text(text_output + "\n", encoding="utf-8")
    resolve_project_path(JSON_OUTPUT).write_text(sequence_results_to_json(results) + "\n", encoding="utf-8")

    markdown = "\n".join(
        [
            "# Sequence Modeling Examples",
            "",
            "This experiment compares two activation functions and two preprocessing",
            "conditions using a lightweight NumPy classifier over Word2Vec context",
            "embeddings.",
            "",
            (
                f"Best configuration: `include_stopwords={best_result.include_stopwords}`, "
                f"`activation={best_result.activation}`"
            ),
            "",
            "```text",
            text_output,
            "```",
            "",
        ]
    )
    resolve_project_path(MARKDOWN_OUTPUT).write_text(markdown, encoding="utf-8")

    summary = {
        "experiments": len(results),
        "best_activation": best_result.activation,
        "best_include_stopwords": best_result.include_stopwords,
        "best_top1_accuracy": round(best_result.top1_accuracy, 4),
        "best_top5_accuracy": round(best_result.top5_accuracy, 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
