"""Run topic exploration on the shared corpus and write repo artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import DEFAULT_TRAIN_PATH, load_corpus, resolve_project_path
from src.topic_modeling import build_topics, format_topics


TEXT_OUTPUT = Path("outputs/topics.txt")
MARKDOWN_OUTPUT = Path("outputs/topic_examples.md")


def main() -> None:
    records = load_corpus(DEFAULT_TRAIN_PATH)
    result = build_topics(records, num_topics=8, top_terms_per_topic=8, preferred_backend="auto")
    topics = result.topics

    text_output = format_topics(topics)
    resolve_project_path(TEXT_OUTPUT).write_text(text_output + "\n", encoding="utf-8")

    description_lines = (
        ["These topics come from a real gensim LDA model trained on the shared preprocessed corpus."]
        if result.backend == "gensim_lda"
        else [
            "This environment does not currently include `gensim`, so these topics",
            "come from a dependency-free co-occurrence summarizer built on the",
            "shared preprocessed corpus.",
        ]
    )

    markdown = "\n".join(
        [
            "# Topic Examples",
            "",
            f"Backend: `{result.backend}`",
            "",
            *description_lines,
            "",
            "```text",
            text_output,
            "```",
            "",
        ]
    )
    resolve_project_path(MARKDOWN_OUTPUT).write_text(markdown, encoding="utf-8")

    summary = {
        "documents": len(records),
        "topics": len(topics),
        "backend": result.backend,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
