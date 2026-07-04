"""Small smoke test for the shared preprocessing pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import DEFAULT_TRAIN_PATH, build_vocabulary, corpus_summary, load_corpus


def main() -> None:
    records = load_corpus(DEFAULT_TRAIN_PATH)
    summary = corpus_summary(records)
    top_terms = build_vocabulary(records, limit=10)

    payload = {
        "summary": summary,
        "sample_document": {
            "doc_id": records[0].doc_id,
            "label": records[0].label,
            "title": records[0].title,
            "tokens_preview": list(records[0].tokens[:12]),
        },
        "top_terms": top_terms,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
