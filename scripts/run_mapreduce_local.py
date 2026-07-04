"""Run the local MapReduce pipeline and print a short summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mapreduce.run_local import run_local_mapreduce


def main() -> None:
    summary = run_local_mapreduce()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
