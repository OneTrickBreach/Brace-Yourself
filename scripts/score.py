"""Score raw generations into per-item records (fields: results/README.md).

    python scripts/score.py --experiment pilot
"""

from __future__ import annotations

import argparse

from brace.config import RESULTS_DIR
from brace.scoring.metrics import score_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="pilot")
    args = parser.parse_args()

    score_experiment(
        generations_dir=RESULTS_DIR / "generations" / args.experiment,
        out_dir=RESULTS_DIR / "scored" / args.experiment,
    )


if __name__ == "__main__":
    main()
