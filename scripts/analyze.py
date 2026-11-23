"""Aggregate scored results into tables and figures (results/tables, results/figures).

    python scripts/analyze.py --experiment main

Planned outputs (M1 §5):
- the accuracy and usable-answer table with Wilson CIs
- McNemar + Holm pairwise tests
- TOST for H2
- mixed-effects logit per task
- the error-analysis sample (~150 stratified failures) for hand coding
"""

from __future__ import annotations

import argparse

from brace.config import RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="main")
    args = parser.parse_args()

    scored_dir = RESULTS_DIR / "scored" / args.experiment
    raise NotImplementedError(f"TODO(analysis): load {scored_dir}, write tables + figures")


if __name__ == "__main__":
    main()
