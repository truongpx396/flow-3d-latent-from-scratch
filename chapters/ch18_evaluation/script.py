"""GENERATED from chapters/ch18_evaluation/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.pipeline import open_run
from flow3d.core.stages import build
from flow3d.eval.compare import as_table, compare_scores
from flow3d.eval.full import measure


def main(argv: list[str] | None = None) -> dict | list[dict]:
    """Write the report of one run, or compare it with another run."""
    parser = argparse.ArgumentParser(description="Score a finished model")
    parser.add_argument("--run", type=Path, required=True, help="a finished run folder")
    parser.add_argument("--compare", type=Path, help="another run, to compare with")
    parser.add_argument("--count", type=int, default=32, help="shapes for the comparison")
    args = parser.parse_args(argv)
    run = open_run(args.run)
    if args.compare is None:
        report = build("reporter", "full", run.settings).report(run)
        print(f"written: {args.run / 'report.json'} and {args.run / 'images/report.png'}")
        return report
    old, new = (measure(r, args.count, seeds=3) for r in (open_run(args.compare), run))
    rows = compare_scores(old.values, new.values)
    print(as_table(rows))
    return rows


if __name__ == "__main__":
    main()
