"""Re-score the committed predictions without a GPU.

Reads `pred_raw` from `<results-dir>/predictions/*.jsonl`, cleans and scores it
with the current `sql_ft.eval_sql`, and rewrites `pred`, `eval.json` and
`eval.md`. Latency, stop rate and token counts are kept from the original run.

Usage:
    python scripts/rescore.py --results-dir evals/results
    python scripts/rescore.py --results-dir evals/results-qlora
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import _render_markdown

from sql_ft.data import read_jsonl, write_jsonl
from sql_ft.eval_sql import aggregate, clean_sql_output


def rescore(results_dir: Path, rows: list[dict[str, str]]) -> dict:
    """Update every run in `results_dir` and return the new report."""
    report = json.loads((results_dir / "eval.json").read_text(encoding="utf-8"))
    golds = [r["answer"] for r in rows]
    for run in report["runs"]:
        path = results_dir / "predictions" / f"{run['spec']['name']}.jsonl"
        preds = read_jsonl(path)
        if [p["gold"] for p in preds] != golds:
            raise ValueError(f"{path} was not generated from this eval file")
        for p in preds:
            p["pred"] = clean_sql_output(p["pred_raw"])
        run["metrics"] = aggregate([r["schema"] for r in rows], golds, [p["pred"] for p in preds])
        write_jsonl(path, preds)
    (results_dir / "eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (results_dir / "eval.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", type=Path, default=Path("evals/results"))
    p.add_argument("--eval-file", type=Path, default=Path("data/processed/eval.jsonl"))
    args = p.parse_args()
    report = rescore(args.results_dir, read_jsonl(args.eval_file))
    for run in report["runs"]:
        print(run["spec"]["name"], run["metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
