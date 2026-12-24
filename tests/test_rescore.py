"""Tests for scripts/rescore.py — re-scoring saved generations on CPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rescore import rescore

from sql_ft.data import read_jsonl, write_jsonl

ROWS = [{"schema": "CREATE TABLE t (a INT)", "question": "q", "answer": "SELECT a FROM t"}]


def _results(tmp_path: Path, gold: str) -> Path:
    raw = "SELECT a FROM t\n</think>\n\nSELECT a FROM t"
    write_jsonl(
        tmp_path / "predictions" / "base.jsonl",
        [{"id": 0, "gold": gold, "pred_raw": raw, "pred": "stale"}],
    )
    run = {"spec": {"name": "base"}, "metrics": {}, "latency_ms_mean": 5.0, "stop_rate": 100.0}
    report = {"eval_file": "e", "n_examples": 1, "max_new_tokens": 8, "runs": [run]}
    (tmp_path / "eval.json").write_text(json.dumps(report), encoding="utf-8")
    return tmp_path


def test_rescore_recleans_and_keeps_the_timings(tmp_path):
    out = _results(tmp_path, ROWS[0]["answer"])
    run = rescore(out, ROWS)["runs"][0]
    assert run["metrics"]["exec_acc_seeded"] == 100.0
    assert run["latency_ms_mean"] == 5.0
    assert read_jsonl(out / "predictions" / "base.jsonl")[0]["pred"] == "SELECT a FROM t"


def test_rescore_rejects_another_eval_split(tmp_path):
    with pytest.raises(ValueError):
        rescore(_results(tmp_path, "SELECT 1"), ROWS)
