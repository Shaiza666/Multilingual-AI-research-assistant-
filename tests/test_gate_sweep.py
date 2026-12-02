"""Offline checks for the evidence-gate sweep. No model download."""

import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "gate_sweep.py"
    spec = importlib.util.spec_from_file_location("gate_sweep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_auroc_on_a_toy_split():
    sweep = _load()
    assert sweep.auroc([(0.2, False), (0.9, True)]) == 1.0
    assert sweep.auroc([(1.0, True), (1.0, False)]) == 0.5
    point = sweep.counts_at([(0.2, False), (0.9, True), (0.1, True)], 0.5)
    assert point["false_refusals"] == 1
    assert point["n_answerable"] == 2
    assert point["unanswerable_answered"] == 0
    assert point["n_unanswerable"] == 1


def test_saved_scores_match_the_shipped_gate():
    sweep = _load()
    pairs = sweep.load_scores(ROOT / "results" / "predictions.jsonl")
    shipped = sweep.load_shipped_threshold(ROOT / "results" / "thresholds.json")
    assert shipped == pytest.approx(-3.2408910393714905)
    assert round(sweep.auroc(pairs), 3) == 0.980
    point = sweep.counts_at(pairs, shipped)
    assert (point["false_refusals"], point["n_answerable"]) == (5, 88)
    assert (point["unanswerable_answered"], point["n_unanswerable"]) == (1, 16)
    rounded = sweep.counts_at(pairs, -3.24)
    assert rounded["false_refusals"] == 5
    assert rounded["unanswerable_answered"] == 1


def test_sweep_writes_csv_and_figure_without_changing_the_threshold(tmp_path: Path):
    sweep = _load()
    thresholds = ROOT / "results" / "thresholds.json"
    before = thresholds.read_text(encoding="utf-8")
    csv_path = tmp_path / "gate_sweep.csv"
    figure = tmp_path / "gate_sweep.png"
    summary = sweep.run(ROOT / "results" / "predictions.jsonl", thresholds, csv_path, figure)
    assert thresholds.read_text(encoding="utf-8") == before
    assert summary["shipped_threshold"] == pytest.approx(-3.2408910393714905)
    assert round(summary["auroc"], 3) == 0.980
    assert summary["shipped"]["false_refusals"] == 5
    assert summary["shipped"]["unanswerable_answered"] == 1
    assert figure.read_bytes().startswith(b"\x89PNG")
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    shipped_rows = [row for row in rows if row["shipped"] == "1"]
    assert len(shipped_rows) == 1
    assert shipped_rows[0]["false_refusals"] == "5"
    assert shipped_rows[0]["n_answerable"] == "88"
    assert shipped_rows[0]["unanswerable_answered"] == "1"
    assert shipped_rows[0]["n_unanswerable"] == "16"
