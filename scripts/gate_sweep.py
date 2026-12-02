"""Sweep the shipped evidence-gate threshold on saved evaluation scores.

Reads the top hybrid-reranker score already stored for each test question.
Does not refit the threshold and does not write `results/thresholds.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHOD = "hybrid_rerank"
FIELDS = (
    "threshold",
    "false_refusals",
    "n_answerable",
    "unanswerable_answered",
    "n_unanswerable",
    "false_refusal_rate",
    "unanswerable_answer_rate",
    "accuracy",
    "shipped",
)


def load_scores(predictions_path: Path, method: str = METHOD) -> list[tuple[float, bool]]:
    """Return (top score, answerable) pairs for one retrieval method."""
    pairs: list[tuple[float, bool]] = []
    with predictions_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("method") != method:
                continue
            retrieved = (row.get("prediction") or {}).get("retrieved") or []
            score = float(retrieved[0]["score"]) if retrieved else float("-inf")
            pairs.append((score, bool(row["answerable"])))
    if not pairs:
        raise ValueError(f"No {method} scores in {predictions_path}")
    return pairs


def load_shipped_threshold(thresholds_path: Path, method: str = METHOD) -> float:
    """Read the threshold that evaluation already shipped. Do not recompute it."""
    payload = json.loads(thresholds_path.read_text(encoding="utf-8"))
    info = payload[method]
    if not info.get("enabled") or info.get("threshold") is None:
        raise ValueError(f"{method} gate is not enabled in {thresholds_path}")
    return float(info["threshold"])


def auroc(pairs: list[tuple[float, bool]]) -> float:
    """Mann-Whitney AUROC. A higher score is treated as more answerable."""
    positive = [score for score, label in pairs if label]
    negative = [score for score, label in pairs if not label]
    if not positive or not negative:
        raise ValueError("AUROC needs both answerable and unanswerable scores")
    wins = 0.0
    for pos in positive:
        for neg in negative:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positive) * len(negative))


def counts_at(pairs: list[tuple[float, bool]], threshold: float) -> dict:
    """Apply the shipped comparison: refuse when the top score is below the threshold."""
    answerable = [score for score, label in pairs if label]
    unanswerable = [score for score, label in pairs if not label]
    false_refusals = sum(score < threshold for score in answerable)
    unanswerable_answered = sum(score >= threshold for score in unanswerable)
    n_answerable = len(answerable)
    n_unanswerable = len(unanswerable)
    n = len(pairs)
    correct = (n_answerable - false_refusals) + (n_unanswerable - unanswerable_answered)
    return {
        "threshold": threshold,
        "false_refusals": false_refusals,
        "n_answerable": n_answerable,
        "unanswerable_answered": unanswerable_answered,
        "n_unanswerable": n_unanswerable,
        "false_refusal_rate": false_refusals / n_answerable if n_answerable else None,
        "unanswerable_answer_rate": unanswerable_answered / n_unanswerable if n_unanswerable else None,
        "accuracy": correct / n if n else None,
    }


def sweep_rows(pairs: list[tuple[float, bool]], shipped: float) -> list[dict]:
    thresholds = {score for score, _label in pairs}
    thresholds.add(shipped)
    rows = []
    for threshold in sorted(thresholds):
        row = counts_at(pairs, threshold)
        row["shipped"] = int(threshold == shipped)
        rows.append(row)
    return rows


def roc_points(pairs: list[tuple[float, bool]]) -> list[tuple[float, float]]:
    positive = sum(label for _score, label in pairs)
    negative = len(pairs) - positive
    grouped: dict[float, list[int]] = {}
    for score, label in pairs:
        bucket = grouped.setdefault(score, [0, 0])
        bucket[1 if label else 0] += 1
    tps = 0
    fps = 0
    points = [(0.0, 0.0)]
    for score in sorted(grouped, reverse=True):
        fps += grouped[score][0]
        tps += grouped[score][1]
        points.append((fps / negative, tps / positive))
    return points


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in FIELDS})


def write_figure(path: Path, pairs: list[tuple[float, bool]], rows: list[dict], shipped: float, auc: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    shipped_row = next(row for row in rows if row["shipped"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))

    ax = axes[0]
    ax.step(
        [row["threshold"] for row in rows],
        [row["false_refusal_rate"] for row in rows],
        where="post",
        color="#1F4E79",
        label="false refusals / answerable",
    )
    ax.step(
        [row["threshold"] for row in rows],
        [row["unanswerable_answer_rate"] for row in rows],
        where="post",
        color="#C47B4A",
        label="unanswerable answered",
    )
    ax.axvline(shipped, color="#2F6F4E", linestyle="--", linewidth=1, label="shipped -3.24")
    ax.scatter([shipped], [shipped_row["false_refusal_rate"]], color="#1F4E79", zorder=3, s=18)
    ax.scatter([shipped], [shipped_row["unanswerable_answer_rate"]], color="#C47B4A", zorder=3, s=18)
    ax.annotate(
        f"{shipped_row['false_refusals']}/{shipped_row['n_answerable']} false refusals\n"
        f"{shipped_row['unanswerable_answered']}/{shipped_row['n_unanswerable']} answered",
        xy=(shipped, shipped_row["false_refusal_rate"]),
        xytext=(shipped + 1.2, 0.42),
        fontsize=8,
        color="#1F4E79",
        arrowprops={"arrowstyle": "-", "color": "#1F4E79", "lw": 0.8},
    )
    ax.set_xlabel("reranker score threshold")
    ax.set_ylabel("rate")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Gate threshold sweep")
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    points = roc_points(pairs)
    ax.plot([x for x, _y in points], [y for _x, y in points], color="#1F4E79", label=f"AUROC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#B0B0B0", linewidth=1)
    op_fpr = shipped_row["unanswerable_answer_rate"]
    op_tpr = 1.0 - shipped_row["false_refusal_rate"]
    ax.scatter([op_fpr], [op_tpr], color="#C47B4A", zorder=3, s=28, label="shipped -3.24")
    ax.set_xlabel("unanswerable answered")
    ax.set_ylabel("answerable answered")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Answerability ROC")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(
    predictions: Path,
    thresholds: Path,
    csv_path: Path,
    figure_path: Path,
    method: str = METHOD,
) -> dict:
    pairs = load_scores(predictions, method)
    shipped = load_shipped_threshold(thresholds, method)
    rows = sweep_rows(pairs, shipped)
    auc = auroc(pairs)
    write_csv(csv_path, rows)
    write_figure(figure_path, pairs, rows, shipped, auc)
    shipped_row = next(row for row in rows if row["shipped"])
    return {"auroc": auc, "shipped_threshold": shipped, "shipped": shipped_row, "n": len(pairs)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep the shipped evidence-gate threshold on saved scores.")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results" / "predictions.jsonl")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "results" / "thresholds.json")
    parser.add_argument("--method", default=METHOD)
    parser.add_argument("--csv", type=Path, default=ROOT / "results" / "gate_sweep.csv")
    parser.add_argument("--figure", type=Path, default=ROOT / "results" / "figures" / "gate_sweep.png")
    args = parser.parse_args()
    summary = run(args.predictions, args.thresholds, args.csv, args.figure, args.method)
    point = summary["shipped"]
    print(
        f"AUROC {summary['auroc']:.3f}; shipped threshold {summary['shipped_threshold']:.2f}; "
        f"false refusals {point['false_refusals']}/{point['n_answerable']}; "
        f"unanswerable answered {point['unanswerable_answered']}/{point['n_unanswerable']}"
    )
    print(args.csv)
    print(args.figure)


if __name__ == "__main__":
    main()
