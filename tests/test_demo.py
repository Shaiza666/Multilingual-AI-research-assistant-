"""Offline demo. No model download."""

import json
from pathlib import Path

from mira.config import load_config
from mira.demo import format_demo, preview_answer, run_demo
from mira.evaluate import tune_threshold
from mira.indexing import build_index
from mira.ingest import ingest_text_dump


def test_text_dump_drops_nulls_and_keeps_page_numbers(tmp_path: Path):
    dump = tmp_path / "note.txt"
    dump.write_text(
        "Title: Note\n\n===== PAGE 1 =====\nAlpha beta gamma delta epsilon zeta.\x00\n\n===== PAGE 2 =====\n",
        encoding="utf-8",
    )
    chunks = ingest_text_dump(dump, chunk_words=20, overlap_words=0, min_words=3)
    assert len(chunks) == 1
    assert chunks[0].page == 1
    assert "\x00" not in chunks[0].text
    assert chunks[0].chunk_id == "note::p1::c0"


def test_sample_and_corpus_previews_cite_the_source_page(tmp_path: Path):
    rows = run_demo(
        tmp_path,
        load_config("configs/default.yaml"),
        sample_pdf=Path("data/samples/sample-note.pdf"),
        text_dir=Path("data/papers/text"),
    )
    by_question = {row["question"]: row for row in rows}
    indus = by_question["How long is the Indus in the sample note?"]
    assert indus["abstained"] is False
    assert "3180" in indus["answer"]
    assert indus["citation_ids"]
    mish = by_question["What does MISH stand for?"]
    assert mish["doc_id"] == "2103.14460"
    assert "Multi-Index Semantic Hashing" in mish["answer"]
    assert mish["citation_ids"][0].startswith("2103.14460::")
    bert = by_question["What does BERT stand for?"]
    assert bert["doc_id"] == "N19-1423"
    assert "Bidirectional Encoder Representations" in bert["answer"]
    text = format_demo(rows)
    assert "3180" in text
    assert "generator is not loaded" in text


def test_custom_question_uses_the_corpus_index(tmp_path: Path):
    rows = run_demo(
        tmp_path,
        load_config("configs/default.yaml"),
        sample_pdf=None,
        text_dir=Path("data/papers/text"),
        question="What does BERT stand for?",
        corpus_only=True,
    )
    assert len(rows) == 1
    assert rows[0]["source"] == "corpus"
    assert rows[0]["doc_id"] == "N19-1423"


def test_preview_abstains_when_nothing_overlaps(tmp_path: Path):
    dump = tmp_path / "solo.txt"
    dump.write_text("Title: Solo\n\n===== PAGE 1 =====\nAlpha beta gamma delta epsilon zeta eta.\n", encoding="utf-8")
    chunks = ingest_text_dump(dump, min_words=3)
    index = build_index(chunks, tmp_path / "index", load_config("configs/default.yaml"), embed=False)
    row = preview_answer("photosynthesis cricket piano", index, load_config("configs/default.yaml"))
    assert row["abstained"] is True
    assert row["citation_ids"] == []


def test_shipped_reranker_pilot_still_selects_the_published_threshold():
    payload = json.loads(Path("results/thresholds.json").read_text(encoding="utf-8"))
    info = payload["hybrid_rerank"]
    pairs = [(row["score"], row["answerable"]) for row in info["pilot_scores"]]
    tuned = tune_threshold(pairs, min_coverage=1.0, min_accuracy=0.6)
    assert tuned["enabled"] is True
    assert tuned["rule"] == "gap_midpoint"
    assert tuned["threshold"] == info["threshold"]
    assert tuned["pilot_accuracy"] == 1.0
    strict = tune_threshold(pairs, min_coverage=1.0, min_accuracy=1.01)
    assert strict["enabled"] is False
    assert strict["rule"] == "disabled_below_baseline"
