"""Offline BM25 preview. No embedding model and no generator are loaded.

Each answer is a sentence from the top retrieved chunk, chosen because it
shares content words with the question, plus that chunk's citation id.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mira.config import Config, load_config
from mira.grounding import split_sentences
from mira.indexing import IndexStore, build_index
from mira.ingest import ingest_pdf, ingest_text_dump
from mira.pipeline import ABSTAIN_MESSAGE, Runtime, ask
from mira.textnorm import content_tokens, detect_language

SAMPLE_QUESTION = "How long is the Indus in the sample note?"
CORPUS_QUESTIONS = (
    "What does MISH stand for?",
    "What does BERT stand for?",
)


def index_pdf(path: Path, directory: Path, cfg: Config) -> IndexStore:
    """Build a BM25-only index for one PDF."""
    chunks = ingest_pdf(path, cfg.chunk.chunk_words, cfg.chunk.overlap_words, cfg.chunk.min_words)
    return build_index(chunks, directory, cfg, embed=False)


def index_text_dir(text_dir: Path, directory: Path, cfg: Config) -> IndexStore:
    """Build a BM25-only index from page-marked ``.txt`` extracts."""
    files = sorted(path for path in text_dir.glob("*.txt") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No text extracts in {text_dir}")
    chunks = []
    for path in files:
        chunks.extend(
            ingest_text_dump(path, cfg.chunk.chunk_words, cfg.chunk.overlap_words, cfg.chunk.min_words)
        )
    return build_index(chunks, directory, cfg, embed=False)


def _token_matches(query_token: str, sentence_tokens: set[str]) -> bool:
    if query_token in sentence_tokens:
        return True
    if len(query_token) < 4:
        return False
    return any(tok.startswith(query_token) or query_token.startswith(tok) for tok in sentence_tokens if len(tok) >= 4)


def _sentence_score(
    question_tokens: list[str],
    sentence: str,
    sentence_tokens: list[str],
    document_frequency: dict[str, int],
    rank: int,
) -> float:
    """Prefer a retrieved sentence that states the question's rare terms."""
    token_set = set(sentence_tokens)
    overlap = [tok for tok in question_tokens if _token_matches(tok, token_set)]
    if not overlap or len(sentence_tokens) < 4:
        return 0.0
    weight = sum(1.0 / document_frequency.get(tok, 1) for tok in overlap)
    digits = sum(1 for tok in sentence_tokens if any(ch.isdigit() for ch in tok))
    novel = sum(1 for tok in sentence_tokens if tok not in question_tokens)
    lowered = sentence.lower()
    parenthesis = 0.0
    for tok in overlap:
        if f"({tok})" in lowered:
            parenthesis = 1.5
            break
    defines = 0.75 if any(tok.startswith("stand") for tok in token_set) else 0.0
    return weight + parenthesis + defines + min(novel, 12) / 40.0 + 0.35 / (1 + rank) - digits / len(sentence_tokens)


def _focus_sentence(sentence: str, question_tokens: list[str], limit: int = 32) -> str:
    """Keep a long extracted line, starting just before the term the question asks about."""
    words = sentence.split()
    if len(words) <= limit:
        return sentence.strip()
    raw = [word.lower() for word in words]
    center = next((index for index, word in enumerate(raw) if word.startswith("stand")), None)
    if center is None:
        folded = [word.strip("()[]{},.;:").lower() for word in words]
        for tok in sorted(question_tokens, key=len, reverse=True):
            found = next((index for index, word in enumerate(folded) if tok in word), None)
            if found is not None:
                center = found
                break
    if center is None:
        center = 0
    start = max(0, center - 8)
    end = min(len(words), start + limit)
    snippet = " ".join(words[start:end]).strip(" ,;:")
    if start > 0 and snippet:
        snippet = snippet[0].upper() + snippet[1:]
    return snippet


def preview_answer(question: str, index: IndexStore, cfg: Config, top_k: int = 15) -> dict:
    """Quote a retrieved sentence that overlaps the question, and cite its chunk."""
    language = detect_language(question)
    if language == "unknown":
        language = "en"
    result = ask(
        question,
        index,
        cfg,
        method="bm25",
        top_k=top_k,
        generate_answer=False,
        runtime=Runtime(),
        language=language,
    )
    question_tokens = content_tokens(question)
    candidates: list[tuple[int, dict, str, list[str]]] = []
    for rank, hit in enumerate(result.retrieved):
        for sentence in split_sentences(hit["text"]):
            tokens = content_tokens(sentence)
            if len(tokens) < 4:
                continue
            candidates.append((rank, hit, sentence, tokens))
    frequency: dict[str, int] = {}
    for _rank, _hit, _sentence, tokens in candidates:
        token_set = set(tokens)
        for tok in question_tokens:
            if _token_matches(tok, token_set):
                frequency[tok] = frequency.get(tok, 0) + 1
    best_score = 0.0
    chosen_sentence = ""
    chosen_id = ""
    chosen_doc = ""
    chosen_page: int | None = None
    for rank, hit, sentence, tokens in candidates:
        score = _sentence_score(question_tokens, sentence, tokens, frequency, rank)
        if score > best_score:
            best_score = score
            chosen_sentence = _focus_sentence(sentence, question_tokens)
            chosen_id = hit["chunk_id"]
            chosen_doc = hit["doc_id"]
            chosen_page = int(hit["page"])
    if not chosen_sentence:
        answer = ABSTAIN_MESSAGE.get(language, ABSTAIN_MESSAGE["en"])
        citation_ids: list[str] = []
        abstained = True
    else:
        answer = f"{chosen_sentence} [{chosen_id}]"
        citation_ids = [chosen_id]
        abstained = False
    return {
        "question": question,
        "language": language,
        "source": "",
        "answer": answer,
        "abstained": abstained,
        "citation_ids": citation_ids,
        "doc_id": chosen_doc,
        "page": chosen_page,
        "retrieved": len(result.retrieved),
    }


def format_demo(rows: list[dict]) -> str:
    """Plain-text rendering of a demo run."""
    lines = [
        "Offline BM25 preview. The generator is not loaded; each answer quotes a retrieved sentence.",
        "",
    ]
    for row in rows:
        lines.append(row["question"])
        lines.append(row["answer"])
        if row["citation_ids"]:
            lines.append("citations: " + ", ".join(row["citation_ids"]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_demo(
    index_dir: Path,
    cfg: Config | None = None,
    sample_pdf: Path | None = None,
    text_dir: Path | None = None,
    question: str | None = None,
    sample_only: bool = False,
    corpus_only: bool = False,
) -> list[dict]:
    """Index the requested sources and answer the built-in or custom questions."""
    cfg = cfg or load_config(Path("configs/default.yaml"))
    index_dir = Path(index_dir)
    sample_index: IndexStore | None = None
    corpus_index: IndexStore | None = None
    if sample_pdf is not None and not corpus_only:
        sample_index = index_pdf(sample_pdf, index_dir / "sample", cfg)
    if text_dir is not None and not sample_only:
        corpus_index = index_text_dir(text_dir, index_dir / "corpus", cfg)

    if question:
        source = "sample" if sample_only or corpus_index is None else "corpus"
        turns = [(question, source)]
    else:
        turns = []
        if sample_index is not None and not corpus_only:
            turns.append((SAMPLE_QUESTION, "sample"))
        if corpus_index is not None and not sample_only:
            turns.extend((item, "corpus") for item in CORPUS_QUESTIONS)

    rows = []
    for text, source in turns:
        index = sample_index if source == "sample" else corpus_index
        if index is None:
            raise FileNotFoundError(f"No {source} index was built")
        row = preview_answer(text, index, cfg)
        row["source"] = source
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    """CLI entry for ``python -m mira.cli demo`` and ``python app/demo.py``."""
    parser = argparse.ArgumentParser(description="Offline BM25 preview over the committed sample and extracts")
    parser.add_argument("--index", default="data/indexes/demo-bm25")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sample", default="data/samples/sample-note.pdf")
    parser.add_argument("--text-dir", default="data/papers/text")
    parser.add_argument("--question", default=None, help="Ask this instead of the built-in questions")
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--corpus-only", action="store_true")
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument("--no-corpus", action="store_true")
    args = parser.parse_args(argv)
    if args.sample_only and args.corpus_only:
        parser.error("Choose at most one of --sample-only and --corpus-only")
    sample_pdf = None if args.no_sample or args.corpus_only else Path(args.sample)
    text_dir = None if args.no_corpus or args.sample_only else Path(args.text_dir)
    rows = run_demo(
        Path(args.index),
        load_config(args.config),
        sample_pdf=sample_pdf,
        text_dir=text_dir,
        question=args.question,
        sample_only=args.sample_only,
        corpus_only=args.corpus_only,
    )
    print(format_demo(rows), end="")
    return 0
