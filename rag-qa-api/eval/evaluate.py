"""Measure retrieval quality.   python -m eval.evaluate [--dense]"""

import argparse
import json
from pathlib import Path

import numpy as np

from rag.chunking import load_folder
from rag.pipeline import DOCS
from rag.retrieval import BM25, CharTfidf, Dense, Hybrid

QUESTIONS = Path(__file__).with_name("questions.jsonl")


def evaluate(retriever, chunks, questions) -> dict:
    ranks = []
    for item in questions:
        order = np.argsort(-retriever.scores(item["question"]), kind="stable")
        ranks.append(next(r for r, i in enumerate(order, 1) if chunks[i].source == item["source"]))
    ranks = np.array(ranks)
    return {
        "hit@1": float((ranks == 1).mean()),
        "hit@3": float((ranks <= 3).mean()),
        "mrr": float((1 / ranks).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true", help="also test embeddings")
    args = parser.parse_args()

    chunks = load_folder(DOCS)
    questions = [json.loads(x) for x in QUESTIONS.read_text(encoding="utf-8").splitlines() if x]
    bm25, tfidf = BM25(chunks), CharTfidf(chunks)
    retrievers = {"bm25": bm25, "char_tfidf": tfidf, "hybrid": Hybrid([bm25, tfidf])}
    if args.dense:
        dense = Dense(chunks)
        retrievers |= {"dense": dense, "hybrid+dense": Hybrid([bm25, tfidf, dense])}

    print(f"{len(questions)} questions, {len(chunks)} chunks")
    for name, retriever in retrievers.items():
        scores = evaluate(retriever, chunks, questions)
        print(f"{name:14s}" + "  ".join(f"{k}={v:.2f}" for k, v in scores.items()))


if __name__ == "__main__":
    main()
