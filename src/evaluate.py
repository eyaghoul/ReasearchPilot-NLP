
import argparse
import json

from .bm25 import BM25Retriever, load, tokenize
from .dense import DenseRetriever
from .config import *


def matches(chunk, ev, level):
    if chunk["paper_id"] != ev["paper_id"]:
        return False
    if level == "paper":
        return True

    quote = set(tokenize(ev["quote"]))

    if not quote:
        return False

    return (
        len(quote & set(tokenize(chunk["text"]))) / len(quote)
        >= 0.8
    )


def evidence_for_question(question, level="passage"):
    if level == "paper":
        paper_id = question.get("paper_id")
        return [{"paper_id": paper_id}] if paper_id else []

    evidence = question.get("evidence")
    if not isinstance(evidence, list):
        return []

    return [
        ev
        for ev in evidence
        if (
            isinstance(ev, dict)
            and ev.get("paper_id")
            and isinstance(ev.get("quote"), str)
            and ev["quote"].strip()
        )
    ]


def metrics(hits, evidence, level, k=5):
    if not evidence:
        return 0.0, 0.0

    if level == "paper":
        # Keep only one result per paper.
        hits = list(
            {
                h["paper_id"]: h
                for h in reversed(hits)
            }.values()
        )[::-1]
        hits.sort(key=lambda h: h["rank"])
        evidence = list(
            {
                e["paper_id"]: e
                for e in evidence
            }.values()
        )

    found = sum(
        any(matches(h, e, level) for h in hits[:k])
        for e in evidence
    )

    rr = next(
        (
            1 / i
            for i, h in enumerate(hits[:k], 1)
            if any(matches(h, e, level) for e in evidence)
        ),
        0.0
    )

    return found / len(evidence), rr


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--split", default="dev")

    ap.add_argument(
        "--corpus",
        choices=["full", "abstracts"],
        default="full"
    )

    args = ap.parse_args()

    chunks = load(
        CHUNKS if args.corpus == "full" else ABSTRACTS
    )

    questions = [
        q for q in load(QUESTIONS)
        if q["split"] == args.split and q["answerable"]
    ]

    if not questions:
        raise ValueError(
            f"No answerable questions found for split: {args.split}"
        )

    levels = (
        ["paper", "passage"]
        if args.corpus == "full"
        else ["paper"]
    )

    for name, cls in [
        ("bm25", BM25Retriever),
        ("dense", DenseRetriever)
    ]:
        retriever = cls(chunks)

        ranked = [
            [
                {**h, "rank": i}
                for i, h in enumerate(
                    retriever.search(q["question"], len(chunks)),
                    start=1
                )
            ]
            for q in questions
        ]

        for level in levels:
            if level == "paper":
                res = [
                    metrics(
                        h,
                        evidence_for_question(q, level="paper"),
                        level,
                    )
                    for h, q in zip(ranked, questions)
                ]
            else:
                passage_items = [
                    (
                        h,
                        evidence_for_question(q, level="passage"),
                    )
                    for h, q in zip(ranked, questions)
                ]
                passage_items = [
                    (h, evidence)
                    for h, evidence in passage_items
                    if evidence
                ]

                if not passage_items:
                    continue

                res = [
                    metrics(h, evidence, level)
                    for h, evidence in passage_items
                ]

            recall = sum(r for r, _ in res) / len(res)
            mrr = sum(m for _, m in res) / len(res)

            print(
                f"{name:6} {args.corpus:9} {level:8} "
                f"Recall@5={recall:.3f} MRR={mrr:.3f}"
            )


if __name__ == "__main__":
    main()
