
import argparse
import csv
import time

from .bm25 import BM25Retriever, load
from .dense import DenseRetriever
from .generate import answer
from .config import *


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    log("Starting generation...")

    log("Loading chunks...")
    chunks = load()
    log(f"Loaded {len(chunks)} chunks.")

    log("Loading test questions...")
    questions = [q for q in load(QUESTIONS) if q["split"] == "test"]
    log(f"Loaded {len(questions)} test questions.")

    RESULTS.mkdir(exist_ok=True)

    out = RESULTS / f"answers_runs{args.runs}_t{args.temperature}.csv"

    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        w.writerow([
            "id", "method", "run", "question", "answer",
            "passages", "cited", "invalid", "seconds",
            "correctness", "faithfulness", "citation_accuracy"
        ])

        for name, cls in [
            ("bm25", BM25Retriever),
            ("dense", DenseRetriever)
        ]:
            log(f"Initializing {name} retriever...")

            retriever = cls(chunks)

            log(f"{name} retriever initialized.")

            for qi, q in enumerate(questions, 1):
                log(f"[{name}] Question {qi}/{len(questions)}: {q['id']}")

                hits = retriever.search(q["question"])

                for run in range(args.runs):
                    start = time.time()

                    log(f"Generating answer (run {run + 1}/{args.runs})...")

                    text, cited, invalid = answer(
                        q["question"],
                        hits,
                        SEED + run,
                        args.temperature
                    )

                    elapsed = round(time.time() - start, 1)

                    log(f"Answer generated in {elapsed}s.")

                    w.writerow([
                        q["id"],
                        name,
                        run,
                        q["question"],
                        text,
                        " || ".join(
                            f"[{i}] {h['chunk_id']}: {h['text']}"
                            for i, h in enumerate(hits, 1)
                        ),
                        cited,
                        invalid,
                        elapsed,
                        "",
                        "",
                        ""
                    ])

                    f.flush()

    log(f"Generation completed! Results saved to {out}")


if __name__ == "__main__":
    main()
