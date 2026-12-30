import argparse, csv, time
from .bm25 import BM25Retriever, load
from .dense import DenseRetriever
from .generate import answer
from .config import *

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()
    chunks = load()
    questions = [q for q in load(QUESTIONS) if q["split"] == "test"]
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"answers_runs{args.runs}_t{args.temperature}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "method", "run", "question", "answer", "passages", "cited",
                    "invalid", "seconds", "correctness", "faithfulness", "citation_accuracy"])
        for name, cls in [("bm25", BM25Retriever), ("dense", DenseRetriever)]:
            retriever = cls(chunks)
            for q in questions:
                hits = retriever.search(q["question"])
                for run in range(args.runs):
                    start = time.time()
                    text, cited, invalid = answer(q["question"], hits, SEED + run, args.temperature)
                    w.writerow([q["id"], name, run, q["question"], text,
                                " || ".join(f"[{i}] {h['chunk_id']}: {h['text']}" for i, h in enumerate(hits, 1)),
                                cited, invalid, round(time.time() - start, 1), "", "", ""])

if __name__ == "__main__":
    main()