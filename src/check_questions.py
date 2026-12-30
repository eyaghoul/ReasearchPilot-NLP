import json
from pathlib import Path


QUESTIONS = Path(__file__).resolve().parents[1] / "data" / "eval" / "questions.jsonl"


def main() -> None:
    if not QUESTIONS.exists():
        raise SystemExit(f"Missing questions file: {QUESTIONS}")

    rows = []
    for line_number, line in enumerate(
        QUESTIONS.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Line {line_number}: invalid JSON: {exc}")

        required = {"id", "split", "paper_id", "question", "answerable", "answer"}
        missing = sorted(required - row.keys())
        if missing:
            raise SystemExit(
                f"Line {line_number}: missing required fields: {', '.join(missing)}"
            )
        if not isinstance(row["answerable"], bool):
            raise SystemExit(f"Line {line_number}: answerable must be boolean")
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise SystemExit(f"Line {line_number}: question must be a non-empty string")
        if not isinstance(row["answer"], str) and row["answer"] is not None:
            raise SystemExit(f"Line {line_number}: answer must be a string or null")
        if row["answerable"] and not row["answer"]:
            raise SystemExit(
                f"Line {line_number}: answerable questions must have an answer"
            )
        if not row["answerable"] and row["answer"] is not None:
            raise SystemExit(
                f"Line {line_number}: unanswerable questions should have answer null"
            )
        rows.append(row)

    expected_splits = {"dev": 10, "test": 25}
    for split, expected in expected_splits.items():
        actual = sum(row["split"] == split for row in rows)
        if actual != expected:
            raise SystemExit(
                f"{split}: expected {expected} questions, found {actual}"
            )

    answerable = sum(row["answerable"] for row in rows)
    unanswerable = sum(not row["answerable"] for row in rows)
    if len(rows) != 35:
        raise SystemExit(f"Expected 35 questions, found {len(rows)}")
    if answerable != 30 or unanswerable != 5:
        raise SystemExit(
            f"Expected 30 answerable and 5 unanswerable, "
            f"found {answerable} and {unanswerable}"
        )

    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("Question ids must be unique")

    print(
        f"Valid: {len(rows)} questions "
        f"({answerable} answerable, {unanswerable} unanswerable)"
    )


if __name__ == "__main__":
    main()
