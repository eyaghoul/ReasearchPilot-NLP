
from src.evaluate import evidence_for_question, matches, metrics


def test_first_hit_at_rank_two():
    hits = [
        {"paper_id": "a", "text": "x", "rank": 0},
        {"paper_id": "b", "text": "y", "rank": 1}
    ]

    evidence = [
        {"paper_id": "b", "quote": "y"}
    ]

    assert metrics(hits, evidence, "passage") == (1.0, 0.5)


def test_question_without_evidence_is_evaluated_at_paper_level():
    question = {
        "paper_id": "a",
        "answer": "Residual learning.",
    }

    evidence = evidence_for_question(question, level="paper")
    hits = [{"paper_id": "a", "text": "irrelevant", "rank": 1}]

    assert evidence == [{"paper_id": "a"}]
    assert metrics(hits, evidence, "paper") == (1.0, 1.0)


def test_question_without_evidence_has_no_passage_evidence():
    question = {
        "paper_id": "a",
        "answer": "Residual learning.",
    }

    assert evidence_for_question(question, level="passage") == []


def test_empty_evidence_returns_zero_metrics():
    assert metrics([], [], "passage") == (0.0, 0.0)


def test_genuine_evidence_requires_80_percent_token_overlap():
    chunk = {
        "paper_id": "a",
        "text": "the transformer uses recurrence convolution attention",
    }

    insufficient = {
        "paper_id": "a",
        "quote": "recurrence convolution attention mechanisms",
    }
    sufficient = {
        "paper_id": "a",
        "quote": "the transformer uses recurrence convolution",
    }

    assert matches(chunk, insufficient, "passage") is False
    assert matches(chunk, sufficient, "passage") is True


def test_mrr_is_limited_to_top_five():
    hits = [
        {"paper_id": "a", "text": "wrong", "rank": 1},
        {"paper_id": "b", "text": "wrong", "rank": 2},
        {"paper_id": "c", "text": "wrong", "rank": 3},
        {"paper_id": "d", "text": "wrong", "rank": 4},
        {"paper_id": "e", "text": "wrong", "rank": 5},
        {"paper_id": "f", "text": "match", "rank": 6},
    ]
    evidence = [{"paper_id": "f", "quote": "match"}]

    assert metrics(hits, evidence, "passage") == (0.0, 0.0)

