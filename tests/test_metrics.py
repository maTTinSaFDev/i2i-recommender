import math

import pytest

from i2i_recommender.metrics import evaluate_rankings, ndcg_at_k, recall_at_k


def test_ndcg_is_one_for_ideal_ranking() -> None:
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, k=3) == pytest.approx(1.0)


def test_ndcg_uses_rank_discount() -> None:
    expected = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
    assert ndcg_at_k(["x", "a"], {"a"}, k=2) == pytest.approx(expected)


def test_duplicate_recommendations_only_keep_first_occurrence() -> None:
    assert ndcg_at_k(["a", "a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)


def test_short_and_empty_lists() -> None:
    assert recall_at_k(["a"], {"a", "b"}, k=100) == pytest.approx(0.5)
    assert recall_at_k([], {"a"}, k=100) == 0.0
    assert ndcg_at_k(["a"], set(), k=10) == 0.0
    assert recall_at_k(["a"], set(), k=100) == 0.0


@pytest.mark.parametrize("metric", [ndcg_at_k, recall_at_k])
@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k_is_rejected(metric, k) -> None:
    with pytest.raises(ValueError, match="positive"):
        metric(["a"], {"a"}, k=k)


def test_evaluate_rankings_handles_missing_predictions_and_empty_labels() -> None:
    result = evaluate_rankings(
        predictions={"r1": ["a"], "unknown": ["z"]},
        labels={"r1": {"a"}, "r2": {"b"}, "r3": set()},
        ndcg_k=10,
        recall_k=100,
    )
    assert result["ndcg@10"] == pytest.approx(1.0 / 3.0)
    assert result["recall@100"] == pytest.approx(1.0 / 3.0)
    assert result["requests"] == 3
    assert result["requests_with_relevant"] == 2


def test_separate_candidate_pool_is_respected() -> None:
    scores = evaluate_rankings({"r": ["a"]}, {"r": {"a"}}, candidates={})
    assert scores["ndcg@10"] == 1.0
    assert scores["recall@100"] == 0.0


def test_evaluate_rankings_empty_input() -> None:
    assert evaluate_rankings({}, {}) == {
        "ndcg@10": 0.0,
        "recall@100": 0.0,
        "requests": 0,
        "requests_with_relevant": 0,
    }
