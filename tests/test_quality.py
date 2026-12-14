import math

import duckdb
import pytest

from i2i_recommender.config import DAY_US, ModelConfig
from i2i_recommender.evaluation import evaluate_temporal, evaluate_windows
from i2i_recommender.metrics import evaluate_rankings, oracle_ndcg_at_k


def test_recall_depth_and_oracle_are_measured_before_ranking():
    pool = [str(i) for i in range(1, 120)]
    relevant = {"10", "50", "100", "110", "absent"}
    report = evaluate_rankings(
        {"r": ["110", "50", "10", "100"]}, {"r": relevant},
        candidates={"r": ["1"] + pool}, detailed=True,
    )
    assert report["recall@10"] == pytest.approx(1 / 5)
    assert report["recall@50"] == pytest.approx(2 / 5)
    assert report["recall@100"] == pytest.approx(3 / 5)
    expected = sum(1 / math.log2(i + 1) for i in range(1, 5))
    assert report["oracle_ndcg@10"] == pytest.approx(expected / (expected + 1 / math.log2(6)))
    assert report["oracle_ndcg@10"] == report["ndcg@10"]


def test_oracle_has_the_same_denominator_as_ndcg():
    assert oracle_ndcg_at_k(["x", "x"], ["x", "y"]) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert oracle_ndcg_at_k(["x", "x"], ["x", "y"], k=1) == 1
    assert oracle_ndcg_at_k(["x"], []) == 0
    assert oracle_ndcg_at_k([], ["x"]) == 0
    with pytest.raises(ValueError):
        oracle_ndcg_at_k([], [], k=0)


@pytest.fixture
def inputs(tmp_path):
    history = tmp_path / "history.parquet"
    with duckdb.connect() as con:
        con.sql(f"""
            SELECT user_id, item_id, event_type, t AS event_time_offset_us,
                   category AS microcat_id, 'l' AS location_id, 'r' AS region_id
            FROM (VALUES
                ('old', 'old_anchor', 'view', {-DAY_US - 1}, 'small'),
                ('new', 'a', 'view', {-DAY_US}, 'large'),
                ('buyer', 'b', 'favorite', -30, 'large'),
                ('buyer', 'a', 'view', -1, 'large'),
                ('other', 'c', 'favorite', -2, 'large'),
                ('buyer', 'b', 'first_text_message', 1, 'large'),
                ('buyer', 'c', 'first_text_message', 2, 'large'),
                ('buyer', 'c', 'first_text_message', 3, 'large'),
                ('buyer', 'missing', 'first_text_message', 4, 'large'),
                ('buyer', 'a', 'first_text_message', 5, 'large'),
                ('buyer', 'old_anchor', 'first_text_message', 6, 'small'),
                ('other', 'b', 'favorite', {2 * DAY_US - 1}, 'large')
            ) e(user_id, item_id, event_type, t, category)
            UNION ALL
            SELECT 'seed'||i, 'item'||i, 'favorite', -4, 'large', 'l', 'r' FROM range(100) t(i)
        """).write_parquet(str(history))
    return dict(catalog_path=tmp_path / "missing.parquet", history_path=history,
                model_path=tmp_path / "model.duckdb")


def test_evaluate_segments_respect_cutoff_and_split_mixed_targets(inputs):
    report = evaluate_temporal(**inputs, cutoff_us=0)
    diagnostics = report["diagnostics"]
    assert diagnostics["anchor_count"] == 3
    assert diagnostics["anchors_older_than_24h"] == 1
    assert diagnostics["first_contacts_for_queries"] == 5
    assert diagnostics["eligible_contacts"] == 2
    for reason in ("excluded_missing_snapshot", "excluded_other_segment", "excluded_anchor"):
        assert diagnostics[reason] == 1
    segments = report["segments"]
    assert segments["buyer_returning"]["total_requests"] == 1
    assert segments["buyer_new"]["total_requests"] == 2
    assert segments["anchor_age_le_24h"]["total_requests"] == 2
    assert segments["catalog_gt_100"]["total_requests"] == 2
    assert segments["catalog_le_100"]["total_requests"] == 1
    assert segments["target_seen"]["requests"] == 1
    assert segments["target_unseen"]["requests"] == 1
    assert report["favorite"]["segments"]["target_seen"]["ndcg@10"] == 1
    group = "metrics_requests_with_relevant"
    assert report[group]["requests"] == 1
    assert report[group]["ndcg@10"] <= report[group]["oracle_ndcg@10"]
    assert report[group]["recall@100"] == report["favorite"][group]["recall@100"]
    assert report["ndcg_gain_vs_favorite"] == pytest.approx(
        report[group]["ndcg@10"] - report["favorite"][group]["ndcg@10"]
    )


def test_anchor_age_and_candidate_limit_are_respected(inputs):
    report = evaluate_temporal(
        **inputs, cutoff_us=0, config=ModelConfig(max_anchor_age_hours=24, candidate_limit=4),
    )
    assert report["diagnostics"]["anchor_count"] == 2
    assert report["diagnostics"]["anchors_older_than_24h"] == 0
    assert report["average_candidate_count_at_100"] == 4
    assert report["prediction"]["average_candidates"] == 4
    assert report["coverage_at_10"] == 0


def test_evaluate_windows_refits_chronologically_and_skips_empty_positive_days(inputs):
    result = evaluate_windows(**inputs, cutoffs_us=[DAY_US, 0])
    first, second = result["windows"]
    assert result["window_count"] == 2
    assert result["windows_with_relevant"] == 1
    assert [first["training"]["cutoff_us"], second["training"]["cutoff_us"]] == [0, DAY_US]
    assert "model_path" not in first["training"]
    assert second["training"]["model_path"] == str(inputs["model_path"])
    for group in ("metrics_all_requests", "metrics_requests_with_relevant"):
        assert second[group]["ndcg@10"] == 0
        denominator = 2 if group == "metrics_all_requests" else 1
        assert result["mean"][group]["ndcg@10"] == first[group]["ndcg@10"] / denominator
    assert result["mean"]["ndcg_gain_vs_favorite"] == first["ndcg_gain_vs_favorite"]


@pytest.mark.parametrize("cutoffs", [[], [0, 0], [False], [2**63]])
def test_evaluate_windows_checks_dates_before_training(inputs, cutoffs):
    with pytest.raises(ValueError, match="cutoffs_us"):
        evaluate_windows(**inputs, cutoffs_us=cutoffs)
    assert not inputs["model_path"].exists()
