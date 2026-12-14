import duckdb
import numpy as np
import pytest

from i2i_recommender import ranker
from i2i_recommender.cli import _execute, build_parser
from i2i_recommender.config import DAY_US, LOSSES, ModelConfig
from i2i_recommender.pipeline import _fit_history, fit_pipeline
from i2i_recommender.ranker import TrainingWindow, _group_weights, _validation_ndcg
from scripts.demo_data import generate_demo


def test_weights_equalize_total_pair_weight():
    sizes = np.array([3, 5])
    y = np.array([1, 0, 0, 1, 0, 1, 0, 0])
    weights = _group_weights(y, sizes)
    assert weights[0] * 2 == pytest.approx(weights[-1] * 6)
    assert weights[0] == weights[2]
    assert weights[3] == weights[7]


def test_selection_ties_keep_candidate_order():
    w = TrainingWindow(0, np.zeros((5, 1)), np.array([1, 0, 0, 0, 1]), np.array([3, 2]), 2, 2)
    assert _validation_ndcg(np.zeros(5), w) == pytest.approx((1 + 1 / np.log2(3)) / 2)


def test_group_limit_applies_after_misses(monkeypatch):
    labels = {"a": ["absent"], "b": ["x"], "c": ["y"], "d": ["x"]}
    monkeypatch.setattr(ranker, "TRAIN_BATCH", 2)
    monkeypatch.setattr(ranker, "build_candidates", lambda *args: None)
    batches = iter((0, 2))

    def features(*args):
        offset = next(batches)
        data = {
            "seq": np.repeat(np.arange(offset + 1, offset + 3), 2),
            "request_id": np.repeat(list(labels)[offset:offset + 2], 2),
            "item_id": ["x", "y"] * 2,
        }
        return data, data["seq"][:, None]

    monkeypatch.setattr(ranker, "read_features", features)
    window = ranker.collect_window(None, ModelConfig(), 0, 4, labels, 2)
    assert window.sizes.tolist() == [2, 2]
    assert window.target.tolist() == [1, 0, 0, 1]
    assert window.examined == 3
    assert window.matrix[:, 0].tolist() == [2, 2, 3, 3]


def test_sparse_older_window_does_not_consume_group_budget(tmp_path):
    root = generate_demo(tmp_path / "demo")
    history = tmp_path / "short.parquet"
    with duckdb.connect() as con:
        con.execute("""
            CREATE TEMP TABLE short_log AS
            SELECT * FROM read_parquet(?) WHERE starts_with(user_id, 'buyer_-1_')
            UNION ALL SELECT 'orphan', 1, 'first_text_message', ?, 1, 1, 77
        """, [str(root / "history.parquet"), -2 * DAY_US])
        con.table("short_log").write_parquet(str(history))
    _, stats = _fit_history(history, 0, ModelConfig(
        training_windows=2, max_train_groups=12, iterations=4, loss="auto",
    ))
    assert stats["groups"] == 12
    assert stats["validation_cutoff_us"] is None
    assert stats["loss"] == "pairlogit-normalized"
    assert stats["windows"][0]["cutoff_us"] == -DAY_US


def test_auto_selection_and_cli_dates(tmp_path):
    root = generate_demo(tmp_path / "demo")
    options = build_parser().parse_args([
        "evaluate", "--data-dir", str(root), "--model-path", str(tmp_path / "v.duckdb"),
        "--ranker", "catboost", "--training-windows", "2", "--max-train-groups", "26",
        "--loss", "auto", "--iterations", "6", "--early-stopping-rounds", "2",
        "--max-anchor-age-hours", "24", "--cutoffs-us", str(-DAY_US), str(-2 * DAY_US),
    ])
    report = _execute(options)
    assert report["window_count"] == 2
    for result in report["windows"]:
        t = result["cutoff_us"]
        assert result["diagnostics"]["anchor_count"] == 100
        stats = result["training"]["catboost"]
        assert stats["groups"] == 26
        assert stats["validation_cutoff_us"] == t - DAY_US
        assert stats["labels_end_us"] == t
        assert stats["windows"][0]["cutoff_us"] == t - 2 * DAY_US
        assert set(stats["validation_scores"]) == set(LOSSES)
        assert stats["validation_scores"][stats["loss"]]["ndcg@10"] == max(
            x["ndcg@10"] for x in stats["validation_scores"].values()
        )
        assert 1 <= stats["trees"] <= 6


def test_single_window_explicit(tmp_path):
    root = generate_demo(tmp_path / "demo")
    result = fit_pipeline(
        history_path=root / "history.parquet", catalog_path=root / "catalog.parquet",
        model_path=tmp_path / "one.duckdb", cutoff_us=0, ranker="catboost",
        config=ModelConfig(training_windows=1, loss="pairlogit", iterations=4),
    )
    stats = result["catboost"]
    assert stats["loss"] == "pairlogit"
    assert stats["groups"] == 100
    assert stats["examples"] == 2300
    assert stats["validation_scores"] == {}


@pytest.mark.parametrize("key, value", [
    ("training_windows", 0), ("max_train_groups", False), ("als_quota", -1),
    ("loss", "unknown"), ("max_anchor_age_hours", -3), ("als_regularization", 0),
    ("contact_prior_strength", 0), ("depth", 17), ("learning_rate", -1.0),
])
def test_bad_options(key, value):
    with pytest.raises(ValueError, match=key):
        ModelConfig(**{key: value})
