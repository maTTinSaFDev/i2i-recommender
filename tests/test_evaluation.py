from pathlib import Path

import duckdb
import pytest

from i2i_recommender import evaluation
from i2i_recommender.config import DAY_US, ModelConfig
from i2i_recommender.evaluation import (
    _prepare_split,
    _score_files,
    evaluate_temporal,
)


def _history(path: Path, rows: list) -> None:
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE history(
                user_id VARCHAR, item_id VARCHAR, event_type VARCHAR,
                event_time_offset_us BIGINT,
                microcat_id VARCHAR, location_id VARCHAR, region_id VARCHAR
            )
            """
        )
        con.executemany("INSERT INTO history VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        con.table("history").write_parquet(str(path))


def test_temporal_evaluation_uses_future_window_only_as_labels(tmp_path: Path) -> None:
    history = tmp_path / "history.parquet"
    model = tmp_path / "validation.duckdb"
    _history(history, [
        ("train-1", "anchor", "view", 100, "m", "l", "r"),
        ("train-1", "target", "first_text_message", 200, "m", "l", "r"),
        ("train-2", "anchor", "view", 300, "m", "l", "r"),
        ("train-2", "target", "favorite", 400, "m", "l", "r"),
        ("buyer", "anchor", "view", 900, "m", "l", "r"),
        ("buyer", "target", "first_text_message", 1100, "m", "l", "r"),
    ])
    report = evaluate_temporal(
        catalog_path=tmp_path / "absent.parquet",
        history_path=history,
        model_path=model,
        cutoff_us=1000,
    )
    assert report["cutoff_us"] == 1000
    assert report["training"]["cutoff_us"] == 1000
    assert report["training"]["train_events"] == 5
    assert report["metrics_all_requests"]["requests"] == 3
    positive = report["metrics_requests_with_relevant"]
    assert positive["requests"] == 1
    assert positive["recall@100"] == 1.0
    assert positive["ndcg@10"] == 1.0
    assert report["warnings"]
    assert "i2i-evaluation-" not in str(report)


def test_snapshot_and_targets_are_point_in_time(tmp_path: Path) -> None:
    history = tmp_path / "history.parquet"
    snapshot = tmp_path / "catalog.parquet"
    requests = tmp_path / "requests.parquet"
    _history(history, [
        ("u", "anchor", "view", 990, "m", "l", "r"),
        ("x", "good", "favorite", 100, "old", "l", "r"),
        ("x", "good", "favorite", 900, "m", "new", "r"),
        ("u", "old", "first_text_message", 999, "m", "l", "r"),
        ("x", "late", "favorite", 800, "m", "l", "r"),
        ("u", "good", "first_text_message", 1000, "future", "l", "z"),
        ("u", "old", "first_text_message", 1001, "m", "l", "r"),
        ("u", "new", "first_text_message", 1002, "m", "l", "r"),
        ("u", "anchor", "first_text_message", 1003, "m", "l", "r"),
        ("u", "late", "first_text_message", 1100, "m", "l", "r"),
    ])
    _, _, labels = _prepare_split(history, snapshot, requests, 1000, 100)
    assert labels == {"val_u": ["good"]}
    with duckdb.connect() as con:
        items = con.read_parquet(str(snapshot)).fetchall()
        assert ("good", "m", "new", "r") in items
        assert "new" not in {row[0] for row in items}
        row = con.read_parquet(str(requests)).fetchone()
        assert row == ("val_u", "u", "anchor", 990)


def test_default_cutoff_includes_last_microsecond(tmp_path: Path) -> None:
    history = tmp_path / "history.parquet"
    _history(history, [
        ("u", "a", "view", -DAY_US - 2, "m", "l", "r"),
        ("x", "b", "favorite", -DAY_US - 1, "m", "l", "r"),
        ("u", "b", "first_text_message", -1, "m", "l", "r"),
    ])
    cutoff, end, labels = _prepare_split(
        history, tmp_path / "catalog.parquet", tmp_path / "requests.parquet",
        None, DAY_US,
    )
    assert (cutoff, end) == (-DAY_US, 0)
    assert labels == {"val_u": ["b"]}


def test_recall_uses_candidates_and_ndcg_uses_ranking(tmp_path: Path) -> None:
    ranking = tmp_path / "ranking.csv"
    pool = tmp_path / "pool.csv"
    header = "request_id,item_ids\n"
    ranking.write_text(header + "r,1 2 3 4 5 6 7 8 9 10 hit\n", encoding="utf-8")
    pool.write_text(header + "r,hit 1 2 3 4 5 6 7 8 9 10\n", encoding="utf-8")
    report = _score_files(ranking, pool, {"r": ["hit"]})
    assert report["metrics_all_requests"]["recall@100"] == 1.0
    assert report["metrics_all_requests"]["ndcg@10"] == 0.0
    pool.write_text(header + "r,1 2\n", encoding="utf-8")
    report = _score_files(ranking, pool, {"r": ["hit"]})
    assert report["metrics_all_requests"]["recall@100"] == 0.0
    pool.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError, match="не совпадают"):
        _score_files(ranking, pool, {"r": ["hit"]})


def test_evaluate_preserves_candidate_limit(tmp_path: Path) -> None:
    history = tmp_path / "history.parquet"
    events = [("buyer", "a", "view", 1, "m", "l", "r")]
    events.extend(
        ("x", str(i), "favorite", 2, "m", "l", "r") for i in range(17)
    )
    _history(history, events)
    report = evaluate_temporal(
        catalog_path=tmp_path / "absent.parquet",
        history_path=history,
        model_path=tmp_path / "model.duckdb",
        cutoff_us=3,
        config=ModelConfig(candidate_limit=12),
    )
    assert report["prediction"]["top_k"] == 10
    assert report["average_candidate_count_at_100"] == 12


def test_training_window_never_uses_validation_messages(tmp_path: Path) -> None:
    history = tmp_path / "history.parquet"
    _history(history, [
        ("buyer", "a", "view", 90, "m", "l", "r"),
        ("x", "b", "favorite", 91, "m", "l", "r"),
        ("x", "c", "favorite", 92, "m", "l", "r"),
        ("buyer", "b", "first_text_message", 140, "m", "l", "r"),
        ("buyer", "c", "first_text_message", 150, "m", "l", "r"),
        ("late", "d", "view", 170, "m", "l", "r"),
    ])
    cutoff, end, labels = _prepare_split(
        history, tmp_path / "catalog.parquet", tmp_path / "requests.parquet",
        100, 100, observed_before=150,
    )
    assert cutoff == 100
    assert end == 141
    assert labels == {"val_buyer": ["b"]}


@pytest.mark.parametrize("same_pool", [True, False])
def test_compare_rankers_on_identical_requests(tmp_path, monkeypatch, same_pool):
    history = tmp_path / "history.parquet"
    _history(history, [
        ("u", "a", "view", 1, "m", "l", "r"),
        ("v", "a", "view", 2, "m", "l", "r"),
        ("x", "b", "favorite", 3, "m", "l", "r"),
        ("x", "c", "favorite", 4, "m", "l", "r"),
        ("u", "b", "first_text_message", 11, "m", "l", "r"),
    ])

    def fake_fit(**args):
        assert args["cutoff_us"] == 10
        assert args["ranker"] == "catboost"
        return {"ranker": "catboost"}

    def fake_predict(*, output_path, candidates_path, use_baseline=False, **inputs):
        assert inputs["top_k"] == 10
        header = "request_id,item_ids\n"
        order = "c b" if use_baseline else "b c"
        pool = "b c" if same_pool or not use_baseline else "b"
        output_path.write_text(header + f"val_u,{order}\nval_v,b c\n", encoding="utf-8")
        candidates_path.write_text(header + f"val_u,{pool}\nval_v,b c\n", encoding="utf-8")
        return {"top_k": 10}

    monkeypatch.setattr(evaluation, "fit_pipeline", fake_fit)
    monkeypatch.setattr(evaluation, "predict", fake_predict)
    inputs = {
        "catalog_path": tmp_path / "absent.parquet",
        "history_path": history,
        "model_path": tmp_path / "model.duckdb",
        "cutoff_us": 10,
        "ranker": "catboost",
    }
    if not same_pool:
        with pytest.raises(ValueError, match="Разные кандидаты"):
            evaluate_temporal(**inputs)
        return
    report = evaluate_temporal(**inputs)
    group = "metrics_requests_with_relevant"
    assert report[group]["ndcg@10"] == 1.0
    assert report["baseline"][group]["ndcg@10"] == pytest.approx(0.63092975)
    assert report["ndcg_gain"] == pytest.approx(0.36907025)
    assert report["metrics_all_requests"]["ndcg@10"] == 0.5
    assert report[group]["recall@100"] == report["baseline"][group]["recall@100"]


def test_evaluate_catboost_on_two_days(tmp_path: Path) -> None:
    history = tmp_path / "history.parquet"
    rows = [
        ("seed", f"item-{i}", "favorite", -3 * DAY_US + i, "m", "l", "r") for i in range(4)
    ]
    for boundary in (-DAY_US, 0):
        for i in range(10):
            user = f"buyer-{boundary}-{i}"
            target = f"item-{i % 4}"
            rows.extend([
                (user, "a", "view", boundary - 2000, "m", "l", "r"),
                (user, target, "favorite", boundary - 1000, "m", "l", "r"),
                (user, target, "first_text_message", boundary + 1000, "m", "l", "r"),
            ])
    rows.append(("seed", "a", "favorite", DAY_US - 1, "m", "l", "r"))
    _history(history, rows)
    report = evaluate_temporal(
        catalog_path=tmp_path / "absent.parquet",
        history_path=history,
        model_path=tmp_path / "model.duckdb",
        cutoff_us=0,
        ranker="catboost",
    )
    assert report["training"]["ranker"] == "catboost"
    trained = report["training"]["catboost"]
    assert trained["groups"] == 10 and trained["examples"] == 40
    assert trained["feature_cutoff_us"] == -DAY_US
    assert trained["labels_end_us"] == report["cutoff_us"]
    assert report["prediction"]["ranker"] == "catboost"
    assert report["metrics_all_requests"]["requests"] == 20
    group = "metrics_requests_with_relevant"
    assert report[group]["requests"] == 10
    baseline = report["baseline"][group]
    assert report[group]["recall@100"] == baseline["recall@100"] == 1.0
    assert report["ndcg_gain"] == pytest.approx(report[group]["ndcg@10"] - baseline["ndcg@10"])
