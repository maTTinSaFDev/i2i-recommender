import csv

import duckdb
import numpy as np
import pytest

from i2i_recommender import recommender
from i2i_recommender.config import DAY_US
from i2i_recommender.pipeline import fit_pipeline
from i2i_recommender.ranker import _labeled_batch
from i2i_recommender.recommender import predict
from i2i_recommender.split import prepare_split
from scripts.demo_data import generate_demo


@pytest.fixture
def paths(tmp_path):
    root = generate_demo(tmp_path / "data")
    return {
        "catalog_path": root / "catalog.parquet",
        "history_path": root / "history.parquet",
        "requests_path": root / "requests.parquet",
        "model_path": tmp_path / "model.duckdb",
    }


def test_training_limit_keeps_whole_requests(paths, tmp_path):
    queries = tmp_path / "past.parquet"
    _, _, labels = prepare_split(
        paths["history_path"], tmp_path / "past_catalog.parquet", queries,
        -DAY_US, DAY_US, observed_before=0, training_limit=7,
    )
    with duckdb.connect() as con:
        rows = con.read_parquet(str(queries))
        assert rows.columns == ["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]
        assert [row[0] for row in rows.fetchall()] == sorted(labels)
    assert len(labels) == 7 and all(labels.values())


def test_training_groups_need_both_labels():
    data = {
        "seq": np.array([1, 1, 2, 2, 3, 3]),
        "request_id": ["a", "a", "b", "b", "c", "c"],
        "item_id": ["1", "2"] * 3,
    }
    labels = {"a": ["3"], "b": ["2"], "c": ["1", "2"]}
    matrix = np.arange(6).reshape(6, 1)
    x, y, groups = _labeled_batch(data, matrix, labels)
    assert groups.tolist() == [2, 2]
    assert y.tolist() == [0, 1]
    assert x.tolist() == [[2], [3]]


def test_saved_ranker_and_batch_independence(paths, tmp_path, monkeypatch):
    training = fit_pipeline(**paths, ranker="catboost")
    stats = training["catboost"]
    assert stats["feature_cutoff_us"] == -DAY_US
    assert stats["labels_end_us"] == 0
    assert [w["cutoff_us"] for w in stats["windows"]] == [i * DAY_US for i in range(-4, 0)]
    assert stats["validation_cutoff_us"] == -DAY_US
    assert stats["groups"] == stats["positives"] == 400
    assert stats["examples"] == 400 * 23
    answer = tmp_path / "answer.csv"
    pool = tmp_path / "pool.csv"
    report = predict(**paths, output_path=answer, candidates_path=pool)
    assert report["ranker"] == "catboost"
    assert report["requests_with_full_top_k"] == 100
    assert report["average_candidates"] == 23
    assert report["average_recommendations"] == 10
    monkeypatch.setattr(recommender, "BATCH_SIZE", 17)
    repeated = tmp_path / "repeated.csv"
    predict(**paths, output_path=repeated)
    assert answer.read_bytes() == repeated.read_bytes()
    simple = tmp_path / "simple.csv"
    other_pool = tmp_path / "other_pool.csv"
    predict(**paths, output_path=simple, candidates_path=other_pool, use_baseline=True)
    assert pool.read_bytes() == other_pool.read_bytes()
    assert answer.read_bytes() != simple.read_bytes()
    fit_pipeline(**paths, ranker="baseline")
    report = predict(**paths, output_path=repeated)
    assert report["ranker"] == "baseline"
    assert repeated.read_bytes() == simple.read_bytes()
    with duckdb.connect(str(paths["model_path"]), read_only=True) as con:
        assert ("catboost_model",) not in con.sql("SHOW TABLES").fetchall()


def test_future_contacts_cannot_change_predictions(paths, tmp_path):
    before = fit_pipeline(**paths, ranker="catboost")
    answer = tmp_path / "before.csv"
    predict(**paths, output_path=answer)
    with answer.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    item = int(row["item_ids"].split()[0])
    augmented = tmp_path / "future.parquet"
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE augmented AS
            SELECT * FROM read_parquet(?)
            UNION ALL
            SELECT r.user_id, c.item_id, e.kind, e.t,
                   c.microcat_id, c.location_id, c.region_id
            FROM read_parquet(?) r CROSS JOIN read_parquet(?) c
            CROSS JOIN (VALUES ('first_text_message', 0), ('view', 1)) e(kind, t)
            WHERE r.request_id = ? AND c.item_id = ?
            """,
            [str(paths[k]) for k in ("history_path", "requests_path", "catalog_path")]
            + [row["request_id"], item],
        )
        con.table("augmented").write_parquet(str(augmented))
    paths["history_path"] = augmented
    after = fit_pipeline(**paths, ranker="catboost")
    assert before["catboost"] == after["catboost"]
    result = tmp_path / "after.csv"
    predict(**paths, output_path=result)
    assert result.read_bytes() == answer.read_bytes()


def test_no_labels_does_not_replace_model(paths, tmp_path):
    fit_pipeline(**paths, ranker="catboost")
    original = paths["model_path"].read_bytes()
    empty = tmp_path / "no_messages.parquet"
    with duckdb.connect() as con:
        history = con.read_parquet(str(paths["history_path"]))
        history.filter("event_type <> 'first_text_message'").write_parquet(str(empty))
    paths["history_path"] = empty
    with pytest.raises(ValueError, match="Нет первых сообщений"):
        fit_pipeline(**paths, ranker="catboost")
    assert paths["model_path"].read_bytes() == original


def test_unknown_anchor_with_catboost(paths, tmp_path):
    fit_pipeline(**paths, ranker="catboost")
    unknown = tmp_path / "unknown.parquet"
    with duckdb.connect() as con:
        query = con.sql(
            "SELECT 'q' AS request_id, 'u' AS user_id, 999 AS anchor_item_id, -1 AS anchor_view_offset_us"
        )
        query.write_parquet(str(unknown))
    paths["requests_path"] = unknown
    answer = tmp_path / "empty.csv"
    report = predict(**paths, output_path=answer)
    assert report["missing_anchor_items"] == 1
    assert answer.read_text(encoding="utf-8").splitlines() == ["request_id,item_ids", "q,"]
