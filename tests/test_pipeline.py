import csv
from pathlib import Path

import duckdb
import pytest

from i2i_recommender import recommender
from i2i_recommender.config import ModelConfig
from i2i_recommender.recommender import predict, train_model


def _save(con, root, table):
    path = root / f"{table}.parquet"
    con.table(table).write_parquet(str(path))
    return path


def _read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["request_id", "item_ids"]
        return [(r["request_id"], r["item_ids"].split()) for r in reader]


@pytest.fixture
def sample(tmp_path: Path):
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE catalog AS SELECT * FROM (VALUES
                ('-105', 'cars', 'a', '77'),
                ('-203', 'cars', 'a', '77'),
                ('718', 'cars', 'b', '77'),
                ('-54', 'cars', 'a', '77'),
                ('seen-only', 'cars', 'a', '77'),
                ('contacted', 'cars', 'a', '77'),
                ('cold', 'cars', 'a', '77'),
                ('wrong-cat', 'phones', 'a', '77'),
                ('wrong-region', 'cars', 'a', '78')
            ) c(item_id, microcat_id, location_id, region_id)
            """
        )
        con.execute(
            """
            CREATE TABLE history AS
            SELECT e.*, c.microcat_id, c.location_id, c.region_id
            FROM (VALUES
                ('u1', '-105', 'view', 100),
                ('u1', 'seen-only', 'view', 110),
                ('u1', '-203', 'favorite', 120),
                ('u1', '718', 'first_text_message', 130),
                ('u2', '-105', 'view', 200),
                ('u2', '-54', 'first_text_message', 210),
                ('buyer', '-105', 'view', 800),
                ('buyer', 'contacted', 'first_text_message', 850),
                ('buyer', 'seen-only', 'view', 900),
                ('future', '-105', 'view', 1000),
                ('future', 'cold', 'first_text_message', 1001),
                ('buyer', 'cold', 'first_text_message', 1100)
            ) e(user_id, item_id, event_type, event_time_offset_us)
            JOIN catalog c USING (item_id)
            """
        )
        con.execute(
            """
            CREATE TABLE requests AS SELECT * FROM (VALUES
                ('r_42_-105', 'buyer', '-105', 800),
                ('r_missing', 'buyer', 'missing', 820)
            ) r(request_id, user_id, anchor_item_id, anchor_view_offset_us)
            """
        )
        args = {
            "catalog_path": _save(con, tmp_path, "catalog"),
            "history_path": _save(con, tmp_path, "history"),
            "requests_path": _save(con, tmp_path, "requests"),
            "model_path": tmp_path / "model.duckdb",
        }
    summary = train_model(**args, cutoff_us=1000)
    return args, summary


def test_end_to_end_submission_applies_all_hard_filters(sample, tmp_path, monkeypatch):
    args, _ = sample
    monkeypatch.setattr(recommender, "BATCH_SIZE", 1)
    answer = tmp_path / "answer.csv"
    summary = predict(**args, output_path=answer)
    first, second = _read(answer)
    assert first[0] == "r_42_-105"
    assert second == ("r_missing", [])
    ranked = first[1]
    assert set(ranked) == {"-203", "718", "-54", "seen-only", "cold"}
    assert len(ranked) == 5
    assert summary["requests"] == 2
    assert summary["missing_anchor_items"] == 1


def test_training_artifacts_are_strictly_before_cutoff(sample):
    args, summary = sample
    assert summary.train_events == 9
    with duckdb.connect(str(args["model_path"]), read_only=True) as con:
        cutoff = con.execute("SELECT value FROM model_metadata WHERE key='cutoff_us'").fetchone()[0]
        assert cutoff == "1000"
        score = con.execute("SELECT popularity_score FROM popularity WHERE item_id='cold'").fetchone()[0]
        assert score == 0.0
        pairs = con.execute("SELECT count(*) FROM pair_scores WHERE target_item_id='cold'").fetchone()[0]
        assert pairs == 0


def test_training_can_refresh_existing_model(sample):
    args, first = sample
    second = train_model(**args, cutoff_us=1000)
    assert second == first


def test_many_old_contacts_and_separate_candidate_order(tmp_path):
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE catalog AS
            SELECT lpad(i::VARCHAR, 3, '0') AS item_id,
                   'm' AS microcat_id,
                   CASE WHEN i = 80 THEN 'here' ELSE 'far' END AS location_id,
                   'r' AS region_id
            FROM range(140) t(i)
            UNION ALL SELECT 'anchor', 'm', 'here', 'r'
            """
        )
        con.execute(
            """
            CREATE TABLE history AS
            SELECT 'buyer' AS user_id, item_id,
                   'first_text_message' AS event_type,
                   -4000000000000 AS event_time_offset_us,
                   microcat_id, location_id, region_id
            FROM catalog WHERE item_id < '040'
            """
        )
        con.execute(
            """
            CREATE TABLE requests AS SELECT * FROM (VALUES
                ('known', 'buyer', 'anchor', -1),
                ('new', 'new-buyer', 'anchor', -1)
            ) r(request_id, user_id, anchor_item_id, anchor_view_offset_us)
            """
        )
        paths = {
            "catalog_path": _save(con, tmp_path, "catalog"),
            "history_path": _save(con, tmp_path, "history"),
            "requests_path": _save(con, tmp_path, "requests"),
            "model_path": tmp_path / "model.duckdb",
        }
    config = ModelConfig(fallback_items_per_group=3)
    train_model(**paths, config=config)
    output = tmp_path / "answer.csv"
    candidates = tmp_path / "candidates.csv"
    report = predict(**paths, output_path=output, candidates_path=candidates)
    known, new = _read(output)
    first, second = _read(candidates)
    assert first[1] == [f"{i:03d}" for i in range(40, 140)]
    assert second[1][0] == "000"
    assert known[1][0] == "080"
    assert set(known[1]) <= set(first[1])
    assert len(set(known[1])) == len(set(new[1])) == 10
    assert report["requests_with_full_top_k"] == 2
    assert report["inference_cutoff_us"] == 0


def test_previous_answer_survives_failed_batch(sample, tmp_path, monkeypatch):
    paths, _ = sample
    output = tmp_path / "answer.csv"
    predict(**paths, output_path=output)
    previous = output.read_bytes()
    original = recommender._rank_batch

    def fail_second(con, cfg, start, *rest):
        if start > 0:
            raise RuntimeError("сбой второй пачки")
        return original(con, cfg, start, *rest)

    monkeypatch.setattr(recommender, "BATCH_SIZE", 1)
    monkeypatch.setattr(recommender, "_rank_batch", fail_second)
    with pytest.raises(RuntimeError, match="второй пачки"):
        predict(**paths, output_path=output)
    assert output.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_prediction_protects_model_and_inputs(sample):
    paths, _ = sample
    for target in paths.values():
        with pytest.raises(ValueError, match="совпадает"):
            predict(**paths, output_path=target)


def test_changed_catalog_rejects_duplicate_item_ids(sample, tmp_path):
    paths, _ = sample
    strings = {name: str(path) for name, path in paths.items()}
    output = tmp_path / "answer.csv"
    predict(**strings, output_path=output)
    previous = output.read_bytes()
    with duckdb.connect() as con:
        catalog = con.read_parquet(strings["catalog_path"])
        changed = tmp_path / "changed.parquet"
        catalog.union(catalog).write_parquet(str(changed))
    strings["catalog_path"] = str(changed)
    with pytest.raises(ValueError, match="item_id"):
        predict(**strings, output_path=output)
    assert output.read_bytes() == previous


def test_csv_preserves_request_id_with_control_characters(sample, tmp_path):
    paths, _ = sample
    request_id = 'q\rz,"ключ"'
    with duckdb.connect() as con:
        con.execute(
            "CREATE TABLE special AS SELECT ? AS request_id, 'buyer' AS user_id, "
            "'-105' AS anchor_item_id, 800 AS anchor_view_offset_us",
            [request_id],
        )
        paths["requests_path"] = _save(con, tmp_path, "special")
    output = tmp_path / "answer.csv"
    predict(**paths, output_path=output)
    (row,) = _read(output)
    assert row[0] == request_id
