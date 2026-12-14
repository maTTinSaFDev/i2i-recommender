from pathlib import Path

import duckdb
import pytest

from i2i_recommender.config import DAY_US, HOUR_US, ModelConfig
from i2i_recommender.training import train_model


@pytest.mark.parametrize(
    "name, value",
    [
        ("pair_half_life_hours", 0),
        ("recent_history_days", -1),
        ("max_session_items", 1.5),
        ("max_personal_neighbors", False),
        ("candidate_limit", 0),
        ("location_weight", -0.5),
        ("history_weight", float("nan")),
        ("popularity_weight", float("inf")),
    ],
)
def test_invalid_config(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        ModelConfig(**{name: value})


def _sample(root: Path) -> tuple[Path, Path, Path]:
    catalog = root / "catalog.parquet"
    history = root / "history.parquet"
    model = root / "model.duckdb"
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE items AS SELECT * FROM (VALUES
                ('A', 'm', 'l', 'r'),
                ('B', 'm', 'l', 'r'),
                ('C', 'm', 'l', 'other')
            ) t(item_id, microcat_id, location_id, region_id)
            """
        )
        con.execute("COPY items TO ? (FORMAT PARQUET)", [str(catalog)])
        con.execute(
            "COPY (SELECT * FROM items UNION ALL SELECT * FROM items) TO ? (FORMAT PARQUET)",
            [str(root / "duplicates.parquet")],
        )
        con.execute(
            f"""
            COPY (
                SELECT 'u' AS user_id, item_id, 'view' AS event_type,
                       event_time_offset_us, microcat_id, location_id, region_id
                FROM (VALUES
                    ('A', {-30 * DAY_US - 6 * HOUR_US}),
                    ('B', {-30 * DAY_US}),
                    ('B', {-30 * DAY_US}),
                    ('C', {-30 * DAY_US}),
                    ('A', {-HOUR_US})
                ) events(item_id, event_time_offset_us)
                JOIN items USING (item_id)
            ) TO ? (FORMAT PARQUET)
            """,
            [str(history)],
        )
    return catalog, history, model


def test_decay_and_session_boundaries(tmp_path: Path) -> None:
    catalog, history, model = _sample(tmp_path)
    report = train_model(
        catalog_path=catalog, history_path=history, model_path=model, cutoff_us=0,
    )
    assert report.train_events == 4
    assert report.sessions == 2
    assert report.pair_rows == 2
    with duckdb.connect(str(model), read_only=True) as con:
        popularity = con.execute(
            "SELECT popularity_score FROM popularity WHERE item_id = 'B'"
        ).fetchone()[0]
        strength = dict(con.execute(
            "SELECT source_item_id, raw_strength FROM pair_scores"
        ).fetchall())
    assert popularity == pytest.approx(0.5)
    assert strength["A"] == pytest.approx(0.5)
    assert strength["B"] == pytest.approx(0.5 * 0.35)


def test_failed_training_preserves_previous_snapshot(tmp_path: Path) -> None:
    catalog, history, model = _sample(tmp_path)
    train_model(catalog_path=catalog, history_path=history, model_path=model, cutoff_us=0)
    with pytest.raises(ValueError, match="item_id"):
        train_model(
            catalog_path=tmp_path / "duplicates.parquet",
            history_path=history, model_path=model, cutoff_us=1,
        )
    with duckdb.connect(str(model), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM catalog").fetchone()[0] == 3
        assert con.execute("SELECT count(*) FROM pair_scores").fetchone()[0] == 2
        cutoff = con.execute(
            "SELECT value FROM model_metadata WHERE key = 'cutoff_us'"
        ).fetchone()[0]
        assert cutoff == "0"


def test_future_anchor_rejected_before_training(tmp_path: Path) -> None:
    catalog, history, model = _sample(tmp_path)
    requests = tmp_path / "requests.parquet"
    with duckdb.connect() as con:
        con.execute(
            "COPY (SELECT * FROM (VALUES (-1), (1)) t(anchor_view_offset_us)) TO ? (FORMAT PARQUET)",
            [str(requests)],
        )
    with pytest.raises(ValueError, match="anchor_view_offset_us"):
        train_model(
            catalog_path=catalog, history_path=history, model_path=model,
            requests_path=requests, cutoff_us=0,
        )
    assert not model.exists()
