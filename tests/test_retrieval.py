from contextlib import contextmanager

import duckdb
import numpy as np
import pytest

from i2i_recommender.candidates import _quotas, build_candidates, prepare_context
from i2i_recommender.config import HOUR_US, ModelConfig
from i2i_recommender.data import DataPaths
from i2i_recommender.features import FEATURES, read_features
from i2i_recommender.training import train_model


@contextmanager
def _context(tmp_path, active, actions, *, cfg=ModelConfig(), anchors=(-1,)):
    paths = DataPaths.from_data_dir(tmp_path)
    with duckdb.connect() as con:
        con.execute("CREATE TABLE items(item_id VARCHAR)")
        con.executemany("INSERT INTO items VALUES (?)", [(i,) for i in active])
        con.execute("""
            CREATE TABLE events(user_id VARCHAR, item_id VARCHAR, event_type VARCHAR,
                                event_time_offset_us BIGINT)
        """)
        con.executemany("INSERT INTO events VALUES (?,?,?,?)", [
            (user, item, kind, t * HOUR_US) for user, item, kind, t in actions
        ])
        for table, file in (("items", paths.catalog), ("events", paths.history)):
            con.sql(f"""
                SELECT *, IF(item_id = 'T', 'other', 'm') AS microcat_id,
                       'r' AS region_id, 'l' AS location_id
                FROM {table}
            """).write_parquet(str(file))
        con.execute("""
            CREATE TABLE requests(request_id VARCHAR, user_id VARCHAR,
                                  anchor_item_id VARCHAR, anchor_view_offset_us BIGINT)
        """)
        con.executemany("INSERT INTO requests VALUES (?, 'buyer', 'A', ?)", [
            (str(i), t * HOUR_US) for i, t in enumerate(anchors)
        ])
        con.table("requests").write_parquet(str(paths.requests))
    index = tmp_path / "model.duckdb"
    train_model(model_path=index, catalog_path=paths.catalog, history_path=paths.history,
                cutoff_us=0, config=cfg)
    with duckdb.connect(str(index), read_only=True) as con:
        count = prepare_context(con, paths, 0, cfg, cfg.candidate_limit)
        build_candidates(con, cfg, 0, count, cfg.candidate_limit)
        yield con


def test_favorites_and_revisits_get_slots_outside_popular_top_100(tmp_path):
    popular = [f"P{i:03}" for i in range(110)]
    events = [(item, item, "first_text_message", -48) for item in popular]
    events += [
        ("buyer", "A", "view", -1),
        ("buyer", "B", "favorite", -8),
        ("buyer", "C", "view", -17),
        ("buyer", "C", "view", -50),
        ("buyer", "D", "view", -25),
        ("buyer", "D", "view", -25),
        ("buyer", "D", "favorite", 0),
        ("buyer", "F", "first_text_message", -1000),
        ("buyer", "F", "favorite", -35),
        ("buyer", "B", "first_text_message", 1),
    ]
    with _context(tmp_path, list("ABCDF") + popular, events) as con:
        rows = con.sql("SELECT item_id, pop_rank FROM candidates ORDER BY candidate_rank").fetchall()
        assert len(rows) == 100
        assert set(dict(rows)) == {"B", "C", *popular[:98]}
        assert min(dict(rows)[item] for item in ("B", "C")) > 100
        assert con.sql("SELECT count(*) FROM pair_scores").fetchone()[0] == 0


def test_only_usable_items_consume_history_limit_and_anchor_is_not_counted_twice(tmp_path):
    events = [
        ("buyer", "A", "view", -1),
        ("buyer", "Z", "view", -9),
        ("buyer", "T", "view", -16),
        ("buyer", "X", "view", -23),
        ("buyer", "E", "view", -31),
        ("buyer", "C", "view", -40),
        ("buyer", "F", "first_text_message", -1000),
        ("u1", "C", "view", -1), ("u1", "B", "view", -2),
        ("u2", "A", "view", -1), ("u2", "D", "view", -2),
        ("u3", "E", "view", -1), ("u3", "F", "view", -2),
    ]
    cfg = ModelConfig(max_recent_items=1)
    with _context(tmp_path, list("ABCDEFTZ"), events, cfg=cfg) as con:
        direct, personal = con.sql("SELECT direct, personal FROM candidates WHERE item_id='D'").fetchone()
        assert direct > 0 and personal == 0
        assert con.sql("SELECT item_id FROM candidates WHERE personal > 0").fetchall() == [("B",)]


def test_decayed_and_session_features_use_past_events_only(tmp_path):
    events = [
        ("buyer", "B", "view", -50),
        ("buyer", "T", "view", -37),
        ("buyer", "A", "view", -24),
        ("buyer", "B", "view", -12),
        ("buyer", "B", "view", -12),
        ("buyer", "B", "favorite", -11),
        ("buyer", "X", "view", -6),
        ("buyer", "A", "view", -1),
        ("buyer", "B", "favorite", 0),
        ("buyer", "B", "first_text_message", 1),
        ("seed", "A", "view", -4),
        ("seed", "B", "view", -3),
        ("seed", "B", "favorite", -2),
        ("seed", "B", "first_text_message", -1),
    ]
    with _context(tmp_path, list("ABDT"), events, anchors=(-1, -24)) as con:
        keys, x = read_features(con, 0)
    assert np.isfinite(x).all()
    rows = {(q, i): dict(zip(FEATURES, row))
            for q, i, row in zip(keys["request_id"], keys["item_id"], x)}
    b = rows["0", "B"]
    assert b["user_views"] == b["user_view_days"] == 2
    assert b["hours_since_favorite"] == 11
    assert b["same_session"] == 1
    assert rows["1", "B"]["same_session"] == 0
    assert b["user_segment_share"] == pytest.approx(6 / 7)
    assert b["pair_view_to_message"] == b["pair_view_to_view"] == b["pair_view_to_favorite"] == 1
    assert b["views_24h"] == 2 and b["views_7d"] == 3
    assert b["messages_24h"] == b["messages_7d"] == 1
    assert b["popularity_trend"] == pytest.approx(3 / (1 + 1 / 6))
    assert b["smoothed_contact_rate"] == pytest.approx((1 + 20 * 0.25) / 22)
    cold = rows["0", "D"]
    assert cold["smoothed_contact_rate"] == pytest.approx(0.25)
    assert cold["hours_since_activity"] == cold["hours_since_favorite"] == -1
    assert cold["same_session"] == cold["pair_lift"] == 0


def test_quota_scaling_and_als_filters(tmp_path):
    assert _quotas(ModelConfig(), 100) == {
        "direct": 50, "personal": 25, "favorite": 10, "revisit": 10, "popular": 5, "als": 0,
    }
    assert sum(_quotas(ModelConfig(als_quota=10), 13).values()) == 13
    cfg = ModelConfig(candidate_limit=2, direct_quota=0, personal_quota=0, favorite_quota=0,
                      revisit_quota=0, popular_quota=1, als_quota=1, direct_weight=0)
    events = [("buyer", "A", "view", -1), ("buyer", "F", "first_text_message", -8)]
    with _context(tmp_path, list("ABCDFT"), events, cfg=cfg) as con:
        con.execute("""
            CREATE TEMP TABLE als_neighbors AS
            SELECT 'A' AS source_item_id, target_item_id, score
            FROM (VALUES ('F',0.9), ('T',0.8), ('X',0.7), ('D',0.6)) n(target_item_id, score)
        """)
        build_candidates(con, cfg, 0, 1, 2)
        assert con.sql("SELECT item_id, als_score FROM candidates ORDER BY candidate_rank").fetchall() == [
            ("B", 0), ("D", 0.6)
        ]
