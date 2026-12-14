import duckdb
import numpy as np
import pytest

from i2i_recommender.als import _nearest
from i2i_recommender.config import DAY_US as D, HOUR_US as H, ModelConfig
from i2i_recommender.training import train_model


def _fit(root, events, active="ABC", **settings):
    history, catalog, model = (root / f for f in ("history.parquet", "catalog.parquet", "m.duckdb"))
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE history(user_id VARCHAR, item_id VARCHAR, event_type VARCHAR,
                                 event_time_offset_us BIGINT)
        """)
        con.executemany("INSERT INTO history VALUES (?, ?, ?, ?)", events)
        con.table("history").write_parquet(str(history))
        con.execute("""
            CREATE TABLE items(item_id VARCHAR, microcat_id INTEGER,
                               region_id INTEGER, location_id INTEGER)
        """)
        con.executemany("INSERT INTO items VALUES (?, 1, ?, 1)", [
            (i, 2 if i == "R" else 1) for i in active
        ])
        con.table("items").write_parquet(str(catalog))
    report = train_model(
        catalog_path=catalog, history_path=history, model_path=model,
        cutoff_us=0, config=ModelConfig(**settings),
    )
    return report, model


def test_inactive_item_connects_session_without_using_a_slot(tmp_path):
    events = [
        ("u", "A", "view", -11 * H),
        ("u", "X", "view", -6 * H),
        ("u", "B", "view", -H),
    ]
    report, model = _fit(tmp_path, events, max_session_items=2)
    assert (report.sessions, report.pair_rows) == (1, 2)
    with duckdb.connect(str(model), read_only=True) as con:
        assert con.sql("SELECT source_item_id FROM pair_scores ORDER BY 1").fetchall() == [
            ("A",), ("B",)
        ]
    report, _ = _fit(tmp_path, events, max_pair_distance_hours=9)
    assert report.sessions == 1 and report.pair_rows == 0


def test_actions_keep_their_own_timestamps_and_lift_uses_segment(tmp_path):
    _, model = _fit(tmp_path, [
        ("u", "A", "view", -5 * H),
        ("u", "B", "view", -3 * H),
        ("u", "B", "favorite", -2 * H),
        ("u", "A", "first_text_message", -H),
        ("u", "A", "first_text_message", -H),
        ("u", "B", "first_text_message", 0),
        ("other", "C", "view", -H),
        ("other_region", "R", "view", -H),
    ], active="ABCR")
    with duckdb.connect(str(model), read_only=True) as con:
        ab, ba = con.sql("""
            SELECT pair_view_to_view, pair_view_to_favorite, pair_view_to_message,
                   pair_favorite_to_message, pair_events, pair_users, pair_lift, raw_strength
            FROM pair_scores ORDER BY source_item_id
        """).fetchall()
    assert ab[:-1] == (1, 1, 0, 0, 1, 1, 2.0)
    assert ba[:-1] == (0, 0, 1, 1, 1, 1, 2.0)
    assert ba[-1] == pytest.approx((3 * 8) ** 0.5 * 0.5 ** (1 / 6))
    assert ba[-1] > ab[-1]


def test_simultaneous_events_do_not_imply_direction(tmp_path):
    _, model = _fit(tmp_path, [
        ("u", "A", "view", -1), ("u", "B", "first_text_message", -1),
    ])
    with duckdb.connect(str(model), read_only=True) as con:
        assert con.sql("""
            SELECT sum(pair_view_to_message), count(DISTINCT raw_strength) FROM pair_scores
        """).fetchone() == (0, 1)


def test_popularity_windows_include_left_endpoint_only(tmp_path):
    events = [
        (str(i), "A", action, t)
        for action in ("view", "first_text_message")
        for i, t in enumerate((-7 * D - 1, -7 * D, -D - 1, -D, -1, 0, 1))
    ]
    _, model = _fit(tmp_path, events + events, active="AB")
    with duckdb.connect(str(model), read_only=True) as con:
        rows = con.sql("""
            SELECT views_count, views_24h, views_7d, messages_count, messages_24h, messages_7d
            FROM popularity ORDER BY item_id
        """).fetchall()
    assert rows == [(5, 2, 4, 5, 2, 4), (0, 0, 0, 0, 0, 0)]


def test_als_connects_separate_sessions_and_refreshes_atomically(tmp_path):
    events = [
        ("u", "B", "view", -3 * D), ("u", "A", "view", -2 * D),
        ("u", "R", "view", -D), ("u", "X", "view", -1),
        ("u", "C", "view", 0),
    ]
    for data in (events, list(reversed(events))):
        report, model = _fit(tmp_path, data, active="ABCR", als_quota=1, als_neighbors=1)
        assert report.pair_rows == 0
        with duckdb.connect(str(model), read_only=True) as con:
            assert con.sql("SELECT * FROM als_neighbors ORDER BY 1").fetchall() == [
                ("A", "B", 1.0, 1), ("B", "A", 1.0, 1)
            ]
    _fit(tmp_path, events, active="ABCR")
    with duckdb.connect(str(model), read_only=True) as con:
        assert ("als_neighbors",) not in con.sql("SHOW TABLES").fetchall()


def test_als_nearest_ties_are_stable_across_blocks():
    vectors = np.ones((300, 1))
    rows = [row for batch in _nearest(vectors, 2) for row in zip(*batch)]
    assert len(rows) == 600
    assert rows[:2] == [(0, 1, 1.0, 1), (0, 2, 1.0, 2)]
    assert rows[-2:] == [(299, 0, 1.0, 1), (299, 1, 1.0, 2)]


def test_als_skips_nonpositive_edges_and_sorts_by_similarity():
    vectors = np.array([[1.0, 0], [0.6, 0.8], [0.8, 0.6], [-1.0, 0]])
    rows = [row for batch in _nearest(vectors, 10) for row in zip(*batch)]
    assert rows[:2] == [(0, 2, 0.8, 1), (0, 1, 0.6, 2)]
    assert all(3 not in row[:2] for row in rows)
    assert not list(_nearest(vectors[:1], 10))
