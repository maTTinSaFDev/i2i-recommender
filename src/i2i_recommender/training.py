from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import duckdb

from .config import DAY_US, ModelConfig
from .data import infer_training_cutoff

EVENT_WEIGHTS = {"view": 1, "favorite": 3, "first_text_message": 8}
VALID_EVENTS_SQL = str(tuple(EVENT_WEIGHTS))


def _event_weight_sql(event_column: str) -> str:
    cases = " ".join(f"WHEN '{kind}' THEN {w}" for kind, w in EVENT_WEIGHTS.items())
    return f"CASE {event_column} {cases} ELSE 0 END"


@dataclass(frozen=True)
class TrainingSummary:
    cutoff_us: int
    train_events: int
    sessions: int
    pair_rows: int
    catalog_items: int
    model_path: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return int(con.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


def _read_events(
    con: duckdb.DuckDBPyConnection,
    catalog_path: Path,
    history_path: Path,
    cutoff_us: int,
) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE catalog AS
        SELECT CAST(item_id AS VARCHAR) AS item_id,
               CAST(microcat_id AS VARCHAR) AS microcat_id,
               CAST(location_id AS VARCHAR) AS location_id,
               CAST(region_id AS VARCHAR) AS region_id
        FROM read_parquet(?)
        WHERE item_id IS NOT NULL
          AND microcat_id IS NOT NULL
          AND region_id IS NOT NULL
        """,
        [str(catalog_path)],
    )
    duplicate = con.execute(
        "SELECT item_id FROM catalog GROUP BY item_id HAVING count(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate is not None:
        raise ValueError("Повторяющийся item_id в каталоге")
    con.execute(
        f"""
        CREATE TEMP TABLE _train_events AS
        SELECT DISTINCT h.user_id, h.item_id, h.event_type, h.event_time_us
        FROM (
            SELECT CAST(user_id AS VARCHAR) AS user_id,
                   CAST(item_id AS VARCHAR) AS item_id,
                   lower(CAST(event_type AS VARCHAR)) AS event_type,
                   CAST(event_time_offset_us AS BIGINT) AS event_time_us
            FROM read_parquet(?)
            WHERE user_id IS NOT NULL AND item_id IS NOT NULL
              AND CAST(event_time_offset_us AS BIGINT) < ?
        ) h
        WHERE h.event_type IN {VALID_EVENTS_SQL}
        """,
        [str(history_path), cutoff_us],
    )


def _build_sessions(con: duckdb.DuckDBPyConnection, cfg: ModelConfig) -> None:
    con.execute(
        f"""
        CREATE TEMP TABLE _session_items AS
        WITH previous AS (
            SELECT *,
                   lag(event_time_us) OVER (
                       PARTITION BY user_id
                       ORDER BY event_time_us, item_id, event_type
                   ) AS prev_us
            FROM _train_events
        ), numbered AS (
            SELECT *,
                   sum(CASE WHEN prev_us IS NULL
                             OR event_time_us::HUGEINT - prev_us > {cfg.session_gap_us}
                            THEN 1 ELSE 0 END) OVER (
                       PARTITION BY user_id
                       ORDER BY event_time_us, item_id, event_type
                       ROWS UNBOUNDED PRECEDING
                   ) AS session_id
            FROM previous
        ), grouped AS (
            SELECT user_id, session_id, item_id,
                   max(event_time_us) AS last_time_us,
                   min(event_time_us) FILTER (WHERE event_type = 'view') AS view_us,
                   min(event_time_us) FILTER (WHERE event_type = 'favorite') AS favorite_us,
                   min(event_time_us) FILTER (WHERE event_type = 'first_text_message') AS first_text_message_us
            FROM numbered
            SEMI JOIN catalog USING (item_id)
            GROUP BY user_id, session_id, item_id
        ), recent AS (
            SELECT *, row_number() OVER (
                PARTITION BY user_id, session_id
                ORDER BY last_time_us DESC, item_id
            ) AS item_rank
            FROM grouped
            QUALIFY item_rank <= {cfg.max_session_items}
        )
        SELECT r.*, c.microcat_id, c.region_id
        FROM recent r
        JOIN catalog c USING (item_id)
        """
    )


def _build_pairs(con: duckdb.DuckDBPyConnection, cfg: ModelConfig) -> None:
    con.execute(f"""
        CREATE TEMP MACRO _strength(delta, weights) AS
            CASE WHEN abs(delta) <= {cfg.max_pair_distance_us}
                 THEN sqrt(weights) * pow(0.5, abs(delta) / {cfg.pair_half_life_us})
                      * CASE WHEN delta >= 0 THEN 1.0 ELSE 0.35 END
            END
    """)
    strengths = ", ".join(
        f"_strength(t.{target}_us::HUGEINT - s.{source}_us, {a*b})"
        for source, a in EVENT_WEIGHTS.items()
        for target, b in EVENT_WEIGHTS.items()
    )
    distance = cfg.max_pair_distance_us
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pair_scores AS
        WITH support AS (
            SELECT item_id, microcat_id, region_id, count(DISTINCT user_id) AS users
            FROM _session_items
            GROUP BY item_id, microcat_id, region_id
        ), audience AS (
            SELECT microcat_id, region_id, count(DISTINCT user_id) AS users
            FROM _session_items
            GROUP BY microcat_id, region_id
        ), transitions AS (
            SELECT s.item_id AS source_item_id, t.item_id AS target_item_id, s.user_id,
                   greatest({strengths}) AS strength,
                   t.view_us::HUGEINT - s.view_us AS vv,
                   t.favorite_us::HUGEINT - s.view_us AS vf,
                   t.first_text_message_us::HUGEINT - s.view_us AS vm,
                   t.first_text_message_us::HUGEINT - s.favorite_us AS fm
            FROM _session_items s
            JOIN _session_items t
              ON s.user_id = t.user_id
             AND s.session_id = t.session_id
             AND s.microcat_id = t.microcat_id
             AND s.region_id = t.region_id
             AND s.item_id <> t.item_id
        ), pairs AS (
            SELECT source_item_id, target_item_id,
                   sum(strength ORDER BY strength) AS raw_strength,
                   count(*) AS pair_events,
                   count(DISTINCT user_id) AS pair_users,
                   count(*) FILTER (WHERE vv BETWEEN 1 AND {distance}) AS pair_view_to_view,
                   count(*) FILTER (WHERE vf BETWEEN 1 AND {distance}) AS pair_view_to_favorite,
                   count(*) FILTER (WHERE vm BETWEEN 1 AND {distance}) AS pair_view_to_message,
                   count(*) FILTER (WHERE fm BETWEEN 1 AND {distance}) AS pair_favorite_to_message
            FROM transitions
            WHERE strength IS NOT NULL
            GROUP BY source_item_id, target_item_id
            HAVING count(DISTINCT user_id) >= {cfg.min_pair_users}
        ), scored AS (
            SELECT p.*,
                   p.pair_users::DOUBLE * g.users / (a.users::DOUBLE * b.users) AS pair_lift,
                   ln(1.0 + p.raw_strength) * ln(2.0 + p.pair_users)
                   / sqrt((10.0 + a.users) * (10.0 + b.users)) AS score
            FROM pairs p
            JOIN support a ON a.item_id = p.source_item_id
            JOIN support b ON b.item_id = p.target_item_id
            JOIN audience g ON g.microcat_id = a.microcat_id AND g.region_id = a.region_id
        )
        SELECT *, row_number() OVER (
            PARTITION BY source_item_id
            ORDER BY score DESC, pair_users DESC, target_item_id
        ) AS neighbor_rank
        FROM scored
        QUALIFY neighbor_rank <= {cfg.max_neighbors_per_item}
        """
    )


def _build_popularity(
    con: duckdb.DuckDBPyConnection,
    cfg: ModelConfig,
    cutoff_us: int,
) -> None:
    weight = _event_weight_sql("event_type")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE popularity AS
        WITH active AS (
            SELECT *, ?::HUGEINT - event_time_us AS age_us
            FROM _train_events SEMI JOIN catalog USING (item_id)
        ), stats AS (
            SELECT item_id,
                   sum({weight} * pow(0.5, age_us / {cfg.popularity_half_life_us})
                       ORDER BY age_us, event_type
                   ) AS popularity_score,
                   count(DISTINCT user_id) AS popularity_users,
                   count(*) FILTER (WHERE event_type = 'view') AS views_count,
                   count(*) FILTER (WHERE event_type = 'favorite') AS favorites_count,
                   count(DISTINCT user_id) FILTER (
                       WHERE event_type = 'first_text_message'
                   ) AS messages_count,
                   count(*) FILTER (WHERE event_type = 'view' AND age_us <= {DAY_US}) AS views_24h,
                   count(*) FILTER (WHERE event_type = 'view' AND age_us <= {7 * DAY_US}) AS views_7d,
                   count(DISTINCT user_id) FILTER (
                       WHERE event_type = 'first_text_message' AND age_us <= {DAY_US}
                   ) AS messages_24h,
                   count(DISTINCT user_id) FILTER (
                       WHERE event_type = 'first_text_message' AND age_us <= {7 * DAY_US}
                   ) AS messages_7d
            FROM active
            GROUP BY item_id
        ), full_catalog AS (
            SELECT c.*,
                   coalesce(s.popularity_score, 0.0) AS popularity_score,
                   coalesce(s.popularity_users, 0) AS popularity_users,
                   coalesce(s.views_count, 0) AS views_count,
                   coalesce(s.favorites_count, 0) AS favorites_count,
                   coalesce(s.messages_count, 0) AS messages_count,
                   coalesce(s.views_24h, 0) AS views_24h,
                   coalesce(s.views_7d, 0) AS views_7d,
                   coalesce(s.messages_24h, 0) AS messages_24h,
                   coalesce(s.messages_7d, 0) AS messages_7d
            FROM catalog c
            LEFT JOIN stats s USING (item_id)
        )
        SELECT *, row_number() OVER (
            PARTITION BY microcat_id, region_id
            ORDER BY popularity_score DESC, popularity_users DESC, item_id
        ) AS popularity_rank
        FROM full_catalog
        """,
        [cutoff_us],
    )


def train_model(
    *,
    catalog_path: Path,
    history_path: Path,
    model_path: Path,
    requests_path: Optional[Path] = None,
    cutoff_us: Optional[int] = None,
    config: Optional[ModelConfig] = None,
    ranker_blob: Optional[bytes] = None,
) -> TrainingSummary:
    cfg = config or ModelConfig()
    catalog_path = Path(catalog_path).expanduser().resolve()
    history_path = Path(history_path).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    if not catalog_path.is_file() or not history_path.is_file():
        raise FileNotFoundError("Для обучения нужны catalog.parquet и history.parquet")
    if cutoff_us is not None and (type(cutoff_us) is not int or not -(2**63) <= cutoff_us < 2**63):
        raise ValueError("cutoff_us должен быть целым числом в диапазоне BIGINT")
    if requests_path is not None:
        cutoff_us = infer_training_cutoff(Path(requests_path), cutoff_us=cutoff_us)
    elif cutoff_us is None:
        raise ValueError("Укажите cutoff_us или requests_path")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(model_path))
    try:
        con.execute("BEGIN TRANSACTION")
        _read_events(con, catalog_path, history_path, cutoff_us)
        train_events = _count(con, "_train_events")
        _build_popularity(con, cfg, cutoff_us)
        con.execute("DROP TABLE IF EXISTS als_neighbors")
        if cfg.als_quota:
            from .als import build_als_neighbors

            build_als_neighbors(con, cfg, _event_weight_sql("event_type"))
        _build_sessions(con, cfg)
        con.execute("DROP TABLE _train_events")
        sessions = con.execute(
            "SELECT count(*) FROM _session_items WHERE item_rank = 1"
        ).fetchone()[0]
        _build_pairs(con, cfg)
        con.execute(
            """
            CREATE OR REPLACE TABLE model_metadata(
                key VARCHAR PRIMARY KEY,
                value VARCHAR NOT NULL
            )
            """
        )
        con.execute("DROP TABLE IF EXISTS catboost_model")
        if ranker_blob is not None:
            con.execute("CREATE TABLE catboost_model (cbm BLOB NOT NULL)")
            con.execute("INSERT INTO catboost_model VALUES (?)", [ranker_blob])
        metadata = [
            ("model_version", "4"),
            ("ranker", "catboost" if ranker_blob is not None else "baseline"),
            ("cutoff_us", str(cutoff_us)),
            ("config_json", json.dumps(cfg.to_dict(), sort_keys=True)),
            ("catalog_path", str(catalog_path)),
            ("history_path", str(history_path)),
        ]
        con.executemany("INSERT INTO model_metadata VALUES (?, ?)", metadata)
        summary = TrainingSummary(
            cutoff_us=cutoff_us,
            train_events=train_events,
            sessions=sessions,
            pair_rows=_count(con, "pair_scores"),
            catalog_items=_count(con, "catalog"),
            model_path=str(model_path),
        )
        con.execute("COMMIT")
        return summary
    finally:
        con.close()
