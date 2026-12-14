from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import duckdb

from .config import DAY_US, HOUR_US


def prepare_split(
    history_path: Path,
    snapshot: Path,
    requests: Path,
    cutoff_us: Optional[int],
    window_us: int,
    *,
    observed_before: Optional[int] = None,
    training_limit: Optional[int] = None,
    training_only: bool = False,
    max_anchor_age_us: Optional[int] = None,
    diagnostics: Optional[dict] = None,
    collect_segments: Optional[Callable] = None,
) -> Tuple[int, int, Dict[str, List[str]]]:
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TEMP TABLE events AS
            SELECT CAST(user_id AS VARCHAR) AS user_id,
                   CAST(item_id AS VARCHAR) AS item_id,
                   lower(CAST(event_type AS VARCHAR)) AS kind,
                   CAST(event_time_offset_us AS BIGINT) AS t,
                   CAST(microcat_id AS VARCHAR) AS microcat_id,
                   CAST(region_id AS VARCHAR) AS region_id,
                   CAST(location_id AS VARCHAR) AS location_id
            FROM read_parquet(?)
            WHERE user_id IS NOT NULL AND item_id IS NOT NULL
              AND event_time_offset_us IS NOT NULL
              AND (? IS NULL OR CAST(event_time_offset_us AS BIGINT) < ?)
              AND lower(CAST(event_type AS VARCHAR)) IN
                  ('view', 'favorite', 'first_text_message')
            """,
            [str(history_path), observed_before, observed_before],
        )
        last_time = con.execute("SELECT max(t) FROM events").fetchone()[0]
        if last_time is None:
            raise ValueError("В history.parquet нет подходящих событий")
        observed_end = last_time + 1
        if cutoff_us is None:
            cutoff_us = observed_end - window_us

        con.execute(
            """
            CREATE TEMP TABLE snapshot AS
            SELECT item_id, microcat_id, location_id, region_id
            FROM events
            WHERE t < ?
              AND microcat_id IS NOT NULL AND region_id IS NOT NULL
            QUALIFY row_number() OVER (
                PARTITION BY item_id
                ORDER BY t DESC, microcat_id, region_id, location_id
            ) = 1
            """,
            [cutoff_us],
        )
        con.execute(
            """
            CREATE TEMP TABLE queries AS
            SELECT 'val_' || user_id AS request_id,
                   user_id,
                   item_id AS anchor_item_id,
                   t AS anchor_view_offset_us
            FROM events JOIN snapshot USING (item_id)
            WHERE kind = 'view' AND t < ?
              AND (? IS NULL OR t >= ?::HUGEINT - ?)
            QUALIFY row_number() OVER (
                PARTITION BY user_id ORDER BY t DESC, item_id
            ) = 1
            ORDER BY request_id
            """,
            [cutoff_us, max_anchor_age_us, cutoff_us, max_anchor_age_us],
        )
        con.execute(
            """
            CREATE TEMP TABLE contacts AS
            WITH first_contacts AS (
                SELECT user_id, item_id
                FROM events
                WHERE kind = 'first_text_message' AND t < ?
                GROUP BY user_id, item_id
                HAVING min(t) >= ?
            )
            SELECT q.request_id, f.item_id,
                   CASE WHEN f.item_id = q.anchor_item_id THEN 'anchor'
                        WHEN c.item_id IS NULL THEN 'missing_snapshot'
                        WHEN a.microcat_id <> c.microcat_id OR a.region_id <> c.region_id
                            THEN 'other_segment'
                        ELSE 'eligible' END AS status
            FROM queries q JOIN first_contacts f USING (user_id)
            JOIN snapshot a ON a.item_id = q.anchor_item_id
            LEFT JOIN snapshot c ON c.item_id = f.item_id
            """,
            [cutoff_us + window_us, cutoff_us],
        )
        con.execute("""
            CREATE TEMP VIEW eligible AS
            SELECT request_id, item_id FROM contacts WHERE status='eligible'
        """)
        if training_only or training_limit is not None:
            con.execute(
                """
                CREATE TEMP TABLE selected AS
                SELECT q.* FROM queries q SEMI JOIN eligible USING (request_id)
                ORDER BY hash(request_id), request_id LIMIT ?
                """,
                [training_limit],
            )
        else:
            con.execute("CREATE TEMP VIEW selected AS SELECT * FROM queries")
        if diagnostics is not None:
            counts = dict(con.execute("SELECT status, count(*) FROM contacts GROUP BY status").fetchall())
            age = con.execute("""
                SELECT count(*), count(*) FILTER (WHERE age > ?), avg(age) / ?, max(age) / ?
                FROM (SELECT ?::HUGEINT - anchor_view_offset_us AS age FROM queries)
            """, [DAY_US, HOUR_US, HOUR_US, cutoff_us]).fetchone()
            diagnostics.update({
                "first_contacts_for_queries": sum(counts.values()),
                "eligible_contacts": counts.get("eligible", 0),
                "excluded_missing_snapshot": counts.get("missing_snapshot", 0),
                "excluded_other_segment": counts.get("other_segment", 0),
                "excluded_anchor": counts.get("anchor", 0),
                "anchor_count": age[0], "anchors_older_than_24h": age[1],
                "mean_anchor_age_hours": age[2], "max_anchor_age_hours": age[3],
            })
        if collect_segments is not None:
            collect_segments(con, cutoff_us)
        rows = con.execute(
            """
            SELECT q.request_id,
                   list(e.item_id ORDER BY e.item_id) FILTER (WHERE e.item_id IS NOT NULL)
            FROM selected q LEFT JOIN eligible e USING (request_id)
            GROUP BY q.request_id
            ORDER BY q.request_id
            """
        ).fetchall()
        if not rows and training_limit is None and not training_only:
            raise ValueError("До выбранного среза нет подходящих просмотров")
        con.table("snapshot").write_parquet(str(snapshot))
        order = "hash(request_id), request_id" if training_only else "request_id"
        selected = con.table("selected").order(order)
        selected.write_parquet(str(requests))
        labels = {key: items or [] for key, items in rows}
        return cutoff_us, observed_end, labels
