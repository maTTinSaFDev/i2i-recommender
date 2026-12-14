import os
from pathlib import Path


_DAY = 86_400_000_000
_HOUR = 3_600_000_000
_USER_BATCHES = 16
_PAIR_BATCHES = 8

_VOTES = """
    INSERT INTO _submit_pair_votes
    WITH events AS (
        SELECT user_id, microcat_id, region_id, item_id, t, is_anchor, max(weight) AS weight
        FROM _submit_pair_recent
        SEMI JOIN (
            SELECT user_id, microcat_id, region_id
            FROM _submit_pair_recent WHERE batch = $batch AND is_anchor
        ) relevant USING (user_id, microcat_id, region_id)
        WHERE batch = $batch
        GROUP BY ALL
    ), sequenced AS (
        SELECT *, struct_pack(id := item_id, ts := t, w := weight) AS event
        FROM events
    ), around AS (
        SELECT user_id, item_id AS anchor_item_id, t, weight,
               lag(event, 3) OVER seq AS l3,
               lag(event, 2) OVER seq AS l2,
               lag(event, 1) OVER seq AS l1,
               lead(event, 1) OVER seq AS r1,
               lead(event, 2) OVER seq AS r2,
               lead(event, 3) OVER seq AS r3
        FROM sequenced
        WINDOW seq AS (PARTITION BY user_id, microcat_id, region_id ORDER BY t, item_id)
        QUALIFY is_anchor
    ), nearby AS (
        SELECT user_id, anchor_item_id, t, weight, unnest([l3, l2, l1, r1, r2, r3]) AS neighbor
        FROM around
    ), votes AS (
        SELECT anchor_item_id, neighbor.id AS item_id, user_id,
               max(neighbor.w * (1 + 0.1 * (weight - 1))
                   * IF(neighbor.ts >= t, 1.0, 0.6)
                   * pow(0.5, abs(neighbor.ts - t) / ($hour / 2)
                       + ($cutoff - greatest(neighbor.ts, t)) / $decay)) AS strength
        FROM nearby
        WHERE neighbor.id <> anchor_item_id AND abs(neighbor.ts - t) <= $hour
        GROUP BY anchor_item_id, neighbor.id, user_id
    )
    SELECT anchor_item_id, item_id, round(strength * 1024)::USMALLINT,
           (hash(anchor_item_id) % $shards)::UTINYINT
    FROM votes
"""

_TOP = """
    INSERT INTO _submit_pair_top
    WITH pairs AS (
        SELECT anchor_item_id, item_id, count(*)::INTEGER AS pair_users,
               (sum(vote) / 1024.0 * ln(1 + count(*)))::FLOAT AS pair_score
        FROM _submit_pair_votes WHERE shard = ?
        GROUP BY anchor_item_id, item_id
    )
    SELECT anchor_item_id, item_id, pair_score, pair_users,
           row_number() OVER (
               PARTITION BY anchor_item_id ORDER BY pair_score DESC, pair_users DESC, item_id
           )::INTEGER AS pair_rank
    FROM pairs QUALIFY pair_rank <= 30
"""


def build_pairs(con, path, cutoff):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        con.execute("""
            CREATE TEMP TABLE _submit_pair_recent AS
            SELECT user_id, item_id, microcat_id, region_id, event_time_offset_us AS t,
                   CASE event_type WHEN 'first_text_message' THEN 6
                       WHEN 'favorite' THEN 3 ELSE 1 END::UTINYINT AS weight,
                   (hash(user_id) % ?)::UTINYINT AS batch,
                   item_id IN (SELECT DISTINCT anchor_item_id FROM queries) AS is_anchor
            FROM history
            WHERE event_time_offset_us >= ? AND event_time_offset_us < ?
              AND event_type IN ('view', 'favorite', 'first_text_message')
              AND user_id IS NOT NULL AND item_id IS NOT NULL
              AND microcat_id IS NOT NULL AND region_id IS NOT NULL
        """, [_USER_BATCHES, cutoff - 5 * _DAY, cutoff])
        con.execute("""
            CREATE TEMP TABLE _submit_pair_votes(
                anchor_item_id INTEGER, item_id INTEGER, vote USMALLINT, shard UTINYINT
            )
        """)
        batches = con.sql("""
            SELECT DISTINCT batch FROM _submit_pair_recent WHERE is_anchor ORDER BY batch
        """).fetchall()
        for (batch,) in batches:
            con.execute(_VOTES, {
                "batch": batch, "hour": _HOUR, "cutoff": cutoff,
                "decay": 3 * _DAY, "shards": _PAIR_BATCHES,
            })
        con.execute("DROP TABLE _submit_pair_recent")
        con.execute("""
            CREATE TEMP TABLE _submit_pair_top(
                anchor_item_id INTEGER, item_id INTEGER, pair_score FLOAT,
                pair_users INTEGER, pair_rank INTEGER
            )
        """)
        for shard in range(_PAIR_BATCHES):
            con.execute(_TOP, [shard])
        con.execute("DROP TABLE _submit_pair_votes")
        con.table("_submit_pair_top").order("anchor_item_id, pair_rank").write_parquet(str(tmp))
        os.replace(tmp, path)
    finally:
        for table in ("_submit_pair_recent", "_submit_pair_votes", "_submit_pair_top"):
            con.execute(f"DROP TABLE IF EXISTS temp.{table}")
        tmp.unlink(missing_ok=True)
