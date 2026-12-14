from .config import DAY_US, ModelConfig
from .data import DataPaths


def prepare_context(con, paths: DataPaths, cutoff: int, cfg: ModelConfig, width: int):
    count = _load_requests(con, paths.requests, cutoff)
    _prepare_profiles(con, paths.history, cutoff, cfg)
    _prepare_catalog(con, paths.catalog, max(width, cfg.fallback_items_per_group))
    return count


def _load_requests(con, requests_path, cutoff):
    con.execute(
        """
        CREATE TEMP TABLE requests_batch AS
        SELECT row_number() OVER () AS seq,
               request_id::VARCHAR AS request_id,
               user_id::VARCHAR AS user_id,
               anchor_item_id::VARCHAR AS anchor_item_id,
               anchor_view_offset_us::BIGINT AS viewed_at
        FROM read_parquet(?)
        """,
        [str(requests_path)],
    )
    count, distinct_ids, invalid, latest = con.execute(
        """
        SELECT count(*), count(DISTINCT request_id),
               count(*) FILTER (WHERE trim(request_id) = ''
                  OR user_id IS NULL OR trim(user_id) = ''
                  OR anchor_item_id IS NULL OR trim(anchor_item_id) = ''
                  OR viewed_at IS NULL),
               max(viewed_at)
        FROM requests_batch
        """
    ).fetchone()
    if count != distinct_ids or invalid:
        raise ValueError("Проверьте поля и уникальность request_id")
    if latest is not None and latest > cutoff:
        raise ValueError("Просмотр опоры позже cutoff_us модели")
    return count


def _prepare_profiles(con, history_path, cutoff, cfg):
    recent_start = cutoff - cfg.recent_history_us
    con.execute(
        """
        CREATE TEMP TABLE profile_events AS
        WITH events AS (
            SELECT user_id::VARCHAR AS user_id, item_id::VARCHAR AS item_id,
                   microcat_id::VARCHAR AS microcat_id, region_id::VARCHAR AS region_id,
                   event_time_offset_us::BIGINT AS t,
                   CASE lower(event_type::VARCHAR)
                       WHEN 'first_text_message' THEN 3
                       WHEN 'favorite' THEN 2
                       WHEN 'view' THEN 1 END AS weight
            FROM read_parquet(?)
            WHERE event_time_offset_us::BIGINT < ?
              AND item_id IS NOT NULL
              AND user_id::VARCHAR IN (SELECT user_id FROM requests_batch)
        )
        SELECT DISTINCT * FROM events
        WHERE weight = 3 OR (weight IS NOT NULL AND t >= ?)
        """,
        [str(history_path), cutoff, recent_start],
    )
    con.execute(
        """
        CREATE TEMP TABLE profiles AS
        WITH items AS (
            SELECT user_id, item_id,
                   bool_or(weight = 3) AS contacted,
                   count(DISTINCT t) FILTER (WHERE weight = 1) AS user_views,
                   count(DISTINCT ($cutoff::HUGEINT - 1 - t) // $day)
                       FILTER (WHERE weight = 1) AS user_view_days,
                   bool_or(weight = 2) AS user_favorited,
                   max(t) FILTER (WHERE weight = 2) AS last_favorite,
                   max(t) AS last_seen,
                   arg_max(weight, (t, weight)) AS last_weight
            FROM profile_events GROUP BY user_id, item_id
        )
        SELECT *, CASE WHEN last_seen >= $start_us THEN
               last_weight * power(0.5, ($cutoff::HUGEINT - last_seen) / $half_life)
               END AS interest
        FROM items
        """,
        {"cutoff": cutoff, "day": DAY_US, "start_us": recent_start, "half_life": cfg.recent_half_life_us},
    )
    con.execute("CREATE TEMP TABLE contacted AS SELECT user_id, item_id FROM profiles WHERE contacted")
    con.execute("CREATE TEMP VIEW recent AS SELECT * FROM profiles WHERE interest IS NOT NULL")
    con.execute(
        """
        CREATE TEMP TABLE segment_shares AS
        SELECT user_id, microcat_id, region_id,
               count(*) / sum(count(*)) OVER (PARTITION BY user_id) AS user_segment_share
        FROM profile_events WHERE t >= ?
        GROUP BY user_id, microcat_id, region_id
        """,
        [recent_start],
    )
    con.execute(
        """
        CREATE TEMP TABLE anchor_session AS
        WITH ordered AS (
            SELECT user_id, item_id, t, lag(t) OVER (PARTITION BY user_id ORDER BY t) AS prev
            FROM profile_events WHERE t >= $start_us
        ), numbered AS (
            SELECT user_id, item_id, t,
                   sum(CASE WHEN t::HUGEINT - prev > $gap THEN 1 ELSE 0 END)
                       OVER (PARTITION BY user_id ORDER BY t) AS session_id
            FROM ordered
        ), bounds AS (
            SELECT user_id, item_id, min(t) OVER w AS first_t, max(t) OVER w AS last_t
            FROM numbered WINDOW w AS (PARTITION BY user_id, session_id)
        )
        SELECT DISTINCT q.seq, s.item_id
        FROM bounds s JOIN requests_batch q USING (user_id)
        WHERE q.viewed_at >= $start_us
          AND q.viewed_at BETWEEN s.first_t::HUGEINT - $gap AND s.last_t::HUGEINT + $gap
        """,
        {"start_us": recent_start, "gap": cfg.session_gap_us},
    )
    con.execute("DROP TABLE profile_events")


def _prepare_catalog(con, catalog_path, pool_size):
    con.execute(
        """
        CREATE TEMP TABLE active_items AS
        WITH current_items AS (
            SELECT item_id::VARCHAR AS item_id, microcat_id::VARCHAR AS microcat_id,
                   region_id::VARCHAR AS region_id, location_id::VARCHAR AS location_id
            FROM read_parquet(?)
        )
        SELECT c.*,
               row_number() OVER (
                   PARTITION BY c.microcat_id, c.region_id
                   ORDER BY coalesce(p.popularity_score, 0) DESC,
                            coalesce(p.popularity_users, 0) DESC, c.item_id
               ) AS pop_rank,
               coalesce(sum(p.messages_count) OVER seg /
                        nullif(sum(p.popularity_users) OVER seg, 0), 0) AS segment_rate
        FROM current_items c LEFT JOIN popularity p USING (item_id)
        WINDOW seg AS (PARTITION BY c.microcat_id, c.region_id)
        """,
        [str(catalog_path)],
    )
    invalid = con.execute(
        """
        SELECT count(*) <> count(DISTINCT item_id)
            OR count(*) FILTER (WHERE microcat_id IS NULL OR region_id IS NULL
                OR regexp_matches(item_id, '[[:space:]]|^$')) > 0
        FROM active_items
        """
    ).fetchone()[0]
    if invalid:
        raise ValueError("Проверьте уникальность item_id и поля активного каталога")
    con.execute(
        """
        CREATE TEMP TABLE contexts AS
        WITH blocked AS (
            SELECT user_id, microcat_id, region_id, count(*) AS n
            FROM contacted JOIN active_items USING (item_id)
            GROUP BY user_id, microcat_id, region_id
        )
        SELECT r.*, c.microcat_id, c.region_id, c.location_id, c.segment_rate,
               coalesce(s.user_segment_share, 0) AS user_segment_share,
               ? + 1 + coalesce(b.n, 0) AS depth
        FROM requests_batch r
        LEFT JOIN active_items c ON c.item_id = r.anchor_item_id
        LEFT JOIN blocked b ON b.user_id = r.user_id
            AND b.microcat_id = c.microcat_id AND b.region_id = c.region_id
        LEFT JOIN segment_shares s ON s.user_id = r.user_id
            AND s.microcat_id = c.microcat_id AND s.region_id = c.region_id
        """,
        [pool_size],
    )
    con.execute(
        """
        CREATE TEMP TABLE popular AS
        SELECT a.* FROM active_items a
        JOIN (SELECT microcat_id, region_id, max(depth) AS max_depth
              FROM contexts GROUP BY microcat_id, region_id)
        USING (microcat_id, region_id)
        WHERE pop_rank <= max_depth
        """
    )


def _quotas(cfg, limit):
    slots = {
        "direct": cfg.direct_quota,
        "personal": cfg.personal_quota,
        "favorite": cfg.favorite_quota,
        "revisit": cfg.revisit_quota,
        "popular": cfg.popular_quota,
        "als": cfg.als_quota,
    }
    total = sum(slots.values())
    if total <= limit:
        return slots
    scaled = {k: n * limit // total for k, n in slots.items()}
    order = sorted(slots, key=lambda k: slots[k] * limit % total, reverse=True)
    for k in order[:limit - sum(scaled.values())]:
        scaled[k] += 1
    return scaled


_ALS_SOURCE = """
    UNION ALL
    SELECT b.seq, p.target_item_id, 'als', p.score, 0
    FROM batch b JOIN als_neighbors p ON p.source_item_id = b.anchor_item_id
"""


def build_candidates(con, cfg, start, stop, candidate_limit):
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE candidates AS
        WITH batch AS (
            SELECT * FROM contexts WHERE seq > $first_row AND seq <= $last_row
        ), history AS (
            SELECT b.seq, b.anchor_item_id, b.microcat_id, b.region_id, r.*
            FROM batch b JOIN recent r USING (user_id)
            JOIN active_items a ON a.item_id = r.item_id
                AND a.microcat_id = b.microcat_id AND a.region_id = b.region_id
            WHERE r.item_id <> b.anchor_item_id
        ), neighbors AS (
            SELECT h.seq, p.target_item_id AS item_id, h.interest,
                   p.score + 1 / log2(p.neighbor_rank + 2) AS similarity,
                   dense_rank() OVER (
                       PARTITION BY h.seq ORDER BY h.last_seen DESC, h.item_id
                   ) AS pos
            FROM history h
            JOIN pair_scores p ON p.source_item_id = h.item_id
            JOIN active_items a ON a.item_id = p.target_item_id
                AND a.microcat_id = h.microcat_id AND a.region_id = h.region_id
            ANTI JOIN contacted m ON m.user_id = h.user_id AND m.item_id = p.target_item_id
            WHERE p.neighbor_rank <= $neighbor_limit AND p.target_item_id <> h.anchor_item_id
            QUALIFY pos <= $history_limit
        ), sources AS (
            SELECT b.seq, p.target_item_id AS item_id, 'direct' AS origin,
                   p.score + 1 / log2(p.neighbor_rank + 2) AS strength, 0 AS recency
            FROM batch b JOIN pair_scores p ON p.source_item_id = b.anchor_item_id
            UNION ALL
            SELECT seq, item_id, 'personal',
                   sum(similarity * interest / sqrt(pos) ORDER BY pos), 0
            FROM neighbors GROUP BY seq, item_id
            UNION ALL
            SELECT seq, item_id, 'favorite', 0, last_favorite
            FROM history WHERE user_favorited
            UNION ALL
            SELECT seq, item_id, 'revisit', user_views, last_seen
            FROM history WHERE user_views >= 2
            UNION ALL
            SELECT b.seq, p.item_id, 'popular', -p.pop_rank, 0
            FROM batch b JOIN popular p USING (microcat_id, region_id)
            WHERE p.pop_rank <= b.depth
            {_ALS_SOURCE if cfg.als_quota else ""}
        ), eligible AS (
            SELECT x.*, c.pop_rank, coalesce(c.location_id = b.location_id, false) AS local_match,
                   row_number() OVER (
                       PARTITION BY x.seq, x.origin ORDER BY x.strength DESC, x.recency DESC, x.item_id
                   ) <= CASE x.origin
                       WHEN 'direct' THEN $direct
                       WHEN 'personal' THEN $personal
                       WHEN 'favorite' THEN $favorite
                       WHEN 'revisit' THEN $revisit
                       WHEN 'popular' THEN $popular
                       WHEN 'als' THEN $als
                   END AS reserved
            FROM sources x JOIN batch b USING (seq)
            JOIN active_items c ON c.item_id = x.item_id
                AND c.microcat_id = b.microcat_id AND c.region_id = b.region_id
            ANTI JOIN contacted m ON m.user_id = b.user_id AND m.item_id = x.item_id
            WHERE x.item_id <> b.anchor_item_id
        ), combined AS (
            SELECT seq, item_id, pop_rank, local_match, bool_or(reserved) AS reserved,
                   coalesce(max(strength) FILTER (WHERE origin = 'direct'), 0) AS direct,
                   coalesce(max(strength) FILTER (WHERE origin = 'personal'), 0) AS personal,
                   coalesce(max(strength) FILTER (WHERE origin = 'als'), 0) AS als_score
            FROM eligible GROUP BY seq, item_id, pop_rank, local_match
        ), selected AS (
            SELECT *, $direct_weight * (direct + als_score) + $history_weight * personal
                      + $popularity_weight / log2(pop_rank + 2) AS base_score
            FROM combined
            QUALIFY row_number() OVER (
                PARTITION BY seq ORDER BY reserved DESC, base_score DESC, direct DESC, pop_rank, item_id
            ) <= $pool_size
        )
        SELECT c.* EXCLUDE (reserved),
               coalesce(r.user_favorited, false) AS user_favorited,
               coalesce(r.user_views, 0) AS user_views,
               coalesce(r.user_view_days, 0) AS user_view_days,
               r.last_seen, r.last_favorite, $prior AS contact_prior_strength,
               row_number() OVER (
                   PARTITION BY c.seq ORDER BY c.base_score DESC, c.direct DESC, c.pop_rank, c.item_id
               ) AS candidate_rank
        FROM selected c JOIN batch b USING (seq)
        LEFT JOIN recent r ON r.user_id = b.user_id AND r.item_id = c.item_id
        """,
        {
            **_quotas(cfg, candidate_limit),
            "first_row": start,
            "last_row": stop,
            "neighbor_limit": cfg.max_personal_neighbors,
            "history_limit": cfg.max_recent_items,
            "direct_weight": cfg.direct_weight,
            "history_weight": cfg.history_weight,
            "popularity_weight": cfg.popularity_weight,
            "prior": cfg.contact_prior_strength,
            "pool_size": candidate_limit,
        },
    )
