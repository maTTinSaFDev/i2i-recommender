import numpy as np

from .config import HOUR_US


FEATURES = [
    "direct", "personal", "pair_users", "base_score", "candidate_rank", "pop_rank",
    "popularity_score", "popularity_users", "views_count", "favorites_count",
    "messages_count", "contact_share", "local_match", "user_views", "user_favorited",
    "hours_since_activity", "hours_since_anchor",
    "als_score", "pair_view_to_view", "pair_view_to_favorite", "pair_view_to_message",
    "pair_favorite_to_message", "pair_lift",
    "views_24h", "views_7d", "messages_24h", "messages_7d", "popularity_trend",
    "smoothed_contact_rate", "user_view_days", "hours_since_favorite", "same_session",
    "user_segment_share",
]


def read_features(con, cutoff):
    data = con.execute(
        """
        SELECT c.seq, q.request_id, c.item_id,
               c.direct, c.personal, coalesce(s.pair_users, 0) AS pair_users,
               c.base_score, c.candidate_rank, c.pop_rank,
               coalesce(p.popularity_score, 0) AS popularity_score,
               coalesce(p.popularity_users, 0) AS popularity_users,
               coalesce(p.views_count, 0) AS views_count,
               coalesce(p.favorites_count, 0) AS favorites_count,
               coalesce(p.messages_count, 0) AS messages_count,
               coalesce(p.messages_count / nullif(p.popularity_users, 0), 0) AS contact_share,
               c.local_match::INT AS local_match,
               c.user_views, c.user_favorited::INT AS user_favorited,
               coalesce(($cutoff::HUGEINT - c.last_seen) / $hour, -1) AS hours_since_activity,
               ($cutoff::HUGEINT - q.viewed_at) / $hour AS hours_since_anchor,
               c.als_score,
               coalesce(s.pair_view_to_view, 0) AS pair_view_to_view,
               coalesce(s.pair_view_to_favorite, 0) AS pair_view_to_favorite,
               coalesce(s.pair_view_to_message, 0) AS pair_view_to_message,
               coalesce(s.pair_favorite_to_message, 0) AS pair_favorite_to_message,
               coalesce(s.pair_lift, 0) AS pair_lift,
               coalesce(p.views_24h, 0) AS views_24h,
               coalesce(p.views_7d, 0) AS views_7d,
               coalesce(p.messages_24h, 0) AS messages_24h,
               coalesce(p.messages_7d, 0) AS messages_7d,
               coalesce((1 + p.views_24h) / (1 + (p.views_7d - p.views_24h) / 6), 1)
                   AS popularity_trend,
               (coalesce(p.messages_count, 0) + c.contact_prior_strength * q.segment_rate)
                   / (coalesce(p.popularity_users, 0) + c.contact_prior_strength)
                   AS smoothed_contact_rate,
               c.user_view_days,
               coalesce(($cutoff::HUGEINT - c.last_favorite) / $hour, -1) AS hours_since_favorite,
               (a.item_id IS NOT NULL)::INT AS same_session,
               q.user_segment_share
        FROM candidates c JOIN contexts q USING (seq)
        LEFT JOIN popularity p ON p.item_id = c.item_id
        LEFT JOIN pair_scores s ON s.source_item_id = q.anchor_item_id AND s.target_item_id = c.item_id
        LEFT JOIN anchor_session a ON a.seq = c.seq AND a.item_id = c.item_id
        ORDER BY c.seq, c.candidate_rank
        """,
        {"cutoff": cutoff, "hour": HOUR_US},
    ).fetchnumpy()
    matrix = np.column_stack([data[name] for name in FEATURES])
    return data, matrix.astype(np.float32, copy=False)
