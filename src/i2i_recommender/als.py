from __future__ import annotations

import duckdb
import numpy as np
from scipy.sparse import csr_matrix

from .config import ModelConfig


def _solve(interactions: csr_matrix, fixed: np.ndarray, reg: float) -> np.ndarray:
    width = fixed.shape[1]
    gram = fixed.T @ fixed + reg * np.eye(width)
    factors = np.empty((interactions.shape[0], width))
    for row in range(interactions.shape[0]):
        lo, hi = interactions.indptr[row : row + 2]
        selected = fixed[interactions.indices[lo:hi]]
        extra = interactions.data[lo:hi]
        lhs = gram + (selected.T * extra) @ selected
        rhs = selected.T @ (1 + extra)
        factors[row] = np.linalg.solve(lhs, rhs)
    return factors


def _item_vectors(interactions: csr_matrix, cfg: ModelConfig) -> np.ndarray:
    rng = np.random.default_rng(42)
    n_items = interactions.shape[1]
    width = min(cfg.als_factors, n_items)
    items = rng.normal(0, 0.1, size=(n_items, width))
    transposed = interactions.T.tocsr()
    for _ in range(cfg.als_iterations):
        users = _solve(interactions, items, cfg.als_regularization)
        items = _solve(transposed, users, cfg.als_regularization)
    norms = np.linalg.norm(items, axis=1, keepdims=True)
    return np.divide(items, norms, out=np.zeros_like(items), where=norms > 0)


def _nearest(vectors: np.ndarray, limit: int):
    n = len(vectors)
    k = min(n - 1, limit)
    if k < 1:
        return
    step = max(1, min(256, n // 2, (16 << 20) // (n * vectors.itemsize)))
    for start in range(0, n, step):
        scores = vectors[start : start + step] @ vectors.T
        scores.round(12, out=scores)
        sources, targets, values, ranks = [], [], [], []
        for i, row in enumerate(scores, start):
            row[i] = -np.inf
            threshold = np.partition(row, n - k)[n - k]
            above = np.flatnonzero(row > max(0.0, threshold))
            chosen = above[np.argsort(-row[above], kind="stable")]
            if threshold > 0:
                tied = np.flatnonzero(row == threshold)[: k - len(chosen)]
                chosen = np.concatenate((chosen, tied))
            sources.extend([i] * len(chosen))
            targets.extend(chosen)
            values.extend(row[chosen])
            ranks.extend(range(1, len(chosen) + 1))
        if sources:
            yield sources, targets, values, ranks


def build_als_neighbors(
    con: duckdb.DuckDBPyConnection, cfg: ModelConfig, event_weight_sql: str
) -> None:
    con.execute("""
        CREATE TABLE als_neighbors(
            source_item_id VARCHAR, target_item_id VARCHAR,
            score DOUBLE, neighbor_rank INTEGER
        )
    """)
    con.execute(f"""
        CREATE TEMP TABLE _als_interactions AS
        SELECT microcat_id, region_id, user_id, item_id,
               ln(1 + sum({event_weight_sql})) AS extra
        FROM _train_events JOIN catalog USING (item_id)
        GROUP BY microcat_id, region_id, user_id, item_id
        QUALIFY count(*) OVER (PARTITION BY microcat_id, region_id, user_id) > 1
        ORDER BY microcat_id, region_id
    """)
    segments = con.execute("""
        SELECT DISTINCT microcat_id, region_id FROM _als_interactions ORDER BY 1, 2
    """).fetchall()
    for category, region in segments:
        data = con.execute("""
            SELECT user_id, item_id, extra FROM _als_interactions
            WHERE microcat_id = ? AND region_id = ?
        """, [category, region]).fetchnumpy()
        _, users = np.unique(data["user_id"], return_inverse=True)
        ids, items = np.unique(data["item_id"], return_inverse=True)
        matrix = csr_matrix((data["extra"], (users, items)))
        vectors = _item_vectors(matrix, cfg)
        for src, dst, score, rank in _nearest(vectors, cfg.als_neighbors):
            con.register("_neighbors", {
                "source_item_id": ids[src], "target_item_id": ids[dst],
                "score": np.asarray(score), "neighbor_rank": np.asarray(rank),
            })
            try:
                con.execute("INSERT INTO als_neighbors SELECT * FROM _neighbors")
            finally:
                con.unregister("_neighbors")
    con.execute("DROP TABLE _als_interactions")
