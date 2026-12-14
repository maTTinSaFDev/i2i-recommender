from __future__ import annotations

import csv
import json
import os
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Dict, Optional

import duckdb

from .candidates import build_candidates, prepare_context
from .config import ModelConfig
from .data import DataPaths, check_output_paths
from .training import TrainingSummary, train_model

__all__ = ["TrainingSummary", "train_model", "predict"]
BATCH_SIZE = 2_000


def _snapshot(con: duckdb.DuckDBPyConnection):
    metadata = dict(con.execute("SELECT key, value FROM model_metadata").fetchall())
    if not {"cutoff_us", "config_json"} <= metadata.keys():
        raise ValueError("В модели отсутствует cutoff_us или config_json")
    cfg = ModelConfig(**json.loads(metadata["config_json"]))
    mode = metadata.get("ranker", "baseline")
    if mode not in {"baseline", "catboost"}:
        raise ValueError(f"Неизвестный ранжировщик в модели {mode}")
    return int(metadata["cutoff_us"]), cfg, mode


def _rank_batch(con, cfg, start, stop, top_k, candidate_limit, model, cutoff, favorite=False):
    build_candidates(con, cfg, start, stop, candidate_limit)
    if favorite:
        con.execute("""
            CREATE OR REPLACE TEMP TABLE scores AS
            SELECT seq, candidate_rank, -row_number() OVER (
                PARTITION BY seq ORDER BY coalesce(user_favorited, false) DESC,
                                          last_seen DESC NULLS LAST, candidate_rank
            ) AS score
            FROM candidates
        """)
    elif model is None:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE scores AS
            SELECT seq, candidate_rank,
                   base_score + ? * local_match::INT AS score
            FROM candidates
            """,
            [cfg.location_weight],
        )
    else:
        from .ranker import score_candidates

        score_candidates(con, model, cutoff)
    return con.execute(
        """
        WITH ranked AS (
            SELECT c.*, row_number() OVER (
                PARTITION BY seq
                ORDER BY score DESC, candidate_rank
            ) AS final_rank
            FROM candidates c JOIN scores USING (seq, candidate_rank)
        )
        SELECT b.request_id,
               string_agg(r.item_id, ' ' ORDER BY final_rank)
                   FILTER (WHERE final_rank <= ?) AS answer,
               string_agg(r.item_id, ' ' ORDER BY candidate_rank) AS pool,
               count(r.item_id) AS pool_count
        FROM contexts b LEFT JOIN ranked r USING (seq)
        WHERE b.seq > ? AND b.seq <= ?
        GROUP BY b.seq, b.request_id ORDER BY b.seq
        """,
        [top_k, start, stop],
    ).fetchall()


@contextmanager
def _csv_writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="",
        dir=path.parent, suffix=".tmp", delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            writer = csv.writer(handle)
            writer.writerow(["request_id", "item_ids"])
            yield writer
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def predict(
    *,
    model_path: Path,
    catalog_path: Path,
    history_path: Path,
    requests_path: Path,
    output_path: Path,
    top_k: int = 10,
    candidates_path: Optional[Path] = None,
    use_baseline: bool = False,
    use_favorite: bool = False,
) -> Dict[str, object]:

    if use_baseline and use_favorite:
        raise ValueError("Выберите только один способ сортировки")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k должен быть положительным целым числом")
    paths = DataPaths(
        catalog=Path(catalog_path).expanduser().resolve(),
        history=Path(history_path).expanduser().resolve(),
        requests=Path(requests_path).expanduser().resolve(),
    )
    paths.require_all()
    model = Path(model_path).expanduser().resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Не найден файл модели {model}")
    output = Path(output_path).expanduser().resolve()
    check_output_paths(paths, model, output)
    if candidates_path is not None:
        candidates_path = Path(candidates_path).expanduser().resolve()
        check_output_paths(paths, model, candidates_path)
        if candidates_path == output:
            raise ValueError("Укажите разные пути для кандидатов и ответа")

    con = duckdb.connect(str(model), read_only=True)
    try:
        cutoff, cfg, mode = _snapshot(con)
        ranker = None
        if mode == "catboost" and not (use_baseline or use_favorite):
            from .ranker import load_ranker

            ranker = load_ranker(con)
        width = cfg.candidate_limit
        count = prepare_context(con, paths, cutoff, cfg, width)
        missing = con.execute(
            "SELECT count(*) FROM contexts WHERE microcat_id IS NULL"
        ).fetchone()[0]
        full = total = returned = written = 0
        with ExitStack() as files:
            answers = files.enter_context(_csv_writer(output))
            pools = None
            if candidates_path is not None:
                pools = files.enter_context(_csv_writer(candidates_path))
            for start in range(0, count, BATCH_SIZE):
                stop = min(start + BATCH_SIZE, count)
                rows = _rank_batch(con, cfg, start, stop, top_k, width, ranker, cutoff, use_favorite)
                for request_id, answer, pool, size in rows:
                    answers.writerow([request_id, answer or ""])
                    if pools is not None:
                        pools.writerow([request_id, pool or ""])
                    full += int(size >= top_k)
                    total += size
                    returned += min(size, top_k)
                    written += 1
            if written != count:
                raise ValueError("Число строк результата не совпало с числом запросов")
        return {
            "ranker": "favorite" if use_favorite else ("baseline" if use_baseline else mode),
            "requests": count,
            "requests_with_full_top_k": full,
            "average_candidates": total / count if count else 0.0,
            "average_recommendations": returned / count if count else 0.0,
            "missing_anchor_items": missing,
            "inference_cutoff_us": cutoff,
            "top_k": top_k,
            "output_path": str(output),
        }
    finally:
        con.close()
