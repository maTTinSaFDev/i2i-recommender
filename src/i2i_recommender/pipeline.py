import tempfile
from pathlib import Path
from typing import Optional

import duckdb

from .candidates import prepare_context
from .config import ModelConfig
from .data import DataPaths, infer_training_cutoff
from .split import prepare_split
from .training import train_model


def _training_cutoffs(history, cutoff, cfg):
    with duckdb.connect() as con:
        rows = con.execute("""
            SELECT DISTINCT (?::HUGEINT - 1 - event_time_offset_us::BIGINT) // ? AS slot
            FROM read_parquet(?)
            WHERE lower(event_type::VARCHAR) = 'first_text_message'
              AND event_time_offset_us::BIGINT >= ?
              AND event_time_offset_us::BIGINT < ?
            ORDER BY slot
        """, [cutoff, cfg.label_window_us, str(history),
              cutoff - cfg.training_windows * cfg.label_window_us, cutoff]).fetchall()
    return [cutoff - (slot + 1) * cfg.label_window_us for slot, in rows]


def _collect_day(history, cutoff, cfg, limit):
    from .ranker import collect_window

    with tempfile.TemporaryDirectory(prefix="i2i-day-") as folder:
        root = Path(folder)
        paths = DataPaths(root / "catalog.parquet", history, root / "requests.parquet")
        _, _, labels = prepare_split(
            history, paths.catalog, paths.requests, cutoff, cfg.label_window_us,
            observed_before=cutoff + cfg.label_window_us, training_only=True,
            max_anchor_age_us=cfg.max_anchor_age_us,
        )
        if not labels:
            return None
        index = root / "previous.duckdb"
        train_model(catalog_path=paths.catalog, history_path=history, model_path=index,
                    cutoff_us=cutoff, config=cfg)
        with duckdb.connect(str(index), read_only=True) as con:
            count = prepare_context(con, paths, cutoff, cfg, cfg.candidate_limit)
            return collect_window(con, cfg, cutoff, count, labels, limit)


def _fit_history(history, cutoff, cfg):
    from .ranker import fit_ranker

    cutoffs = _training_cutoffs(history, cutoff, cfg)
    if not cutoffs:
        raise ValueError("Нет первых сообщений для обучения CatBoost. Проверьте срез или выберите --ranker baseline.")
    remaining = cfg.max_train_groups
    windows = []
    for i, t in enumerate(cutoffs):
        if not remaining:
            break
        left = len(cutoffs) - i
        limit = (remaining + left - 1) // left
        window = _collect_day(history, t, cfg, limit)
        if window is not None:
            windows.append(window)
            remaining -= len(window.sizes)
    for i, window in enumerate(windows):
        if not remaining:
            break
        if window.examined < window.available:
            expanded = _collect_day(history, window.cutoff, cfg, len(window.sizes) + remaining)
            remaining -= len(expanded.sizes) - len(window.sizes)
            windows[i] = expanded
    with tempfile.TemporaryDirectory(prefix="i2i-ranker-") as folder:
        return fit_ranker(windows, cfg, Path(folder))


def fit_pipeline(
    *,
    catalog_path: Path,
    history_path: Path,
    model_path: Path,
    requests_path: Optional[Path] = None,
    cutoff_us: Optional[int] = None,
    config: Optional[ModelConfig] = None,
    ranker: str = "baseline",
) -> dict:
    if ranker not in {"baseline", "catboost"}:
        raise ValueError("Выберите baseline или catboost")
    cfg = config or ModelConfig()
    if requests_path is not None:
        cutoff_us = infer_training_cutoff(requests_path, cutoff_us=cutoff_us)
    if cutoff_us is None:
        raise ValueError("Укажите cutoff_us или requests_path")
    if type(cutoff_us) is not int or not -(2**63) <= cutoff_us < 2**63:
        raise ValueError("cutoff_us должен быть целым числом в диапазоне BIGINT")
    blob, stats = None, {}
    if ranker == "catboost":
        blob, stats = _fit_history(history_path, cutoff_us, cfg)
    index = train_model(
        catalog_path=catalog_path, history_path=history_path,
        model_path=model_path, cutoff_us=cutoff_us,
        config=cfg, ranker_blob=blob,
    )
    report = {**index.to_dict(), "ranker": ranker}
    if stats:
        report["catboost"] = stats
    return report
