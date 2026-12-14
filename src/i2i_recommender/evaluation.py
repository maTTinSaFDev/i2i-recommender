from __future__ import annotations

import csv
import filecmp
import tempfile
from itertools import zip_longest
from pathlib import Path
from statistics import fmean
from typing import Optional, Sequence

from .config import DAY_US, ModelConfig
from .metrics import RankingTotals
from .pipeline import fit_pipeline
from .recommender import predict
from .split import prepare_split as _prepare_split


ALL = "metrics_all_requests"
POSITIVE = "metrics_requests_with_relevant"
SEGMENTS = (
    "anchor_age_le_24h", "anchor_age_gt_24h",
    "buyer_new", "buyer_returning",
    "catalog_le_100", "catalog_gt_100",
    "target_seen", "target_unseen",
)


def _collect_segments(con, cutoff_us: int, recent_history_us: int) -> dict:
    rows = con.execute(
        """
        WITH sizes AS (
            SELECT microcat_id, region_id, count(*) AS n
            FROM snapshot GROUP BY microcat_id, region_id
        ), history AS (
            SELECT q.request_id,
                   bool_or(e.t < q.anchor_view_offset_us) AS prior_activity,
                   list(DISTINCT target.item_id) FILTER (
                       WHERE target.item_id IS NOT NULL AND e.t >= ?
                   ) AS seen_targets
            FROM selected q JOIN events e USING (user_id)
            LEFT JOIN eligible target ON target.request_id = q.request_id
                                     AND target.item_id = e.item_id
            WHERE e.t < ?
            GROUP BY q.request_id
        )
        SELECT q.request_id, q.anchor_view_offset_us < ?, h.prior_activity,
               sizes.n > 100, h.seen_targets
        FROM selected q JOIN history h USING (request_id)
        JOIN snapshot a ON a.item_id = q.anchor_item_id
        JOIN sizes USING (microcat_id, region_id)
        """,
        [cutoff_us - recent_history_us, cutoff_us, cutoff_us - DAY_US],
    )
    result = {}
    while batch := rows.fetchmany(8192):
        for key, old, returning, large, seen in batch:
            result[key] = (
                "anchor_age_gt_24h" if old else "anchor_age_le_24h",
                "buyer_returning" if returning else "buyer_new",
                "catalog_gt_100" if large else "catalog_le_100",
                seen,
            )
    return result


def _score_files(
    predictions: Path, candidates: Path, labels: dict[str, list[str]],
    segments: Optional[dict] = None,
) -> dict:
    totals = RankingTotals(detailed=True)
    by_segment = {name: RankingTotals(detailed=True) for name in SEGMENTS}
    full_lists = candidate_count = 0
    with predictions.open(encoding="utf-8", newline="") as ranked_file, candidates.open(
        encoding="utf-8", newline=""
    ) as candidate_file:
        final_rows = csv.DictReader(ranked_file)
        pool_rows = csv.DictReader(candidate_file)
        for final, pool in zip_longest(final_rows, pool_rows):
            if final is None or pool is None:
                raise ValueError("Длины выдачи и списка кандидатов не совпадают")
            key = final["request_id"]
            if key != pool["request_id"]:
                raise ValueError("Запросы в выдаче и списке кандидатов не совпадают")
            if key not in labels:
                raise ValueError(f"Лишний или повторный запрос {key!r}")
            ranking = final["item_ids"].split()
            selected = pool["item_ids"].split()
            relevant = labels.pop(key)
            scores = totals.add(ranking, selected, relevant)
            full_lists += int(len(ranking) >= 10)
            candidate_count += min(100, len(selected))

            if segments is not None:
                age, buyer, size, seen = segments[key]
                for segment in (age, buyer, size):
                    by_segment[segment].add_scores(scores)
                if seen and len(seen) < len(relevant):
                    by_segment["target_seen"].add(ranking, selected, seen)
                    by_segment["target_unseen"].add(ranking, selected, set(relevant).difference(seen))
                elif relevant:
                    by_segment["target_seen" if seen else "target_unseen"].add_scores(scores)

    if labels:
        raise ValueError(f"В выдаче пропущено запросов — {len(labels)}")
    if not totals.requests:
        raise ValueError("Нет запросов для оценки")
    report = {
        ALL: totals.summary(),
        POSITIVE: totals.summary(positive_only=True),
        "coverage_at_10": full_lists / totals.requests,
        "average_candidate_count_at_100": candidate_count / totals.requests,
    }
    if segments is not None:
        report["segments"] = {
            key: {**group.summary(positive_only=True), "total_requests": group.requests}
            for key, group in by_segment.items()
        }
    return report


def evaluate_temporal(
    *,
    catalog_path: Path,
    history_path: Path,
    model_path: Path,
    cutoff_us: Optional[int] = None,
    config: Optional[ModelConfig] = None,
    ranker: str = "baseline",
) -> dict:
    cfg = config or ModelConfig()
    history_path = Path(history_path).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    if not history_path.is_file():
        raise FileNotFoundError(f"Не найден журнал событий {history_path}")
    if model_path in (history_path, Path(catalog_path).expanduser().resolve()):
        raise ValueError("Для модели укажите путь, отличный от входных данных")

    diagnostics = {}
    segments = {}

    def collect(con, cutoff):
        nonlocal segments
        segments = _collect_segments(con, cutoff, cfg.recent_history_us)

    with tempfile.TemporaryDirectory(prefix="i2i-evaluation-") as directory:
        root = Path(directory)
        snapshot = root / "catalog.parquet"
        requests = root / "requests.parquet"
        predictions = root / "predictions.csv"
        candidates = root / "candidates.csv"
        cutoff_us, observed_end, labels = _prepare_split(
            history_path, snapshot, requests, cutoff_us, cfg.label_window_us,
            max_anchor_age_us=cfg.max_anchor_age_us,
            diagnostics=diagnostics, collect_segments=collect,
        )
        training = fit_pipeline(
            catalog_path=snapshot, history_path=history_path, model_path=model_path,
            cutoff_us=cutoff_us, config=cfg, ranker=ranker,
        )
        inputs = {
            "model_path": model_path,
            "catalog_path": snapshot,
            "history_path": history_path,
            "requests_path": requests,
            "top_k": 10,
        }
        prediction = predict(**inputs, output_path=predictions, candidates_path=candidates)
        metrics = _score_files(predictions, candidates, labels.copy(), segments)
        comparisons = ["baseline", "favorite"] if training["ranker"] == "catboost" else ["favorite"]
        for name in comparisons:
            output = root / f"{name}.csv"
            pool = root / f"{name}_candidates.csv"
            predict(
                **inputs, output_path=output, candidates_path=pool,
                use_baseline=name == "baseline", use_favorite=name == "favorite",
            )
            if not filecmp.cmp(candidates, pool, shallow=False):
                raise ValueError(f"Разные кандидаты у {ranker} и {name}")
            targets = labels if name == comparisons[-1] else labels.copy()
            other = _score_files(output, pool, targets, segments)
            metrics[name] = other
            gain = "ndcg_gain" if name == "baseline" else "ndcg_gain_vs_favorite"
            metrics[gain] = metrics[POSITIVE]["ndcg@10"] - other[POSITIVE]["ndcg@10"]

    warnings = []
    if cutoff_us + cfg.label_window_us > observed_end:
        warnings.append("Неполное окно разметки. Возможна потеря поздних контактов.")
    return {
        "cutoff_us": cutoff_us,
        "label_window_us": cfg.label_window_us,
        **metrics,
        "diagnostics": diagnostics,
        "training": training,
        "prediction": {k: v for k, v in prediction.items() if not k.endswith("_path")},
        "warnings": warnings,
        "note": (
            "Каталог восстановлен по последним известным до среза категории и региону. "
            "Активность на дату среза неизвестна. Объявления без этих данных исключены. "
            "Метрики сегментов усреднены по запросам с целями. В target_seen и target_unseen "
            "учитываются только цели соответствующего типа."
        ),
    }


def _mean_metrics(windows: list[dict]) -> dict:
    mean = {}
    for group in (ALL, POSITIVE):
        rows = [w[group] for w in windows if w[group]["requests"]]
        mean[group] = {
            key: fmean(row[key] for row in rows) if rows else None
            for key in windows[0][group] if "@" in key
        }
    for key in ("coverage_at_10", "average_candidate_count_at_100"):
        mean[key] = fmean(w[key] for w in windows)
    for name in ("baseline", "favorite"):
        if name in windows[0]:
            mean[name] = _mean_metrics([w[name] for w in windows])
    for key in ("ndcg_gain", "ndcg_gain_vs_favorite"):
        if key in windows[0]:
            values = [w[key] for w in windows if w[POSITIVE]["requests"]]
            mean[key] = fmean(values) if values else None
    return mean


def evaluate_windows(
    *,
    catalog_path: Path,
    history_path: Path,
    model_path: Path,
    cutoffs_us: Sequence[int],
    config: Optional[ModelConfig] = None,
    ranker: str = "baseline",
) -> dict:
    dates = list(cutoffs_us)
    if not dates or any(type(t) is not int or not -(2**63) <= t < 2**63 for t in dates):
        raise ValueError("Нужны целые значения cutoffs_us в диапазоне BIGINT")
    if len(set(dates)) != len(dates):
        raise ValueError("Значения cutoffs_us должны быть различны")
    windows = []
    for cutoff in sorted(dates):
        report = evaluate_temporal(
            catalog_path=catalog_path, history_path=history_path, model_path=model_path,
            cutoff_us=cutoff, config=config, ranker=ranker,
        )
        if windows:
            windows[-1]["training"].pop("model_path", None)
        windows.append(report)
    return {
        "window_count": len(windows),
        "windows_with_relevant": sum(bool(w[POSITIVE]["requests"]) for w in windows),
        "mean": _mean_metrics(windows),
        "windows": windows,
    }
