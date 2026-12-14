from dataclasses import dataclass
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool

from .candidates import build_candidates
from .config import LOSSES
from .features import FEATURES, read_features

SEED = 42
THREADS = 4
TRAIN_BATCH = 2_000

OBJECTIVES = {
    "pairlogit": "PairLogit",
    "pairlogit-normalized": "PairLogit",
    "yetirank": "YetiRank",
    "yetirank-ndcg": "YetiRank:mode=NDCG;top=10",
}


@dataclass
class TrainingWindow:
    cutoff: int
    matrix: np.ndarray
    target: np.ndarray
    sizes: np.ndarray
    examined: int
    available: int


def _labeled_batch(data, matrix, labels):
    groups = data["seq"]
    target = np.fromiter(
        (item in labels[key] for key, item in zip(data["request_id"], data["item_id"])),
        dtype=np.int32,
        count=len(groups),
    )
    _, starts, sizes = np.unique(groups, return_index=True, return_counts=True)
    positives = np.add.reduceat(target, starts)
    mixed = (positives > 0) & (positives < sizes)
    keep = np.repeat(mixed, sizes)
    return matrix[keep], target[keep], groups[keep]


def collect_window(con, cfg, cutoff, count, labels, limit):
    batches = []
    remaining = limit
    examined = 0
    for start in range(0, count, TRAIN_BATCH):
        stop = min(start + TRAIN_BATCH, count)
        build_candidates(con, cfg, start, stop, cfg.candidate_limit)
        data, matrix = read_features(con, cutoff)
        examined = stop
        if not len(matrix):
            continue
        x, y, groups = _labeled_batch(data, matrix, labels)
        unique, sizes = np.unique(groups, return_counts=True)
        if not len(sizes):
            continue
        if len(sizes) >= remaining:
            examined = int(unique[remaining - 1])
            sizes = sizes[:remaining]
            end = int(sizes.sum())
            x, y = x[:end].copy(), y[:end].copy()
        batches.append((x, y, sizes))
        remaining -= len(sizes)
        if remaining == 0:
            break
    if not batches:
        return None
    x, y, sizes = (np.concatenate(parts) for parts in zip(*batches))
    return TrainingWindow(cutoff, x, y, sizes, examined, count)


def _group_weights(y, sizes):
    starts = np.cumsum(sizes) - sizes
    positives = np.add.reduceat(y, starts)
    pairs = positives * (sizes - positives)
    return np.repeat(pairs.mean() / pairs, sizes).astype(np.float32)


def _pool(windows, normalized=False):
    sizes = np.concatenate([w.sizes for w in windows])
    y = np.concatenate([w.target for w in windows])
    return Pool(
        data=np.concatenate([w.matrix for w in windows]),
        label=y, group_id=np.repeat(np.arange(len(sizes)), sizes),
        group_weight=_group_weights(y, sizes) if normalized else None,
        feature_names=FEATURES, thread_count=THREADS,
    )


def _model(cfg, loss, iterations):
    return CatBoostRanker(
        loss_function=OBJECTIVES[loss], eval_metric="NDCG:top=10",
        iterations=iterations, depth=cfg.depth, learning_rate=cfg.learning_rate,
        random_seed=SEED, thread_count=THREADS, allow_writing_files=False, verbose=False,
    )


def _validation_ndcg(predictions, window):
    discounts = 1.0 / np.log2(np.arange(2, 12))
    ideal = np.cumsum(discounts)
    start = 0
    total = 0.0
    for size in window.sizes:
        end = start + size
        y = window.target[start:end]
        order = np.argsort(-predictions[start:end], kind="stable")[:10]
        total += (y[order] @ discounts[:len(order)]) / ideal[min(10, int(y.sum())) - 1]
        start = end
    return float(total / len(window.sizes))


def _select(windows, cfg):
    if len(windows) < 2:
        loss = "pairlogit-normalized" if cfg.loss == "auto" else cfg.loss
        return loss, cfg.iterations, {}
    validation = _pool(windows[-1:])
    scores = {}
    choices = LOSSES if cfg.loss == "auto" else [cfg.loss]
    for loss in choices:
        model = _model(cfg, loss, cfg.iterations)
        model.fit(
            _pool(windows[:-1], normalized=loss == "pairlogit-normalized"),
            eval_set=validation, early_stopping_rounds=cfg.early_stopping_rounds,
            use_best_model=True,
        )
        predictions = model.predict(validation, thread_count=THREADS)
        scores[loss] = {
            "ndcg@10": _validation_ndcg(predictions, windows[-1]),
            "trees": model.tree_count_,
        }
    best = max(scores, key=lambda name: scores[name]["ndcg@10"])
    return best, scores[best]["trees"], scores


def fit_ranker(windows, cfg, work_dir: Path):
    if not windows:
        raise ValueError(
            "Для CatBoost нет запросов с положительными и отрицательными кандидатами. "
            "Проверьте историю или выберите --ranker baseline."
        )
    windows.sort(key=lambda w: w.cutoff)
    loss, iterations, scores = _select(windows, cfg)
    model = _model(cfg, loss, iterations)
    model.fit(_pool(windows, normalized=loss == "pairlogit-normalized"))
    file = work_dir / "ranker.cbm"
    model.save_model(str(file), format="cbm")
    stats = {
        "feature_cutoff_us": windows[-1].cutoff,
        "labels_end_us": windows[-1].cutoff + cfg.label_window_us,
        "groups": sum(len(w.sizes) for w in windows),
        "examples": sum(len(w.target) for w in windows),
        "positives": sum(int(w.target.sum()) for w in windows),
        "features": len(FEATURES),
        "trees": model.tree_count_,
        "loss": loss,
        "validation_cutoff_us": windows[-1].cutoff if scores else None,
        "validation_scores": scores,
        "windows": [
            {"cutoff_us": w.cutoff, "groups": len(w.sizes), "examined": w.examined,
             "available": w.available}
            for w in windows
        ],
    }
    return file.read_bytes(), stats


def load_ranker(con):
    model = CatBoostRanker()
    row = con.execute("SELECT cbm FROM catboost_model").fetchone()
    if row is None:
        raise ValueError("В индексе отсутствует модель CatBoost")
    model.load_model(blob=row[0])
    if model.feature_names_ != FEATURES:
        raise ValueError("Изменились признаки CatBoost. Повторите fit --ranker catboost.")
    return model


def score_candidates(con, model, cutoff):
    data, matrix = read_features(con, cutoff)
    if len(matrix):
        scores = model.predict(matrix, thread_count=THREADS)
    else:
        scores = np.empty(0, dtype=np.float64)
    con.register("scores", {
        "seq": data["seq"],
        "candidate_rank": data["candidate_rank"],
        "score": scores,
    })
