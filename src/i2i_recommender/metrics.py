from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Collection, Mapping, Optional, Sequence, Union

MetricValue = Union[int, float]


def _validate_k(k: int) -> None:
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")


def _unique_prefix(items: Sequence[str], k: int) -> list[str]:
    seen = {}
    for item in items:
        seen[item] = None
        if len(seen) == k:
            break
    return list(seen)


@lru_cache(maxsize=256)
def _ideal_dcg(count: int) -> float:
    return sum(1.0 / math.log2(rank + 1) for rank in range(1, count + 1))


def ndcg_at_k(
    recommended: Sequence[str],
    relevant: Collection[str],
    k: int = 10,
) -> float:
    _validate_k(k)
    targets = set(relevant)
    if not targets:
        return 0.0

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(_unique_prefix(recommended, k), start=1)
        if item in targets
    )
    return dcg / _ideal_dcg(min(k, len(targets)))


def recall_at_k(
    recommended: Sequence[str],
    relevant: Collection[str],
    k: int = 100,
) -> float:
    _validate_k(k)
    targets = set(relevant)
    if not targets:
        return 0.0
    return len(targets.intersection(_unique_prefix(recommended, k))) / len(targets)


def oracle_ndcg_at_k(
    candidates: Collection[str],
    relevant: Collection[str],
    k: int = 10,
) -> float:
    _validate_k(k)
    targets = set(relevant)
    if not targets:
        return 0.0
    hits = len(targets.intersection(candidates))
    return _ideal_dcg(min(k, hits)) / _ideal_dcg(min(k, len(targets)))


@dataclass
class RankingTotals:

    ndcg_k: int = 10
    recall_k: int = 100
    detailed: bool = False
    requests: int = field(default=0, init=False)
    positives: int = field(default=0, init=False)
    _sums: dict[str, float] = field(init=False)

    def __post_init__(self) -> None:
        _validate_k(self.ndcg_k)
        _validate_k(self.recall_k)
        self._sums = {f"ndcg@{self.ndcg_k}": 0.0, f"recall@{self.recall_k}": 0.0}
        if self.detailed:
            self._sums.update({"recall@10": 0.0, "recall@50": 0.0, f"oracle_ndcg@{self.ndcg_k}": 0.0})

    def add(
        self,
        ranking: Sequence[str],
        candidates: Sequence[str],
        relevant: Collection[str],
    ) -> Optional[dict[str, float]]:
        scores = None
        if relevant:
            scores = {
                f"ndcg@{self.ndcg_k}": ndcg_at_k(ranking, relevant, self.ndcg_k),
                f"recall@{self.recall_k}": recall_at_k(candidates, relevant, self.recall_k),
            }
            if self.detailed:
                scores.update({
                    "recall@10": recall_at_k(candidates, relevant, 10),
                    "recall@50": recall_at_k(candidates, relevant, 50),
                    f"oracle_ndcg@{self.ndcg_k}": oracle_ndcg_at_k(candidates, relevant, self.ndcg_k),
                })
        self.add_scores(scores)
        return scores

    def add_scores(self, scores: Optional[dict[str, float]]) -> None:
        self.requests += 1
        if scores is not None:
            self.positives += 1
            for key, value in scores.items():
                self._sums[key] += value

    def summary(self, *, positive_only: bool = False) -> dict[str, MetricValue]:
        count = self.positives if positive_only else self.requests
        return {
            **{name: total / count if count else 0.0 for name, total in self._sums.items()},
            "requests": count,
            "requests_with_relevant": self.positives,
        }


def evaluate_rankings(
    predictions: Mapping[str, Sequence[str]],
    labels: Mapping[str, Collection[str]],
    ndcg_k: int = 10,
    recall_k: int = 100,
    *,
    candidates: Optional[Mapping[str, Sequence[str]]] = None,
    detailed: bool = False,
) -> dict[str, MetricValue]:
    totals = RankingTotals(ndcg_k, recall_k, detailed)
    pool = predictions if candidates is None else candidates
    for request_id, relevant in labels.items():
        totals.add(predictions.get(request_id, ()), pool.get(request_id, ()), relevant)
    return totals.summary()
