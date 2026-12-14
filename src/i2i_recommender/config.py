from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import isfinite
from typing import Any, Dict, Optional

HOUR_US = 60 * 60 * 1_000_000
DAY_US = 24 * HOUR_US
LOSSES = ("pairlogit", "pairlogit-normalized", "yetirank", "yetirank-ndcg")


@dataclass(frozen=True)
class ModelConfig:
    session_gap_hours: float = 6.0
    pair_half_life_hours: float = 6.0
    max_pair_distance_hours: float = 48.0
    max_session_items: int = 30
    max_neighbors_per_item: int = 300
    min_pair_users: int = 1

    recent_history_days: float = 30.0
    recent_half_life_days: float = 7.0
    max_recent_items: int = 10
    fallback_items_per_group: int = 100
    popularity_half_life_days: float = 30.0

    direct_weight: float = 4.0
    history_weight: float = 1.5
    popularity_weight: float = 0.35
    location_weight: float = 0.20
    label_window_hours: float = 24.0
    candidate_limit: int = 100
    max_personal_neighbors: int = 40

    direct_quota: int = 50
    personal_quota: int = 25
    favorite_quota: int = 10
    revisit_quota: int = 10
    popular_quota: int = 5
    contact_prior_strength: float = 20.0

    als_quota: int = 0
    als_factors: int = 16
    als_iterations: int = 4
    als_regularization: float = 0.1
    als_neighbors: int = 50

    max_anchor_age_hours: float = 0.0
    training_windows: int = 7
    max_train_groups: int = 20_000
    loss: str = "pairlogit-normalized"
    iterations: int = 100
    depth: int = 5
    learning_rate: float = 0.08
    early_stopping_rounds: int = 15

    def __post_init__(self) -> None:
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if name == "loss":
                if value not in (*LOSSES, "auto"):
                    raise ValueError(f"Неизвестная функция потерь loss={value}")
            elif isinstance(field.default, int):
                lower = 0 if name.endswith("_quota") else 1
                if type(value) is not int or value < lower:
                    raise ValueError(f"{name} должен быть целым числом от {lower}")
            elif type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{name} должен быть конечным числом")
            elif name.endswith("_weight"):
                if value < 0:
                    raise ValueError(f"{name} должен быть неотрицательным")
            elif name.endswith(("_hours", "_days")):
                if name == "max_anchor_age_hours" and value == 0:
                    continue
                unit = HOUR_US if name.endswith("_hours") else DAY_US
                if not 1 <= value * unit < 2**63:
                    raise ValueError(f"{name} должен задавать от 1 до 2⁶³−1 микросекунд")
            elif value <= 0:
                raise ValueError(f"{name} должен быть положительным")
        if self.depth > 16:
            raise ValueError("depth не должен превышать 16")

    @property
    def max_anchor_age_us(self) -> Optional[int]:
        return int(self.max_anchor_age_hours * HOUR_US) or None

    @property
    def session_gap_us(self) -> int:
        return int(self.session_gap_hours * HOUR_US)

    @property
    def pair_half_life_us(self) -> int:
        return int(self.pair_half_life_hours * HOUR_US)

    @property
    def max_pair_distance_us(self) -> int:
        return int(self.max_pair_distance_hours * HOUR_US)

    @property
    def recent_history_us(self) -> int:
        return int(self.recent_history_days * DAY_US)

    @property
    def recent_half_life_us(self) -> int:
        return int(self.recent_half_life_days * DAY_US)

    @property
    def popularity_half_life_us(self) -> int:
        return int(self.popularity_half_life_days * DAY_US)

    @property
    def label_window_us(self) -> int:
        return int(self.label_window_hours * HOUR_US)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
