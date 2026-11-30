"""Structured goal. The scorer only ever sees a Goal and a Rollout; language never touches motors."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

RELATIONS = ("at", "behind", "facing", "near", "away_from")


@dataclass
class Goal:
    target: str | tuple[float, float]  # object name or a point
    relation: str = "at"  # at | behind | facing | near | away_from
    tolerance_m: float = 0.3
    avoid: list[str] = field(default_factory=list)
    stop_at_goal: bool = True

    def __post_init__(self):
        if self.relation not in RELATIONS:
            raise ValueError(f"unknown relation {self.relation!r}; expected one of {RELATIONS}")
        if not isinstance(self.target, str):
            t = tuple(float(v) for v in self.target)
            if len(t) != 2:
                raise ValueError("point target must be (x, y)")
            self.target = t
        if self.tolerance_m <= 0:
            raise ValueError("tolerance_m must be positive")

    @classmethod
    def from_dict(cls, d: dict) -> "Goal":
        d = dict(d)
        if isinstance(d.get("target"), list):
            d["target"] = tuple(d["target"])
        return cls(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        if isinstance(self.target, tuple):
            d["target"] = list(self.target)
        return d
