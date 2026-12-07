"""Cost model for allow, warn and hold decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..sim.typologies import TYPOLOGY_NAMES

ACTIONS = ("ALLOW", "WARN", "HOLD")


@dataclass(frozen=True)
class PolicyConfig:
    cap: float = 85_000.0
    sending_share: float = 0.5
    reimbursement_rate: float = 0.9
    vulnerable_rate: float = 1.0
    customer_harm_weight: float = 0.1
    warn_friction: float = 0.5
    warn_stop: dict[str, float] = field(
        default_factory=lambda: {
            "purchase": 0.30,
            "impersonation": 0.20,
            "investment": 0.12,
            "romance": 0.08,
            "advance_fee": 0.25,
        }
    )
    review_cost: float = 12.0
    hold_friction: float = 8.0
    hold_stop: dict[str, float] = field(
        default_factory=lambda: {
            "purchase": 0.75,
            "impersonation": 0.85,
            "investment": 0.60,
            "romance": 0.45,
            "advance_fee": 0.70,
        }
    )
    holds_per_day: int = 6
    alpha: float = 0.10

    @classmethod
    def from_yaml(cls, path: str | Path) -> PolicyConfig:
        raw = yaml.safe_load(Path(path).read_text())
        r, w, h = raw["reimbursement"], raw["interventions"]["warn"], raw["interventions"]["hold"]
        return cls(
            cap=float(r["cap"]),
            sending_share=float(r["sending_share"]),
            reimbursement_rate=float(r["reimbursement_rate"]),
            vulnerable_rate=float(r["vulnerable_rate"]),
            customer_harm_weight=float(r["customer_harm_weight"]),
            warn_friction=float(w["friction_cost"]),
            warn_stop={k: float(v) for k, v in w["stop_rate"].items()},
            review_cost=float(h["review_cost"]),
            hold_friction=float(h["friction_cost"]),
            hold_stop={k: float(v) for k, v in h["stop_rate"].items()},
            holds_per_day=int(raw["capacity"]["holds_per_day"]),
            alpha=float(raw["risk_control"]["alpha"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def updated(self, **changes: Any) -> PolicyConfig:
        return replace(self, **changes)

    def stop_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        warn = np.array([self.warn_stop[t] for t in TYPOLOGY_NAMES])
        hold = np.array([self.hold_stop[t] for t in TYPOLOGY_NAMES])
        return warn, hold


def scam_loss(cfg: PolicyConfig, amount: np.ndarray, vulnerable: np.ndarray) -> np.ndarray:
    """Cost to the sending bank if a scam payment goes through: its share of the reimbursement plus
    a harm weight for the customer's loss."""
    rate = np.where(vulnerable, cfg.vulnerable_rate, cfg.reimbursement_rate)
    return cfg.sending_share * rate * np.minimum(amount, cfg.cap) + cfg.customer_harm_weight * amount


def expected_costs(
    cfg: PolicyConfig,
    p: np.ndarray,
    typology_probs: np.ndarray,
    amount: np.ndarray,
    vulnerable: np.ndarray,
    hold_shadow_price: float = 0.0,
) -> np.ndarray:
    """Expected cost of ALLOW, WARN and HOLD for each payment, shape (n, 3).

    ``p`` must be a calibrated probability: the costs are linear in it, so a model that is good at
    ranking but badly calibrated would still make poor decisions.
    """
    warn_stop, hold_stop = cfg.stop_vectors()
    loss = scam_loss(cfg, amount, vulnerable)
    e_warn = typology_probs @ warn_stop
    e_hold = typology_probs @ hold_stop
    allow = p * loss
    warn = p * (1 - e_warn) * loss + (1 - p) * cfg.warn_friction
    hold = p * (1 - e_hold) * loss + cfg.review_cost + (1 - p) * cfg.hold_friction + hold_shadow_price
    return np.column_stack([allow, warn, hold])


def realised_costs(
    cfg: PolicyConfig,
    actions: np.ndarray,
    is_scam: np.ndarray,
    typology_index: np.ndarray,
    amount: np.ndarray,
    vulnerable: np.ndarray,
) -> np.ndarray:
    """Expected cost of the chosen actions given the true outcome (used for evaluation)."""
    warn_stop, hold_stop = cfg.stop_vectors()
    loss = scam_loss(cfg, amount, vulnerable)
    idx = np.clip(typology_index, 0, len(TYPOLOGY_NAMES) - 1)
    cost = np.zeros(len(actions))
    scam = is_scam.astype(bool)
    genuine = ~scam
    cost[scam & (actions == 0)] = loss[scam & (actions == 0)]
    m = scam & (actions == 1)
    cost[m] = (1 - warn_stop[idx[m]]) * loss[m]
    m = scam & (actions == 2)
    cost[m] = cfg.review_cost + (1 - hold_stop[idx[m]]) * loss[m]
    cost[genuine & (actions == 1)] = cfg.warn_friction
    cost[genuine & (actions == 2)] = cfg.review_cost + cfg.hold_friction
    return cost
