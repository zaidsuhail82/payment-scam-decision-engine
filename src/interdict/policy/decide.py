"""Turn calibrated risk into an intervention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sim.typologies import TYPOLOGY_NAMES
from .costs import ACTIONS, PolicyConfig, expected_costs

WARNINGS: dict[str, str] = {
    "purchase": (
        "Buying something you have not seen? Sellers who only accept bank transfers are a common sign of a "
        "scam. Paying by card or through the marketplace's own checkout gives you more protection."
    ),
    "impersonation": (
        "Your bank, the police or HMRC will never ask you to move money to a safe account or to keep a call "
        "secret. If someone has asked you to do this, stop and call us on the number on your card."
    ),
    "investment": (
        "Promises of high, guaranteed returns are a warning sign. Check the firm is on the FCA register and "
        "talk to someone you trust before you invest."
    ),
    "romance": (
        "Have you met this person face to face? Requests for money from someone you know only online, "
        "especially for emergencies, travel or fees, are a common sign of a romance scam."
    ),
    "advance_fee": (
        "Being asked to pay a fee to release a loan, a prize or a refund is a common sign of a scam. "
        "Genuine lenders take fees from the money they lend."
    ),
}


@dataclass(frozen=True)
class PolicyState:
    """Parameters fitted on the calibration window and frozen with the model version."""

    config: PolicyConfig
    hold_shadow_price: float
    risk_floor: float


def decide(
    state: PolicyState, p: np.ndarray, typology_probs: np.ndarray, amount: np.ndarray, vulnerable: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (actions, cost matrix, floor_applied). Actions are indices into ``ACTIONS``."""
    costs = expected_costs(state.config, p, typology_probs, amount, vulnerable, state.hold_shadow_price)
    actions = costs.argmin(axis=1)
    floor = (actions == 0) & (p >= state.risk_floor)
    actions = np.where(floor, 1, actions)
    return actions, costs, floor


def decide_one(
    state: PolicyState, p: float, typology_probs: np.ndarray, amount: float, vulnerable: bool
) -> dict:
    actions, costs, floor = decide(
        state, np.array([p]), typology_probs.reshape(1, -1), np.array([amount]), np.array([vulnerable])
    )
    action = ACTIONS[int(actions[0])]
    likely = TYPOLOGY_NAMES[int(np.argmax(typology_probs))]
    return {
        "action": action,
        "expected_costs": {a: float(c) for a, c in zip(ACTIONS, costs[0], strict=True)},
        "risk_floor_applied": bool(floor[0]),
        "likely_typology": likely,
        "warning_text": WARNINGS[likely] if action != "ALLOW" else None,
    }
