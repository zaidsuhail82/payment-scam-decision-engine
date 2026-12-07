"""Scam typologies used by the simulator.

The categories follow the APP scam types UK Finance reports on (purchase, investment, romance,
impersonation and advance fee). Every number below is a modelling assumption chosen to give the
typologies the qualitative shape described in public reporting: purchase scams are frequent and
small, impersonation scams are large and fast, investment and romance scams are slow and escalate
over weeks and are reported late. None of the numbers is a measured industry statistic.
"""

from __future__ import annotations

from dataclasses import dataclass

AGE_BANDS = ("18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+")
COP_RESULTS = ("MATCH", "CLOSE_MATCH", "NO_MATCH", "UNAVAILABLE")
KEYWORD_GROUPS = ("none", "goods", "safe", "investment", "crypto", "fee", "personal")


@dataclass(frozen=True)
class Typology:
    name: str
    title: str
    share: float  # share of new scam journeys
    payments: tuple[int, int]  # inclusive range of payments in one journey
    first_amount: tuple[float, float]  # lognormal (median GBP, sigma)
    escalation: tuple[float, float]  # multiplicative growth per payment, uniform range
    gap_days: tuple[float, float]  # days between payments, uniform range
    drain: float  # probability the payment empties most of the balance
    p_call: float  # victim is on a phone call during the banking session
    p_remote: float  # remote access software detected on the device
    p_new_device: float
    session_median_s: float
    dwell_median_s: float
    cop: tuple[float, float, float, float]  # MATCH, CLOSE_MATCH, NO_MATCH, UNAVAILABLE
    keywords: dict[str, float]
    report_delay: tuple[float, float]  # lognormal (median days, sigma)
    hours: tuple[int, int]  # most likely hours of the day
    age_bias: tuple[float, ...]  # susceptibility multiplier per age band


TYPOLOGIES: dict[str, Typology] = {
    "purchase": Typology(
        name="purchase",
        title="Purchase scam",
        share=0.40,
        payments=(1, 2),
        first_amount=(190.0, 0.85),
        escalation=(0.6, 1.4),
        gap_days=(0.2, 3.0),
        drain=0.0,
        p_call=0.04,
        p_remote=0.0,
        p_new_device=0.04,
        session_median_s=170.0,
        dwell_median_s=8.0,
        cop=(0.55, 0.15, 0.15, 0.15),
        keywords={"goods": 0.55, "none": 0.40, "personal": 0.05},
        report_delay=(6.0, 0.7),
        hours=(17, 23),
        age_bias=(1.5, 1.4, 1.2, 1.0, 0.8, 0.6, 0.5),
    ),
    "impersonation": Typology(
        name="impersonation",
        title="Police or bank impersonation",
        share=0.17,
        payments=(1, 3),
        first_amount=(3200.0, 0.8),
        escalation=(0.7, 1.3),
        gap_days=(0.01, 0.15),
        drain=0.6,
        p_call=0.62,
        p_remote=0.14,
        p_new_device=0.05,
        session_median_s=290.0,
        dwell_median_s=15.0,
        cop=(0.25, 0.25, 0.35, 0.15),
        keywords={"safe": 0.32, "none": 0.48, "personal": 0.20},
        report_delay=(1.0, 0.8),
        hours=(9, 17),
        age_bias=(0.5, 0.6, 0.7, 0.9, 1.2, 1.8, 2.4),
    ),
    "investment": Typology(
        name="investment",
        title="Investment scam",
        share=0.15,
        payments=(2, 7),
        first_amount=(420.0, 0.6),
        escalation=(1.25, 2.1),
        gap_days=(3.0, 14.0),
        drain=0.1,
        p_call=0.22,
        p_remote=0.18,
        p_new_device=0.03,
        session_median_s=210.0,
        dwell_median_s=9.0,
        cop=(0.50, 0.20, 0.10, 0.20),
        keywords={"investment": 0.38, "crypto": 0.30, "none": 0.32},
        report_delay=(45.0, 0.5),
        hours=(10, 21),
        age_bias=(0.8, 1.1, 1.2, 1.3, 1.2, 1.0, 0.7),
    ),
    "romance": Typology(
        name="romance",
        title="Romance scam",
        share=0.12,
        payments=(3, 10),
        first_amount=(160.0, 0.6),
        escalation=(1.08, 1.55),
        gap_days=(2.0, 10.0),
        drain=0.05,
        p_call=0.09,
        p_remote=0.02,
        p_new_device=0.02,
        session_median_s=150.0,
        dwell_median_s=7.0,
        cop=(0.60, 0.15, 0.10, 0.15),
        keywords={"personal": 0.36, "none": 0.64},
        report_delay=(60.0, 0.5),
        hours=(18, 23),
        age_bias=(0.4, 0.7, 1.0, 1.4, 1.6, 1.4, 1.0),
    ),
    "advance_fee": Typology(
        name="advance_fee",
        title="Advance fee scam",
        share=0.16,
        payments=(1, 3),
        first_amount=(260.0, 0.7),
        escalation=(1.0, 1.5),
        gap_days=(1.0, 5.0),
        drain=0.0,
        p_call=0.15,
        p_remote=0.05,
        p_new_device=0.03,
        session_median_s=180.0,
        dwell_median_s=9.0,
        cop=(0.50, 0.20, 0.15, 0.15),
        keywords={"fee": 0.45, "none": 0.55},
        report_delay=(10.0, 0.6),
        hours=(10, 20),
        age_bias=(1.6, 1.3, 1.0, 0.9, 0.8, 0.8, 0.7),
    ),
}

# A new impersonation variant that starts mid-simulation. Contact moves from phone calls to
# messaging apps and the receiving accounts are in real people's names, so the signals the model
# learned for impersonation (an active call, a Confirmation of Payee mismatch, "safe account"
# wording) mostly disappear. It exists to test how monitoring copes with concept drift.
MESSAGING_IMPERSONATION = Typology(
    name="impersonation",
    title="Police or bank impersonation",
    share=0.0,
    payments=(1, 2),
    first_amount=(900.0, 0.7),
    escalation=(0.8, 1.4),
    gap_days=(0.02, 0.5),
    drain=0.15,
    p_call=0.06,
    p_remote=0.02,
    p_new_device=0.02,
    session_median_s=150.0,
    dwell_median_s=5.5,
    cop=(0.78, 0.10, 0.04, 0.08),
    keywords={"none": 0.75, "personal": 0.25},
    report_delay=(2.0, 0.8),
    hours=(9, 20),
    age_bias=(0.9, 1.0, 1.0, 1.0, 1.1, 1.3, 1.5),
)

TYPOLOGY_NAMES = tuple(TYPOLOGIES)
