"""Explainable fraud-risk score: weighted rule signals, each citing evidence ids.
A high score is a reason for human review, never proof of fraud (clause C-04)."""
from __future__ import annotations

from datetime import date

from . import facts
from .models import EvidenceStore, Fraud, FraudSignal

# weights frozen before the held-out / perturbation run
WEIGHTS = {
    "estimate_predates_incident": 0.40,
    "amount_mismatch": 0.30,
    "amount_gap": 0.10,
    "damage_not_visible": 0.20,
    "zone_mismatch": 0.15,
    "severity_mismatch": 0.15,
    "estimate_event_mismatch": 0.20,
    "conflicting_estimates": 0.15,
    "declaration_contradicts_evidence": 0.30,
    "high_amount": 0.10,
    "early_claim": 0.15,
    "very_early_claim": 0.60,
}
HIGH_AMOUNT_EUR = 5000
EARLY_CLAIM_DAYS = 30
VERY_EARLY_CLAIM_DAYS = 7  # damage that may pre-date the policy: classic red flag -> fraud review
THRESHOLDS = {"medium": 0.3, "high": 0.6}


def risk_level(score: float) -> str:
    return "high" if score >= THRESHOLDS["high"] else "medium" if score >= THRESHOLDS["medium"] else "low"


def score(store: EvidenceStore) -> Fraud:
    signals: list[FraudSignal] = []
    for issue in store.consistency.issue_details:
        if issue.code in WEIGHTS:
            signals.append(FraudSignal(code=issue.code, signal=issue.message, weight=WEIGHTS[issue.code],
                                       evidence_ids=issue.evidence_ids))

    f_amt = facts.first(store, "declared_amount")
    if f_amt and f_amt.attributes["amount_eur"] > HIGH_AMOUNT_EUR:
        signals.append(FraudSignal(code="high_amount", weight=WEIGHTS["high_amount"], evidence_ids=[f_amt.evidence_id],
                                   signal=f"Declared amount above {HIGH_AMOUNT_EUR} EUR."))
    d, p = facts.incident_date(store), facts.first(store, "policy_period")
    if d and p:
        start = date.fromisoformat(p.attributes["effective_from"])
        days = (d - start).days
        if 0 <= days < VERY_EARLY_CLAIM_DAYS:
            signals.append(FraudSignal(code="very_early_claim", weight=WEIGHTS["very_early_claim"],
                                       evidence_ids=["ev-form-incident-date", p.evidence_id],
                                       signal=f"Incident {days} day(s) after policy start (< {VERY_EARLY_CLAIM_DAYS}): "
                                              f"damage may pre-date the policy."))
        elif 0 <= days < EARLY_CLAIM_DAYS:
            signals.append(FraudSignal(code="early_claim", weight=WEIGHTS["early_claim"],
                                       evidence_ids=["ev-form-incident-date", p.evidence_id],
                                       signal=f"Incident within {EARLY_CLAIM_DAYS} days of policy start."))

    # When the policy cannot pay anyway (excluded event / outside period) signals are reported but not scored:
    # a fraud review would not change the outcome.
    if facts.no_payment_at_stake(store):
        for s in signals:
            s.informational = True

    total = round(min(1.0, sum(s.weight for s in signals if not s.informational)), 2)
    if facts.no_payment_at_stake(store):
        risk = "low"
    elif facts.key_evidence_missing(store) or facts.coverage_status(store) == "unknown":
        risk = "unknown"  # cannot assess fraud without the key evidence (C-03: missing evidence is not fraud)
    else:
        risk = risk_level(total)
    return Fraud(score=total, risk=risk, signal_details=signals,
                 signals=[("[info] " if s.informational else "") + s.signal for s in signals])
