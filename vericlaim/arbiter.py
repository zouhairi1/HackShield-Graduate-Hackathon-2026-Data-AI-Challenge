"""Blind arbiter: decides from the EvidenceStore ONLY (no paths, no raw files, no claim object).
Rules are applied in order; the first match wins (precedence table D1..D7 in impl.md / README)."""
from __future__ import annotations

from . import facts
from .agents.contract_agent import clause_evidence_id
from .models import Citations, Decision, EvidenceStore

MIN_CONFIDENCE = 0.7


def _ids(*evs) -> list[str]:
    return [e.evidence_id for e in evs if e is not None]


def _decision(store: EvidenceStore, rule: str, decision: str, route: str, ev_ids: list[str], clauses: list[str],
              explanation: str, amount: float | None = None) -> Decision:
    ev_ids = list(dict.fromkeys(ev_ids + [clause_evidence_id(c) for c in clauses]))
    confs = [store.get(i).confidence for i in ev_ids if store.get(i) and not i.startswith("ev-contract-")]
    conf = round(min(confs), 2) if confs else 0.5
    if route != "automatic":
        conf = min(conf, 0.5)
    return Decision(
        claim_id=store.claim_id, decision=decision, route=route, rule=rule,
        fraud_score=store.fraud.score, fraud_risk=store.fraud.risk, fraud_signals=store.fraud.signal_details,
        eligible_amount_eur=amount, citations=Citations(evidence_ids=ev_ids, clause_ids=clauses),
        confidence=conf, needs_human_review=route != "automatic", explanation=explanation,
        errors=store.errors)


def decide(store: EvidenceStore) -> Decision:
    f_date, f_type = facts.first(store, "incident_date"), facts.first(store, "incident_type")
    f_amt = facts.first(store, "declared_amount")
    p_period, p_cov = facts.first(store, "policy_period"), facts.first(store, "policy_coverage")
    p_ded = facts.first(store, "policy_deductible")
    d_amt = facts.first(store, "estimate_amount")
    form_ids = _ids(f_date, f_type, f_amt)

    # D1 invalid input / unknown policy / pipeline error
    if not (f_date and f_type and f_amt) or not (p_period and p_cov and p_ded):
        missing = [n for n, e in [("incident date", f_date), ("incident type", f_type), ("declared amount", f_amt),
                                  ("policy record", p_period)] if e is None]
        return _decision(store, "D1", "undetermined", "human_review", form_ids, ["C-03"],
                         f"Input incomplete or invalid ({', '.join(missing)}); the claim cannot be assessed "
                         f"automatically and is sent to a human [{clause_evidence_id('C-03')}].")

    # D2 incident outside the policy period
    if facts.period_status(store) == "outside":
        return _decision(store, "D2", "not_covered", "automatic", _ids(f_date, p_period), ["C-01"],
                         f"The incident date [{f_date.evidence_id}] is outside the policy period "
                         f"[{p_period.evidence_id}]; clause C-01 requires the incident to occur between the "
                         f"effective dates [{clause_evidence_id('C-01')}].")

    # D3 event type not covered
    if facts.coverage_status(store) == "excluded":
        if f_type.attributes["incident_type"] == "mechanical_failure":
            return _decision(store, "D3", "not_covered", "automatic", _ids(f_type, p_cov), ["C-02"],
                             f"The declared event [{f_type.evidence_id}] is a mechanical failure without an insured "
                             f"collision, excluded from collision coverage [{clause_evidence_id('C-02')}] "
                             f"[{p_cov.evidence_id}].")
        return _decision(store, "D3", "not_covered", "automatic", _ids(f_type, p_cov), ["C-01"],
                         f"The declared event [{f_type.evidence_id}] is not a guarantee of this policy "
                         f"[{p_cov.evidence_id}]; cover only applies to the guarantees and conditions of the "
                         f"policy [{clause_evidence_id('C-01')}].")
    if facts.coverage_status(store) == "unknown":
        return _decision(store, "D1", "undetermined", "human_review", _ids(f_type, p_cov), ["C-03"],
                         f"The event type [{f_type.evidence_id}] cannot be mapped to a coverage line "
                         f"[{p_cov.evidence_id}]; human review required [{clause_evidence_id('C-03')}].")

    # D4 key evidence missing
    missing = facts.key_evidence_missing(store)
    if missing:
        present = form_ids + _ids(d_amt) + [i.evidence_id for i in facts.images(store)]
        return _decision(store, "D4", "undetermined", "human_review", present, ["C-03"],
                         f"Key evidence is missing ({', '.join(missing)}). Missing evidence does not prove fraud; "
                         f"the claim requires human review [{clause_evidence_id('C-03')}].")

    # D5 material contradictions or high fraud score
    issues = store.consistency.issue_details
    if store.consistency.status == "inconsistent" or store.fraud.score >= 0.6:
        ids = [i for issue in issues for i in issue.evidence_ids]
        ids += [i for s in store.fraud.signal_details for i in s.evidence_ids]
        listed = " ".join(f"({n}) {iss.message} [{', '.join(iss.evidence_ids)}]" for n, iss in enumerate(issues, 1))
        return _decision(store, "D5", "undetermined", "fraud_review", list(dict.fromkeys(ids)), ["C-01", "C-04"],
                         f"Risk signals detected (score {store.fraud.score:.2f}): {listed} Coverage under C-01 "
                         f"[{clause_evidence_id('C-01')}] cannot be confirmed while material contradictions remain; "
                         f"sent to fraud review [{clause_evidence_id('C-04')}]. A risk signal is not proof of fraud.")

    # D6 ambiguity or low confidence
    imgs = facts.images(store)
    damaged = [i for i in imgs if i.attributes.get("damage_present") is True]
    low = [e for e in [d_amt, *damaged] if e.confidence < MIN_CONFIDENCE] + \
          [i for i in imgs if i.attributes.get("damage_present") is None]
    if store.consistency.status == "ambiguous" or low or not damaged:
        ids = [i for issue in issues for i in issue.evidence_ids] + [e.evidence_id for e in low]
        why = "; ".join(store.consistency.issues) or \
              ("no image confirms the damage" if not damaged else "low-confidence evidence")
        return _decision(store, "D6", "undetermined", "human_review", form_ids + ids, ["C-03"],
                         f"Evidence is ambiguous or not confident enough ({why}) "
                         f"[{', '.join(dict.fromkeys(ids or form_ids))}]; human review required "
                         f"[{clause_evidence_id('C-03')}].")

    # D7 covered
    declared, estimate = f_amt.attributes["amount_eur"], d_amt.attributes["amount_eur"]
    base = min(declared, estimate)
    amount = max(0.0, base - p_ded.attributes["deductible_eur"])
    ids = _ids(f_date, p_period, f_type, p_cov, f_amt, d_amt, p_ded) + [damaged[0].evidence_id]
    return _decision(store, "D7", "covered", "automatic", ids, ["C-01", "C-05"],
                     f"Collision on {f_date.attributes['incident_date']} [{f_date.evidence_id}] within the policy "
                     f"period [{p_period.evidence_id}] and covered [{p_cov.evidence_id}]; damage visible "
                     f"[{damaged[0].evidence_id}] and consistent with the estimate [{d_amt.evidence_id}] "
                     f"[{clause_evidence_id('C-01')}]. Eligible amount = min(declared {declared:g} EUR [{f_amt.evidence_id}], "
                     f"estimate {estimate:g} EUR) = {base:g} EUR minus deductible "
                     f"{p_ded.attributes['deductible_eur']:g} EUR [{p_ded.evidence_id}] = {amount:g} EUR "
                     f"[{clause_evidence_id('C-05')}].", amount=amount)
