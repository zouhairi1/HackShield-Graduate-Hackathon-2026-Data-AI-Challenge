"""Citation validator (3 levels):
  1. existence  - every cited evidence id exists in the EvidenceStore, every clause id exists in the contract
  2. coverage   - every [ev-...] reference in the explanation is in the citation list
  3. support    - the rule's required kinds of evidence are among the citations, and the eligible amount
                  can be recomputed from the cited evidence
Any failure -> the decision is REJECTED (status=rejected, citation_invalid, route human_review). Never silently fixed."""
from __future__ import annotations

import re

from .agents.contract_agent import clause_evidence_id
from .models import Decision, EvidenceStore, PipelineError

REQUIRED_KINDS = {
    "D2": {"incident_date", "policy_period", "clause"},
    "D3": {"incident_type", "policy_coverage", "clause"},
    "D4": {"clause"},
    "D5": {"clause"},
    "D6": {"clause"},
    "D7": {"incident_date", "policy_period", "incident_type", "policy_coverage", "declared_amount", "estimate_amount",
           "policy_deductible", "image_finding", "clause"},
    "D1": {"clause"},
}
REF = re.compile(r"\[(ev-[a-z0-9-]+(?:,\s*ev-[a-z0-9-]+)*)\]")


def validate(decision: Decision, store: EvidenceStore) -> list[str]:
    problems: list[str] = []
    known = store.ids()
    cited = set(decision.citations.evidence_ids)
    for eid in cited - known:
        problems.append(f"cited evidence '{eid}' does not exist in the EvidenceStore")
    for cid in decision.citations.clause_ids:
        if clause_evidence_id(cid) not in known:
            problems.append(f"cited clause '{cid}' does not exist in the contract")
    if not cited:
        problems.append("decision cites no evidence")
    for group in REF.findall(decision.explanation):
        for eid in re.split(r",\s*", group):
            if eid not in cited:
                problems.append(f"explanation references '{eid}' which is not in the citation list")
    kinds = {store.get(i).attributes.get("kind") for i in cited if store.get(i)}
    for need in REQUIRED_KINDS.get(decision.rule, set()) - kinds:
        problems.append(f"rule {decision.rule} requires cited evidence of kind '{need}'")
    if decision.rule == "D5" and not any(i for i in cited if not i.startswith("ev-contract-")):
        problems.append("fraud review must cite the contradicting evidence")
    if decision.rule == "D7" and not problems:
        g = lambda k: next(store.get(i) for i in cited if store.get(i) and store.get(i).attributes.get("kind") == k)
        # recomputed from the CITED evidence only (declared amount and estimate are both required kinds)
        base = min(g("estimate_amount").attributes["amount_eur"], g("declared_amount").attributes["amount_eur"])
        expected = max(0.0, base - g("policy_deductible").attributes["deductible_eur"])
        if decision.eligible_amount_eur is None or abs(decision.eligible_amount_eur - expected) > 0.01:
            problems.append(f"eligible amount {decision.eligible_amount_eur} not supported by cited evidence "
                            f"(expected {expected:g})")
        if not any(store.get(i).attributes.get("damage_present") is True for i in cited
                   if store.get(i) and store.get(i).attributes.get("kind") == "image_finding"):
            problems.append("covered decision must cite an image showing damage")
    return problems


def enforce(decision: Decision, store: EvidenceStore) -> tuple[Decision, list[str]]:
    problems = validate(decision, store)
    if not problems:
        return decision, []
    rejected = decision.model_copy(deep=True)
    rejected.status = "rejected"
    rejected.decision = "undetermined"
    rejected.route = "human_review"
    rejected.needs_human_review = True
    rejected.eligible_amount_eur = None
    rejected.errors = list(decision.errors) + [
        PipelineError(code="citation_invalid", step="citations", message=p) for p in problems]
    rejected.explanation = "REJECTED by citation validator: " + "; ".join(problems)
    return rejected, problems
