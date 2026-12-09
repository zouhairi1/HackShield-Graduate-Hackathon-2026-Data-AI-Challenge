"""Form agent: turns the normalized claim form into ev-form-* evidence (deterministic)."""
from __future__ import annotations

import re

from ..models import Claim, Evidence
from ..zones import parse_zone, strip_accents

SEVERITY_WORDS = {
    "major": [r"\bmajor\b", r"\bsevere\b", r"\bheavy\b", r"\bimportant", r"\bgrave", r"\btotal"],
    "minor": [r"\bminor\b", r"\blow speed\b", r"\bsmall\b", r"\blight\b", r"\bleger", r"\brayure"],
}


def run(claim: Claim) -> list[Evidence]:
    ref = claim.source_file or "claim.json"
    out: list[Evidence] = []
    if claim.incident_date:
        out.append(Evidence(
            evidence_id="ev-form-incident-date", source_type="form", source_ref=f"{ref}#/incident/date",
            claim=f"The declared incident date is {claim.incident_date}.", confidence=1.0,
            attributes={"kind": "incident_date", "incident_date": claim.incident_date}))
    if claim.incident_type:
        out.append(Evidence(
            evidence_id="ev-form-incident-type", source_type="form", source_ref=f"{ref}#/incident/type",
            claim=f"The declared incident type is '{claim.incident_type}'.", confidence=1.0,
            attributes={"kind": "incident_type", "incident_type": claim.incident_type}))
    if claim.declared_amount_eur is not None:
        out.append(Evidence(
            evidence_id="ev-form-declared-amount", source_type="form", source_ref=f"{ref}#/estimated_amount_eur",
            claim=f"The policyholder declares an amount of {claim.declared_amount_eur:g} EUR.", confidence=1.0,
            attributes={"kind": "declared_amount", "amount_eur": claim.declared_amount_eur}))
    if claim.policy_id:
        out.append(Evidence(
            evidence_id="ev-form-policy-id", source_type="form", source_ref=f"{ref}#/policy_id",
            claim=f"The claim refers to policy {claim.policy_id}.", confidence=1.0,
            attributes={"kind": "policy_ref", "policy_id": claim.policy_id}))
    if claim.description:
        t = strip_accents(claim.description)
        severity = next((s for s, pats in SEVERITY_WORDS.items() if any(re.search(p, t) for p in pats)), "unspecified")
        zone = parse_zone(claim.description)
        out.append(Evidence(
            evidence_id="ev-form-description", source_type="form", source_ref=f"{ref}#/incident/description",
            claim=f"Declared description: \"{claim.description}\" (zone {zone or 'unspecified'}, severity {severity}).",
            confidence=0.9,
            attributes={"kind": "description", "text": claim.description, "zone": zone, "severity": severity}))
    return out
