"""Consistency auditor: cross-modal checks (form vs document vs image vs policy). Deterministic."""
from __future__ import annotations

from datetime import date

from . import facts
from .models import Consistency, EvidenceStore, Issue
from .zones import compatible, is_bodywork, is_mechanical

SEVERITY_RANK = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}


def audit(store: EvidenceStore) -> Consistency:
    issues: list[Issue] = []
    f_date = facts.first(store, "incident_date")
    f_type = facts.first(store, "incident_type")
    f_amt = facts.first(store, "declared_amount")
    f_desc = facts.first(store, "description")
    d_amt = facts.first(store, "estimate_amount")
    d_date = facts.first(store, "estimate_date")
    d_zone = facts.first(store, "estimate_zone")
    imgs = facts.images(store)
    damaged = [i for i in imgs if i.attributes.get("damage_present") is True]

    # 1. estimate dated before the incident
    if f_date and d_date:
        if date.fromisoformat(d_date.attributes["estimate_date"]) < date.fromisoformat(f_date.attributes["incident_date"]):
            issues.append(Issue(code="estimate_predates_incident", severity="material",
                                message=f"Repair estimate dated {d_date.attributes['estimate_date']} precedes the "
                                        f"declared incident date {f_date.attributes['incident_date']}.",
                                evidence_ids=[d_date.evidence_id, f_date.evidence_id]))

    # 2. declared amount vs estimate amount
    if f_amt and d_amt and d_amt.attributes["amount_eur"] > 0:
        ratio = f_amt.attributes["amount_eur"] / d_amt.attributes["amount_eur"]
        if ratio > 1.5:
            issues.append(Issue(code="amount_mismatch", severity="material",
                                message=f"Declared amount {f_amt.attributes['amount_eur']:g} EUR vs estimate "
                                        f"{d_amt.attributes['amount_eur']:g} EUR (ratio {ratio:.2f}).",
                                evidence_ids=[f_amt.evidence_id, d_amt.evidence_id]))
        elif ratio > 1.1:  # declaring LESS than the estimate is not suspicious: the payout uses min(declared, estimate)
            issues.append(Issue(code="amount_gap", severity="minor",
                                message=f"Declared amount exceeds the estimate by {ratio - 1:.0%}.",
                                evidence_ids=[f_amt.evidence_id, d_amt.evidence_id]))

    # 2b. several repair estimates that disagree (C-03: evidence must be reasonable and consistent)
    ests = store.by_kind("estimate_amount")
    if len(ests) > 1:
        amounts = [e.attributes["amount_eur"] for e in ests]
        if max(amounts) > 1.1 * min(amounts):
            issues.append(Issue(code="conflicting_estimates", severity="minor",
                                message=f"{len(ests)} repair estimates with different totals "
                                        f"({', '.join(f'{a:g}' for a in amounts)} EUR).",
                                evidence_ids=[e.evidence_id for e in ests]))

    # 3. damage declared but no image shows damage
    known = [i for i in imgs if i.attributes.get("damage_present") is not None]
    if known and not damaged and f_type and f_type.attributes["incident_type"] != "mechanical_failure":
        issues.append(Issue(code="damage_not_visible", severity="minor",
                            message="Damage is declared but no submitted image shows damage.",
                            evidence_ids=[f_type.evidence_id] + [i.evidence_id for i in known]))

    # 4. zone checks: estimate vs damaged images, form vs estimate
    if d_zone:
        for img in damaged:
            if compatible(img.attributes["zone"], d_zone.attributes["zone"]) is False:
                issues.append(Issue(code="zone_mismatch", severity="minor",
                                    message=f"Damaged zone in {img.evidence_id} does not match the estimate zone.",
                                    evidence_ids=[img.evidence_id, d_zone.evidence_id]))
        if f_desc and compatible(f_desc.attributes["zone"], d_zone.attributes["zone"]) is False:
            img_conflict = [i for i in damaged if compatible(f_desc.attributes["zone"], i.attributes["zone"]) is False]
            if img_conflict:  # C-04: damage description contradicts both the estimate and the photos
                issues.append(Issue(code="declaration_contradicts_evidence", severity="material",
                                    message="The declared damage zone contradicts both the repair estimate and the "
                                            "damage photos.",
                                    evidence_ids=[f_desc.evidence_id, d_zone.evidence_id] +
                                                 [i.evidence_id for i in img_conflict]))
            else:
                issues.append(Issue(code="zone_mismatch", severity="minor",
                                    message="Zone in the declaration does not match the estimate zone.",
                                    evidence_ids=[f_desc.evidence_id, d_zone.evidence_id]))

    # 5. declared severity vs image severity
    #    (an image whose severity was not assessed is not evidence either way)
    rated = [i for i in damaged if i.attributes.get("severity") in SEVERITY_RANK]
    if f_desc and f_desc.attributes.get("severity") == "major" and rated:
        worst = max(SEVERITY_RANK[i.attributes["severity"]] for i in rated)
        if worst < SEVERITY_RANK["severe"]:
            issues.append(Issue(code="severity_mismatch", severity="minor",
                                message="Declaration describes major damage; images show at most moderate damage.",
                                evidence_ids=[f_desc.evidence_id] + [i.evidence_id for i in rated]))

    # 6. declared event vs content of the estimate (e.g. mechanical failure + bodywork quote)
    if f_type and d_zone:
        z = d_zone.attributes["zone"]
        itype = f_type.attributes["incident_type"]
        if (itype == "mechanical_failure" and is_bodywork(z) and not is_mechanical(z)) or \
           (itype == "collision" and is_mechanical(z) and not is_bodywork(z)):
            issues.append(Issue(code="estimate_event_mismatch", severity="minor",
                                message=f"Estimate content ({d_zone.attributes['text']}) does not match the declared "
                                        f"event '{itype}'.",
                                evidence_ids=[f_type.evidence_id, d_zone.evidence_id]))

    status = "inconsistent" if any(i.severity == "material" for i in issues) else ("ambiguous" if issues else "consistent")
    return Consistency(status=status, issues=[i.message for i in issues], issue_details=issues)
