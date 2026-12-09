"""Read-only helpers over the EvidenceStore. Used by consistency, fraud and the blind arbiter
(none of them ever touch raw files)."""
from __future__ import annotations

from datetime import date
from typing import Optional

from .models import Evidence, EvidenceStore

# incident type -> coverage line required in the policy (None = excluded by clause C-02)
REQUIRED_COVERAGE = {
    "collision": "collision_damage",
    "theft": "theft",
    "glass": "glass",
    "glass_breakage": "glass",
    "mechanical_failure": None,
}


def first(store: EvidenceStore, kind: str) -> Optional[Evidence]:
    return next((e for e in store.evidences if e.attributes.get("kind") == kind), None)


def images(store: EvidenceStore) -> list[Evidence]:
    return store.by_kind("image_finding")


def incident_date(store: EvidenceStore) -> Optional[date]:
    e = first(store, "incident_date")
    return date.fromisoformat(e.attributes["incident_date"]) if e else None


def period_status(store: EvidenceStore) -> str:
    """inside | outside | unknown"""
    d, p = incident_date(store), first(store, "policy_period")
    if not d or not p:
        return "unknown"
    lo, hi = date.fromisoformat(p.attributes["effective_from"]), date.fromisoformat(p.attributes["effective_to"])
    return "inside" if lo <= d <= hi else "outside"


def coverage_status(store: EvidenceStore) -> str:
    """covered_type | excluded | unknown"""
    t, c = first(store, "incident_type"), first(store, "policy_coverage")
    if not t or not c:
        return "unknown"
    itype = t.attributes["incident_type"]
    if itype not in REQUIRED_COVERAGE:
        return "unknown"
    need = REQUIRED_COVERAGE[itype]
    return "covered_type" if need and need in c.attributes["coverage"] else "excluded"


def no_payment_at_stake(store: EvidenceStore) -> bool:
    return coverage_status(store) == "excluded" or period_status(store) == "outside"


def key_evidence_missing(store: EvidenceStore) -> list[str]:
    missing = []
    if not first(store, "estimate_amount"):
        missing.append("repair estimate")
    if not images(store):
        missing.append("usable damage image")
    return missing
