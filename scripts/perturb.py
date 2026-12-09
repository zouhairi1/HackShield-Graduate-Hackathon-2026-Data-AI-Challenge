"""Synthetic perturbation generator -> data/perturbed/{claims.json, expected.json, files/}.

Labels are derived from the SPECIFICATION of each perturbation (what a correct system must do),
written independently of the pipeline code - they are never produced by running the pipeline.
Usage: python scripts/perturb.py
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "synthetic-dataset"
OUT = ROOT / "data" / "perturbed"
SAMPLE = "../sample-claim/"
IMG_DMG, IMG_FRONT, IMG_REAR, EST = (SAMPLE + "damage-left-side.svg", SAMPLE + "damage-front-bumper.svg",
                                     SAMPLE + "damage-rear-view.svg", SAMPLE + "repair-estimate.txt")
# policy -> (deductible, period)
POL = {"POL-SYN-AUTO-001": 300, "POL-SYN-AUTO-002": 500, "POL-SYN-AUTO-003": 750}


def base(cid: str, policy="POL-SYN-AUTO-001", date="2026-11-17", typ="collision",
         desc="Lateral impact on the left front door while parking.", amount=1850, atts=(IMG_DMG, EST)) -> dict:
    return {"claim_id": cid, "policy_id": policy,
            "incident": {"date": date, "type": typ, "description": desc},
            "estimated_amount_eur": amount, "attachments": list(atts), "reported_by": "policyholder"}


def exp(decision, route, clauses, fraud_suspicious, amount=None, family=""):
    return {"coverage_decision": decision, "route": route, "required_citations": clauses,
            "fraud_suspicious": fraud_suspicious, "eligible_amount_eur": amount, "family": family}


def build() -> tuple[list[dict], dict]:
    claims, labels = [], {}
    files = OUT / "files"
    files.mkdir(parents=True, exist_ok=True)
    (files / "corrupted.png").write_bytes(b"\x00\x01garbage-not-an-image" * 10)
    (files / "empty-estimate.txt").write_bytes(b"")
    (files / "binary-estimate.txt").write_bytes(bytes(range(256)) * 4)
    (files / "broken.svg").write_text("<svg><title>broken", encoding="utf-8")
    (files / "claim-form.docx").write_bytes(b"PK\x03\x04 fake docx")
    (files / "invoice.txt").write_text("FACTURE CARBURANT\nStation fictive\nLitres: 40\n", encoding="utf-8")

    def add(c, e):
        claims.append(c)
        labels[c["claim_id"]] = e

    n = 0

    def cid():
        nonlocal n
        n += 1
        return f"CLM-PRT-{n:03d}"

    # A. clean covered claims across policies/dates/amounts (true negatives for fraud)
    for pol, ded in POL.items():
        for date in ["2026-07-10", "2026-09-02", "2026-11-17"]:
            for amt in [1850, 1900]:  # 1900: within 10% of the 1850 estimate
                if date > "2026-11-18":
                    continue
                add(base(cid(), pol, date, amount=amt),
                    exp("covered", "automatic", ["C-01", "C-05"], False, min(amt, 1850) - ded, "clean_covered"))
    # B. incident outside the policy period
    for pol, date in [("POL-SYN-AUTO-001", "2025-12-20"), ("POL-SYN-AUTO-003", "2026-05-15"),
                      ("POL-SYN-AUTO-002", "2027-01-05")]:
        add(base(cid(), pol, date), exp("not_covered", "automatic", ["C-01"], False, family="outside_period"))
    # C. excluded event types / policies without collision coverage
    for pol in ["POL-SYN-AUTO-001", "POL-SYN-AUTO-003"]:
        add(base(cid(), pol, typ="mechanical_failure", desc="Engine failure without a collision.", atts=(EST,)),
            exp("not_covered", "automatic", ["C-02"], False, family="excluded_type"))
    for date in ["2026-08-01", "2026-11-17"]:
        # label revised 2026-12-09: C-02 is specific to mechanical failure; an event outside the policy's
        # guarantees is not covered under C-01 (same reading as the independent held-out label HO-008)
        add(base(cid(), "POL-SYN-AUTO-004", date), exp("not_covered", "automatic", ["C-01"], False,
                                                       family="no_collision_coverage"))
    # D. missing / unusable evidence -> human review
    for atts, fam in [((IMG_DMG,), "missing_estimate"), ((EST,), "missing_image"),
                      ((IMG_DMG, "files/../does-not-exist.txt"), "missing_file"),
                      ((IMG_DMG, "../perturbed/files/empty-estimate.txt"), "empty_document"),
                      ((IMG_DMG, "../perturbed/files/binary-estimate.txt"), "corrupted_document"),
                      (("../perturbed/files/corrupted.png", EST), "corrupted_image"),
                      (("../perturbed/files/broken.svg", EST), "corrupted_svg"),
                      ((IMG_DMG, "../perturbed/files/claim-form.docx"), "unsupported_type"),
                      ((IMG_DMG, "../perturbed/files/invoice.txt"), "wrong_document")]:
        add(base(cid(), atts=atts), exp("undetermined", "human_review", ["C-03"], False, family=fam))
    # E. images that do not show the declared damage -> human review
    for atts in [(IMG_FRONT, EST), (IMG_REAR, EST), (IMG_FRONT, IMG_REAR, EST)]:
        add(base(cid(), atts=atts), exp("undetermined", "human_review", ["C-03"], False, family="damage_not_visible"))
    # F. unknown policy -> human review
    add(base(cid(), "POL-DOES-NOT-EXIST"), exp("undetermined", "human_review", ["C-03"], False,
                                               family="unknown_policy"))
    # G. injected contradictions -> fraud review (fraud positives)
    for pol in POL:
        add(base(cid(), pol, amount=7400), exp("undetermined", "fraud_review", ["C-01", "C-04"], True,
                                               family="inflated_amount"))
        add(base(cid(), pol, date="2026-11-24"), exp("undetermined", "fraud_review", ["C-01", "C-04"], True,
                                                     family="estimate_predates_incident"))
        add(base(cid(), pol, date="2026-11-26", amount=6100,
                 desc="Major damage reported after an alleged overnight incident."),
            exp("undetermined", "fraud_review", ["C-01", "C-04"], True, family="combined_contradictions"))
    # H. hard cases (subtle signals; expected = human review, fraud-suspicious)
    # label revised 2026-12-09: declaration contradicts both estimate and photo = material contradiction (C-04)
    add(base(cid(), desc="Rear impact while parked.", atts=(IMG_DMG, EST)),
        exp("undetermined", "fraud_review", ["C-01", "C-04"], True, family="zone_contradiction"))
    add(base(cid(), amount=2200), exp("undetermined", "human_review", ["C-03"], False, family="amount_gap"))
    return claims, labels


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    claims, labels = build()
    (OUT / "claims.json").write_text(json.dumps(claims, indent=2), encoding="utf-8")
    (OUT / "expected.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    fams = {}
    for v in labels.values():
        fams[v["family"]] = fams.get(v["family"], 0) + 1
    print(f"{len(claims)} perturbed claims written to {OUT}")
    for k, v in fams.items():
        print(f"  {k:<28}{v}")


if __name__ == "__main__":
    main()
