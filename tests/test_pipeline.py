import json
import shutil
from pathlib import Path

import pytest

from vericlaim import arbiter
from vericlaim.agents import image_agent
from vericlaim.citations import enforce, validate
from vericlaim.ingest import load_claims
from vericlaim.models import Evidence, EvidenceStore
from vericlaim.pipeline import process

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data" / "synthetic-dataset"
EXPECTED = {x["claim_id"]: x for x in json.loads((SYN / "expected-results.json").read_text(encoding="utf-8"))}


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """Tests must pass without an API key (judges' machines)."""
    for k in ["LLM_API_KEY", "ANTHROPIC_API_KEY", "NVIDIA_API_KEY", "VERICLAIM_USE_CLAUDE"]:
        monkeypatch.delenv(k, raising=False)


def run(claim_id=None, raw=None, base=SYN):
    if raw is None:
        raw = next(c for c in load_claims(SYN / "claims.json") if c["claim_id"] == claim_id)
    return process(raw, base)


# ---------- the 4 required cases ----------
@pytest.mark.parametrize("cid", sorted(EXPECTED))
def test_required_case(cid):
    store, dec, _ = run(cid)
    exp = EXPECTED[cid]
    assert dec.decision == exp["coverage_decision"]
    assert dec.route == exp["route"]
    assert dec.fraud_risk == exp["fraud_risk"]
    assert set(exp["required_citations"]) <= set(dec.citations.clause_ids)
    assert dec.status == "accepted"
    assert validate(dec, store) == []


def test_case_001_deductible_applied():
    _, dec, _ = run("CLM-SYN-001")
    assert dec.eligible_amount_eur == 1550
    assert not dec.needs_human_review


def test_case_003_no_accusation():
    _, dec, _ = run("CLM-SYN-003")
    assert "not proof" in dec.explanation
    assert "fraud detected" not in dec.explanation.lower()
    assert {s.code for s in dec.fraud_signals} >= {"estimate_predates_incident", "amount_mismatch"}


def test_case_004_mismatch_recorded_but_informational():
    _, dec, _ = run("CLM-SYN-004")
    assert dec.fraud_signals and all(s.informational for s in dec.fraud_signals)


# ---------- perturbations ----------
def base_claim():
    return json.loads(json.dumps(next(c for c in load_claims(SYN / "claims.json") if c["claim_id"] == "CLM-SYN-001")))


def test_missing_attachment_file():
    raw = base_claim()
    raw["attachments"][1] = "../sample-claim/missing-estimate.txt"
    store, dec, _ = run(raw=raw)
    assert dec.route == "human_review" and "C-03" in dec.citations.clause_ids
    assert any(e.code == "invalid_input" for e in store.errors)


def test_no_attachments_rule():
    """No documents: never paid automatically; refused automatically only when the form + policy alone prove it."""
    raw = base_claim()
    raw["attachments"] = []
    _, dec, _ = run(raw=raw)
    assert dec.route == "human_review" and dec.decision != "covered"
    raw["incident"]["date"] = "2020-01-01"
    _, dec, _ = run(raw=raw)
    assert (dec.rule, dec.decision, dec.route) == ("D2", "not_covered", "automatic")


def test_incident_after_declaration_is_invalid_input():
    raw = base_claim()
    raw["declared_at"] = "2026-06-01T10:00:00Z"
    raw["incident"]["date"] = "2030-06-01"
    store, dec, _ = run(raw=raw)
    assert dec.rule == "D1" and dec.route == "human_review"
    assert any(e.code == "invalid_input" and "after the declaration date" in e.message for e in store.errors)


@pytest.mark.parametrize("content", [None, "{not json", "[1, 2]"])
def test_cli_bad_claims_file_clean_error(tmp_path, content):
    import subprocess
    import sys
    f = tmp_path / "claims.json"
    if content is not None:
        f.write_text(content, encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "vericlaim", "run", str(f), "--out", str(tmp_path / "out")],
                       capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 2 and r.stderr.startswith("error:") and "Traceback" not in r.stderr


def test_date_outside_policy_period():
    raw = base_claim()
    raw["incident"]["date"] = "2027-02-01"
    _, dec, _ = run(raw=raw)
    assert (dec.decision, dec.route, dec.rule) == ("not_covered", "automatic", "D2")


def test_unreadable_document(tmp_path):
    shutil.copy(ROOT / "data/sample-claim/damage-left-side.svg", tmp_path / "img.svg")
    (tmp_path / "estimate.txt").write_bytes(bytes(range(256)) * 3)
    raw = base_claim()
    raw["attachments"] = ["img.svg", "estimate.txt"]
    store, dec, _ = run(raw=raw, base=tmp_path)
    assert dec.route == "human_review"
    assert any(e.code == "low_quality" for e in store.errors)


def test_corrupted_image(tmp_path):
    (tmp_path / "photo.png").write_bytes(b"not a png at all")
    shutil.copy(ROOT / "data/sample-claim/repair-estimate.txt", tmp_path / "estimate.txt")
    raw = base_claim()
    raw["attachments"] = ["photo.png", "estimate.txt"]
    store, dec, _ = run(raw=raw, base=tmp_path)
    assert dec.route == "human_review"
    assert any(e.code == "low_quality" and e.step == "image_agent" for e in store.errors)


def test_raster_without_model_never_auto_approved(tmp_path):
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    shutil.copy(ROOT / "data/sample-claim/repair-estimate.txt", tmp_path / "estimate.txt")
    raw = base_claim()
    raw["attachments"] = ["photo.png", "estimate.txt"]
    _, dec, meta = run(raw=raw, base=tmp_path)
    assert dec.route == "human_review"
    assert list(meta["image_provenance"].values()) == ["fallback-no-model"]


def test_invalid_model_output_rejected(tmp_path, monkeypatch):
    """A cached/model output that does not match the schema is rejected and logged, never used."""
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x01" * 64)
    monkeypatch.setattr(image_agent, "CACHE_DIR", tmp_path / "cache")
    (tmp_path / "cache").mkdir()
    digest = image_agent.sha256(tmp_path / "photo.png")
    (tmp_path / "cache" / f"{digest}.json").write_text('{"damage_present": "maybe", "confidence": 7}')
    shutil.copy(ROOT / "data/sample-claim/repair-estimate.txt", tmp_path / "estimate.txt")
    raw = base_claim()
    raw["attachments"] = ["photo.png", "estimate.txt"]
    store, dec, _ = run(raw=raw, base=tmp_path)
    assert any(e.code == "extraction_failed" and "rejected" in e.message for e in store.errors)
    assert dec.route == "human_review"


def test_cached_vision_is_replayed(tmp_path, monkeypatch):
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x02" * 64)
    monkeypatch.setattr(image_agent, "CACHE_DIR", tmp_path / "cache")
    (tmp_path / "cache").mkdir()
    digest = image_agent.sha256(tmp_path / "photo.png")
    (tmp_path / "cache" / f"{digest}.json").write_text(json.dumps({
        "damage_present": True, "zone": "front left door", "severity": "moderate", "image_quality": "good",
        "confidence": 0.9, "description": "dent on the front left door"}))
    shutil.copy(ROOT / "data/sample-claim/repair-estimate.txt", tmp_path / "estimate.txt")
    raw = base_claim()
    raw["attachments"] = ["photo.png", "estimate.txt"]
    _, dec, meta = run(raw=raw, base=tmp_path)
    assert list(meta["image_provenance"].values()) == ["cached-vision"]
    assert dec.decision == "covered" and dec.eligible_amount_eur == 1550


# ---------- traceability ----------
def test_invented_citation_rejected():
    store, dec, _ = run("CLM-SYN-001")
    bad = dec.model_copy(deep=True)
    bad.citations.evidence_ids.append("ev-pdf-invented-proof")
    out, problems = enforce(bad, store)
    assert problems and out.status == "rejected" and out.route == "human_review"
    assert any(e.code == "citation_invalid" for e in out.errors)


def test_invented_clause_rejected():
    store, dec, _ = run("CLM-SYN-001")
    bad = dec.model_copy(deep=True)
    bad.citations.clause_ids.append("C-99")
    assert any("C-99" in p for p in validate(bad, store))


def test_unsupported_amount_rejected():
    store, dec, _ = run("CLM-SYN-001")
    bad = dec.model_copy(deep=True)
    bad.eligible_amount_eur = 1850
    assert any("not supported" in p for p in validate(bad, store))


def test_covered_must_cite_declared_amount():
    """D7 pays min(declared, estimate) - deductible: the declared amount must be cited, not read behind the citations."""
    store, dec, _ = run("CLM-SYN-001")
    assert "ev-form-declared-amount" in dec.citations.evidence_ids
    bad = dec.model_copy(deep=True)
    bad.citations.evidence_ids.remove("ev-form-declared-amount")
    bad.explanation = bad.explanation.replace(" [ev-form-declared-amount]", "")
    assert any("declared_amount" in p for p in validate(bad, store))


def test_blind_arbiter_same_decision_without_raw_files(tmp_path):
    """Run the arbiter on a serialized EvidenceStore after the raw files are gone."""
    sample = ROOT / "data" / "sample-claim"
    copy = tmp_path / "sample-claim"
    shutil.copytree(sample, copy)
    (tmp_path / "ds").mkdir()
    raw = base_claim()
    store, dec, _ = run(raw=raw, base=tmp_path / "ds")
    serialized = store.model_dump_json()
    shutil.rmtree(copy)  # raw evidence no longer exists
    dec2 = arbiter.decide(EvidenceStore.model_validate_json(serialized))
    assert (dec2.decision, dec2.route, dec2.eligible_amount_eur) == (dec.decision, dec.route, dec.eligible_amount_eur)


def test_arbiter_signature_is_blind():
    import inspect
    assert list(inspect.signature(arbiter.decide).parameters) == ["store"]


def test_evidence_store_matches_starter_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "contracts/evidence-store.schema.json").read_text(encoding="utf-8"))
    for cid in EXPECTED:
        store, _, _ = run(cid)
        jsonschema.validate(json.loads(store.model_dump_json()), schema)


def test_claim_and_decision_match_exported_schemas():
    """contracts/claim.schema.json and decision.schema.json (scripts/export_schemas.py) describe real outputs."""
    jsonschema = pytest.importorskip("jsonschema")
    from vericlaim.ingest import normalize
    claim_schema = json.loads((ROOT / "contracts/claim.schema.json").read_text(encoding="utf-8"))
    decision_schema = json.loads((ROOT / "contracts/decision.schema.json").read_text(encoding="utf-8"))
    for raw in load_claims(SYN / "claims.json"):
        claim, _ = normalize(raw, SYN)
        jsonschema.validate(json.loads(claim.model_dump_json()), claim_schema)
        _, dec, _ = process(raw, SYN)
        jsonschema.validate(json.loads(dec.model_dump_json()), decision_schema)
    example = json.loads((ROOT / "results/example-decision.json").read_text(encoding="utf-8"))
    jsonschema.validate(example, decision_schema)


def test_bad_evidence_id_rejected_by_contract():
    with pytest.raises(Exception):
        Evidence(evidence_id="Bad Id", source_type="form", claim="x", confidence=1)


# ---------- NVIDIA / Kimi provider (mocked HTTP, no key needed) ----------
class _FakeResp:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


def _nvidia_setup(tmp_path, monkeypatch, content, status=200):
    import requests
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x03" * 64)
    shutil.copy(ROOT / "data/sample-claim/repair-estimate.txt", tmp_path / "estimate.txt")
    monkeypatch.setattr(image_agent, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setenv("VISION_PROVIDER", "nvidia")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("VERICLAIM_NO_SLEEP", "1")
    body = {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 900, "completion_tokens": 80}}
    monkeypatch.setattr(requests, "post", lambda *a, **k: _FakeResp(status, body))
    raw = base_claim()
    raw["attachments"] = ["photo.png", "estimate.txt"]
    return run(raw=raw, base=tmp_path)


def test_nvidia_provider_valid_json_in_fences(tmp_path, monkeypatch):
    content = 'Here is the result:\n```json\n{"damage_present": true, "zone": "front left door", "severity": ' \
              '"moderate", "image_quality": "good", "confidence": 0.9, "description": "dent"}\n```'
    _, dec, meta = _nvidia_setup(tmp_path, monkeypatch, content)
    assert list(meta["image_provenance"].values()) == ["nvidia-kimi-k3.1-pro"]
    assert dec.decision == "covered" and dec.eligible_amount_eur == 1550
    assert meta["llm_usage"][0]["input_tokens"] == 900


def test_nvidia_provider_invalid_output_falls_back(tmp_path, monkeypatch):
    store, dec, _ = _nvidia_setup(tmp_path, monkeypatch, "I think there is a dent somewhere.")
    assert sum(e.code == "extraction_failed" for e in store.errors) == 2  # first try + one retry
    assert dec.route == "human_review"


def test_nvidia_provider_http_error(tmp_path, monkeypatch):
    store, dec, _ = _nvidia_setup(tmp_path, monkeypatch, "", status=401)
    assert any("HTTP 401" in e.message for e in store.errors)
    assert dec.route == "human_review"


# ---------- regression tests for the held-out fixes (2026-12-09) ----------
def _variant(**changes):
    raw = base_claim()
    for k, v in changes.items():
        if k == "attachments":
            raw["attachments"] = v
        elif k in ("date", "description", "type"):
            raw["incident"][k] = v
        else:
            raw[k] = v
    return raw


def test_declared_lower_than_estimate_is_not_ambiguous():
    _, dec, _ = run(raw=_variant(estimated_amount_eur=1500))
    assert dec.decision == "covered" and dec.eligible_amount_eur == 1200  # min(1500, 1850) - 300


def test_frontal_declaration_vs_lateral_evidence_goes_to_fraud_review():
    _, dec, _ = run(raw=_variant(description="Front impact against a pole at low speed."))
    assert dec.route == "fraud_review"
    assert any(s.code == "declaration_contradicts_evidence" for s in dec.fraud_signals)


def test_very_early_claim_goes_to_fraud_review():
    raw = _variant(policy_id="POL-SYN-AUTO-003", date="2026-06-03")
    raw["attachments"] = ["../team-cases/files/DAMAGE-LEFT.PNG", "../team-cases/files/estimate-2026-06-07.txt"]
    _, dec, _ = run(raw=raw)
    assert dec.route == "fraud_review"
    assert any(s.code == "very_early_claim" for s in dec.fraud_signals)


def test_conflicting_estimates_go_to_human_review():
    raw = _variant()
    raw["attachments"].append("../team-cases/files/estimate-second.txt")
    store, dec, _ = run(raw=raw)
    assert dec.route == "human_review"
    assert any(i.code == "conflicting_estimates" for i in store.consistency.issue_details)


def test_uncovered_non_mechanical_event_cites_c01():
    _, dec, _ = run(raw=_variant(type="theft", policy_id="POL-SYN-AUTO-003", date="2026-10-20"))
    assert dec.decision == "not_covered" and dec.citations.clause_ids == ["C-01"]


def test_unassessed_image_severity_is_not_a_fraud_signal(tmp_path, monkeypatch):
    raw = json.loads(json.dumps(next(c for c in load_claims(SYN.parent / "synthetic-dataset-png" / "claims.json")
                                     if c["claim_id"] == "CLM-SYN-003")))
    _, dec, _ = run(raw=raw, base=SYN.parent / "synthetic-dataset-png")
    assert dec.route == "fraud_review"
    assert "severity_mismatch" not in [s.code for s in dec.fraud_signals]
