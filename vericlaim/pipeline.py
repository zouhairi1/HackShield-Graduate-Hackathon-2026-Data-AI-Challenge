"""Deterministic orchestrator: fixed graph, specialists in parallel, every failure becomes a state,
the graph always runs to the end. Writes evidence-store.json, decision.json, trace.json per claim."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from . import arbiter, citations, consistency, fraud
from .agents import contract_agent, document_agent, form_agent, image_agent
from .ingest import load_policies, normalize
from .models import Decision, Evidence, EvidenceStore, PipelineError

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICIES = REPO_ROOT / "data" / "synthetic-dataset" / "policies.json"
DEFAULT_CONTRACT = REPO_ROOT / "data" / "synthetic-dataset" / "contracts" / "auto-policy-synthetic.md"


def _timed(trace: list, step: str, fn: Callable[[], Any]) -> Any:
    t0 = time.perf_counter()
    status = "ok"
    try:
        return fn()
    except Exception as e:  # an agent crash never stops the pipeline
        status = f"crashed: {type(e).__name__}: {e}"
        return e
    finally:
        trace.append({"step": step, "status": status, "ms": round((time.perf_counter() - t0) * 1000, 2)})


def process(raw: dict, base_dir: Path, policies_path: Path = DEFAULT_POLICIES,
            contract_path: Path = DEFAULT_CONTRACT) -> tuple[EvidenceStore, Decision, dict]:
    t_start = time.perf_counter()
    trace: list[dict] = []
    usage_before = len(image_agent.USAGE_LOG)

    claim, errors = _timed(trace, "ingest", lambda: normalize(raw, base_dir))
    policies = load_policies(policies_path)
    store = EvidenceStore(claim_id=claim.claim_id, errors=list(errors))

    agents = {
        "form_agent": lambda: (form_agent.run(claim), []),
        "document_agent": lambda: document_agent.run(claim.attachments),
        "image_agent": lambda: image_agent.run(claim.attachments),
        "contract_agent": lambda: contract_agent.run(claim, policies, contract_path),
    }
    with ThreadPoolExecutor(max_workers=len(agents)) as pool:
        futures = {name: pool.submit(_timed, trace, name, fn) for name, fn in agents.items()}
        results = {name: f.result() for name, f in futures.items()}

    rejected_outputs = 0
    for name in agents:  # fixed order -> deterministic store
        res = results[name]
        if isinstance(res, Exception):
            store.errors.append(PipelineError(code="extraction_failed", step=name, message=str(res)[:300]))
            continue
        evs, errs = res
        store.errors += errs
        for ev in evs:
            try:
                store.add(Evidence.model_validate(ev.model_dump()))  # only validated evidence enters the store
            except Exception as e:
                rejected_outputs += 1
                store.errors.append(PipelineError(code="extraction_failed", step=name,
                                                  message=f"evidence rejected: {e}"[:300]))

    store.consistency = _timed(trace, "consistency", lambda: consistency.audit(store))
    store.fraud = _timed(trace, "fraud", lambda: fraud.score(store))
    blind = EvidenceStore.model_validate_json(store.model_dump_json())  # arbiter gets a detached copy, nothing else
    decision = _timed(trace, "arbiter", lambda: arbiter.decide(blind))
    decision, problems = _timed(trace, "citations", lambda: citations.enforce(decision, store))

    usage = image_agent.USAGE_LOG[usage_before:]
    meta = {
        "claim_id": claim.claim_id,
        "steps": sorted(trace, key=lambda s: list(["ingest", *agents, "consistency", "fraud", "arbiter",
                                                    "citations"]).index(s["step"])),
        "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
        "errors": [e.model_dump() for e in store.errors],
        "citation_problems": problems,
        "rejected_evidence": rejected_outputs,
        "llm_usage": usage,
        "image_provenance": {e.evidence_id: e.provenance for e in store.evidences if e.source_type == "image"},
    }
    return store, decision, meta


def write(out_dir: Path, store: EvidenceStore, decision: Decision, meta: dict) -> Path:
    d = out_dir / store.claim_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "evidence-store.json").write_text(store.model_dump_json(indent=2), encoding="utf-8")
    (d / "decision.json").write_text(decision.model_dump_json(indent=2), encoding="utf-8")
    (d / "trace.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d
