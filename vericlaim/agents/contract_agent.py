"""Contract agent: policy lookup (dates, coverage, deductible) + clause retrieval (BM25) -> ev-policy-*, ev-contract-c-0x."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from ..models import Claim, Evidence, PipelineError, Policy

_TOKEN = re.compile(r"[a-z0-9_]+")
STOP = {"the", "a", "an", "is", "of", "and", "or", "to", "in", "when", "it", "be", "by", "not", "on", "for", "with", "from"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower().replace("_", " ")) if t not in STOP]


def parse_clauses(contract_md: str) -> list[dict]:
    """'## Clause C-01 - Title' sections -> [{clause_id, title, text}]."""
    out = []
    for m in re.finditer(r"^##\s*Clause\s+(C-\d+)\s*-\s*(.+?)\n(.*?)(?=^##\s|\Z)", contract_md, re.M | re.S):
        out.append({"clause_id": m.group(1), "title": m.group(2).strip(), "text": m.group(3).strip()})
    return out


def bm25_rank(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    toks = [tokenize(d) for d in docs]
    avgdl = sum(map(len, toks)) / max(len(toks), 1)
    df = Counter(t for d in toks for t in set(d))
    n = len(docs)
    scores = []
    for d in toks:
        tf = Counter(d)
        s = 0.0
        for q in tokenize(query):
            if q not in tf:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            s += idf * tf[q] * (k1 + 1) / (tf[q] + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(round(s, 4))
    return scores


def clause_evidence_id(clause_id: str) -> str:
    return f"ev-contract-{clause_id.lower()}"


def run(claim: Claim, policies: dict[str, Policy], contract_path: Path) -> tuple[list[Evidence], list[PipelineError]]:
    evs: list[Evidence] = []
    errs: list[PipelineError] = []
    pol = policies.get(claim.policy_id or "")
    if pol is None:
        errs.append(PipelineError(code="invalid_input", step="contract_agent",
                                  message=f"policy {claim.policy_id} not found in the policy register",
                                  ref=claim.policy_id))
    else:
        ref = f"policies.json#{pol.policy_id}"
        evs += [
            Evidence(evidence_id="ev-policy-period", source_type="contract", source_ref=ref,
                     claim=f"Policy {pol.policy_id} is effective from {pol.effective_from} to {pol.effective_to}.",
                     confidence=1.0, attributes={"kind": "policy_period", "effective_from": pol.effective_from,
                                                 "effective_to": pol.effective_to}),
            Evidence(evidence_id="ev-policy-coverage", source_type="contract", source_ref=ref,
                     claim=f"Policy {pol.policy_id} ({pol.product}) covers: {', '.join(pol.coverage)}.",
                     confidence=1.0, attributes={"kind": "policy_coverage", "coverage": pol.coverage}),
            Evidence(evidence_id="ev-policy-deductible", source_type="contract", source_ref=ref,
                     claim=f"Policy {pol.policy_id} has a deductible of {pol.deductible_eur:g} EUR.",
                     confidence=1.0, attributes={"kind": "policy_deductible", "deductible_eur": pol.deductible_eur}),
        ]

    try:
        clauses = parse_clauses(contract_path.read_text(encoding="utf-8"))
    except OSError as e:
        errs.append(PipelineError(code="extraction_failed", step="contract_agent", message=f"contract unreadable: {e}"))
        return evs, errs
    query = f"{claim.incident_type or ''} {claim.description} damage evidence"
    scores = bm25_rank(query, [f"{c['title']} {c['text']}" for c in clauses])
    ranked = sorted(range(len(clauses)), key=lambda i: -scores[i])
    for rank, i in enumerate(ranked, 1):
        c = clauses[i]
        evs.append(Evidence(
            evidence_id=clause_evidence_id(c["clause_id"]), source_type="contract",
            source_ref=f"{contract_path.name}#{c['clause_id']}",
            claim=f"Clause {c['clause_id']} - {c['title']}: {c['text']}", confidence=1.0,
            attributes={"kind": "clause", "clause_id": c["clause_id"], "title": c["title"],
                        "retrieval_score": scores[i], "retrieval_rank": rank}))
    return evs, errs
