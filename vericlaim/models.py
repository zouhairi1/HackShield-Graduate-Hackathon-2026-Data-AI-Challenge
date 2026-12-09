"""Pydantic data contracts. Compatible with contracts/evidence-store.schema.json
(only additive fields: provenance, signal_details, issue_details, risk, status, errors)."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

EVIDENCE_ID_PATTERN = r"^ev-[a-z0-9-]+$"

ErrorCode = Literal[
    "invalid_input", "low_quality", "extraction_failed", "citation_invalid", "needs_human_review"
]


class PipelineError(BaseModel):
    code: ErrorCode
    step: str
    message: str
    ref: Optional[str] = None


class Attachment(BaseModel):
    kind: Literal["image", "document", "unsupported"]
    path: str  # absolute path
    ref: str  # path as written in the claim file
    exists: bool


class Claim(BaseModel):
    """Normalized claim (both starter-kit formats map to this)."""

    claim_id: str
    policy_id: Optional[str] = None
    incident_date: Optional[str] = None
    incident_type: Optional[str] = None
    description: str = ""
    declared_amount_eur: Optional[float] = None
    attachments: list[Attachment] = Field(default_factory=list)
    source_file: str = ""


class Policy(BaseModel):
    policy_id: str
    product: str = ""
    effective_from: str
    effective_to: str
    coverage: list[str]
    deductible_eur: float


class Evidence(BaseModel):
    evidence_id: str = Field(pattern=EVIDENCE_ID_PATTERN)
    source_type: Literal["form", "image", "pdf", "audio", "contract"]
    source_ref: str = ""
    claim: str
    confidence: float = Field(ge=0, le=1)
    attributes: dict[str, Any] = Field(default_factory=dict)
    provenance: str = "deterministic"


class FraudSignal(BaseModel):
    code: str
    signal: str
    weight: float
    evidence_ids: list[str]
    informational: bool = False


class Fraud(BaseModel):
    score: float = Field(ge=0, le=1)
    signals: list[str] = Field(default_factory=list)  # schema-compatible strings
    risk: Literal["low", "medium", "high", "unknown"] = "low"
    signal_details: list[FraudSignal] = Field(default_factory=list)


class Issue(BaseModel):
    code: str
    message: str
    severity: Literal["material", "minor"]
    evidence_ids: list[str]


class Consistency(BaseModel):
    status: Literal["consistent", "ambiguous", "inconsistent"] = "consistent"
    issues: list[str] = Field(default_factory=list)
    issue_details: list[Issue] = Field(default_factory=list)


class EvidenceStore(BaseModel):
    claim_id: str
    domain: Literal["auto"] = "auto"
    evidences: list[Evidence] = Field(default_factory=list)
    fraud: Fraud = Field(default_factory=lambda: Fraud(score=0.0))
    consistency: Consistency = Field(default_factory=Consistency)
    errors: list[PipelineError] = Field(default_factory=list)

    def get(self, evidence_id: str) -> Optional[Evidence]:
        return next((e for e in self.evidences if e.evidence_id == evidence_id), None)

    def ids(self) -> set[str]:
        return {e.evidence_id for e in self.evidences}

    def by_kind(self, kind: str) -> list[Evidence]:
        return [e for e in self.evidences if e.attributes.get("kind") == kind]

    def add(self, ev: Evidence) -> None:
        if ev.evidence_id in self.ids():
            raise ValueError(f"duplicate evidence id {ev.evidence_id}")
        self.evidences.append(ev)


class Citations(BaseModel):
    evidence_ids: list[str] = Field(default_factory=list)
    clause_ids: list[str] = Field(default_factory=list)


class Decision(BaseModel):
    claim_id: str
    decision: Literal["covered", "not_covered", "undetermined"]
    route: Literal["automatic", "human_review", "fraud_review"]
    rule: str
    fraud_score: float
    fraud_risk: Literal["low", "medium", "high", "unknown"]
    fraud_signals: list[FraudSignal] = Field(default_factory=list)
    eligible_amount_eur: Optional[float] = None
    citations: Citations
    confidence: float = Field(ge=0, le=1)
    needs_human_review: bool
    explanation: str
    status: Literal["accepted", "rejected"] = "accepted"
    errors: list[PipelineError] = Field(default_factory=list)
