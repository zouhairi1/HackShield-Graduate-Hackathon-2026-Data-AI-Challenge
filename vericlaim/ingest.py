"""Load and normalize claims (synthetic-dataset format and sample-claim format), validate input."""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from .models import Attachment, Claim, PipelineError, Policy

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}
DOC_EXT = {".pdf", ".txt"}


def _kind(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in DOC_EXT:
        return "document"
    return "unsupported"


def _infer_type(description: str) -> str | None:
    d = description.lower()
    if re.search(r"moteur|engine|mechanical|panne|breakdown", d):
        return "mechanical_failure"
    if re.search(r"choc|impact|collision|accroch|crash|rayure|scratch", d):
        return "collision"
    return None


class ClaimsFileError(ValueError):
    """The claims file itself cannot be used (missing, not JSON, wrong shape)."""


def load_claims(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise ClaimsFileError(f"claims file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ClaimsFileError(f"claims file is not valid JSON: {path} ({e})") from e
    claims = data if isinstance(data, list) else [data]
    if not all(isinstance(c, dict) for c in claims):
        raise ClaimsFileError(f"claims file must hold a claim object or a list of claim objects: {path}")
    return claims


def _declared_on(value: Any) -> date | None:
    """Day the claim was declared (ISO date or datetime), or None when absent or unreadable."""
    try:
        return date.fromisoformat(str(value)[:10]) if value else None
    except ValueError:
        return None


def normalize(raw: dict[str, Any], base_dir: Path) -> tuple[Claim, list[PipelineError]]:
    """Map either starter-kit format to a Claim. Returns validation errors (never raises on bad data)."""
    errors: list[PipelineError] = []

    def err(msg: str, ref: str | None = None) -> None:
        errors.append(PipelineError(code="invalid_input", step="ingest", message=msg, ref=ref))

    claim_id = str(raw.get("claim_id") or "UNKNOWN")
    if claim_id == "UNKNOWN":
        err("claim_id is missing")
    incident = raw.get("incident") or {}
    policy_id = raw.get("policy_id") or (raw.get("policy") or {}).get("policy_id")
    amount = raw.get("estimated_amount_eur", incident.get("estimated_amount_eur"))
    description = incident.get("description", "") or ""
    incident_type = incident.get("type") or _infer_type(description)
    incident_date = incident.get("date")

    if not policy_id:
        err("policy_id is missing")
    if not incident_date:
        err("incident date is missing", "incident.date")
    else:
        try:
            d = date.fromisoformat(incident_date)
        except (ValueError, TypeError):
            err(f"incident date '{incident_date}' is not ISO-8601", "incident.date")
            incident_date = None
        else:
            declared = _declared_on(raw.get("declared_at"))
            if declared and d > declared:
                err(f"incident date {incident_date} is after the declaration date {declared}", "incident.date")
                incident_date = None
    if amount is None:
        err("declared amount is missing")
    elif not isinstance(amount, (int, float)) or amount < 0:
        err(f"declared amount '{amount}' is invalid")
        amount = None
    if not incident_type:
        err("incident type is missing and could not be inferred", "incident.type")

    attachments: list[Attachment] = []
    for item in raw.get("attachments") or []:
        ref = item["path"] if isinstance(item, dict) else str(item)
        p = (base_dir / ref).resolve()
        kind = _kind(ref)
        att = Attachment(kind=kind, path=str(p), ref=ref, exists=p.is_file())
        if kind == "unsupported":
            err(f"unsupported attachment type: {ref}", ref)
        elif not att.exists:
            err(f"attachment not found: {ref}", ref)
        attachments.append(att)
    if not attachments:
        err("claim has no attachments")

    claim = Claim(
        claim_id=claim_id,
        policy_id=policy_id,
        incident_date=incident_date,
        incident_type=incident_type,
        description=description,
        declared_amount_eur=amount,
        attachments=attachments,
    )
    return claim, errors


def load_policies(path: str | Path) -> dict[str, Policy]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {p["policy_id"]: Policy(**p) for p in data}
