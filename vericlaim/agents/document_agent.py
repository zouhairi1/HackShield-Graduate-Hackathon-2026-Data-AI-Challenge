"""Document agent: reads repair estimates (.txt or real .pdf) into ev-pdf-* evidence."""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from ..models import Attachment, Evidence, PipelineError
from ..zones import parse_zone, strip_accents

FIELDS = {
    "amount": r"(?:montant total(?: ttc)?|total amount|total)\s*[:=]?\s*([0-9][0-9 .,]*)\s*(?:eur|€)",
    "date": r"(?:date du devis|estimate date|date)\s*[:=]?\s*(\d{4}-\d{2}-\d{2})",
    "zone": r"(?:zone|damaged area|parts?)\s*[:=]\s*(.+)",
    "reference": r"(?:reference|ref\.?)\s*[:=]\s*(\S+)",
    "vehicle": r"(?:vehicule|vehicle)\s*[:=]\s*(.+)",
}


class UnreadableDocument(Exception):
    pass


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    if not raw.strip():
        raise UnreadableDocument("empty file")
    if path.suffix.lower() == ".pdf" or raw[:5] == b"%PDF-":
        from pypdf import PdfReader  # lazy import

        try:
            text = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        except Exception as e:  # corrupted PDF
            raise UnreadableDocument(f"PDF parse error: {e}") from e
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise UnreadableDocument("not valid UTF-8 text") from e
    printable = sum(ch.isprintable() or ch.isspace() for ch in text) / max(len(text), 1)
    if len(text.strip()) < 10 or printable < 0.9:
        raise UnreadableDocument("no readable text")
    return text


def _amount(s: str) -> float:
    s = s.strip().replace(" ", "")
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    return float(s.replace(",", ""))


def run(attachments: list[Attachment]) -> tuple[list[Evidence], list[PipelineError]]:
    evs: list[Evidence] = []
    errs: list[PipelineError] = []
    docs = [a for a in attachments if a.kind == "document" and a.exists]
    for i, att in enumerate(docs):
        prefix = "ev-pdf-estimate" if i == 0 else f"ev-pdf-estimate{i + 1}"
        try:
            text = read_text(Path(att.path))
        except UnreadableDocument as e:
            errs.append(PipelineError(code="low_quality", step="document_agent", message=str(e), ref=att.ref))
            continue
        norm = strip_accents(text)
        found = {k: (m.group(1).strip() if (m := re.search(p, norm, re.I)) else None) for k, p in FIELDS.items()}
        is_estimate = bool(re.search(r"devis|estimate|quote", norm))
        if not is_estimate or not found["amount"]:
            errs.append(PipelineError(code="extraction_failed", step="document_agent",
                                      message="document is not a recognizable repair estimate", ref=att.ref))
            continue
        evs.append(Evidence(
            evidence_id=f"{prefix}-amount", source_type="pdf", source_ref=f"{att.ref}#total",
            claim=f"The repair estimate states a total of {_amount(found['amount']):g} EUR.", confidence=0.97,
            attributes={"kind": "estimate_amount", "amount_eur": _amount(found["amount"]),
                        "reference": found["reference"]}))
        if found["date"]:
            try:
                date.fromisoformat(found["date"])
                evs.append(Evidence(
                    evidence_id=f"{prefix}-date", source_type="pdf", source_ref=f"{att.ref}#date",
                    claim=f"The repair estimate is dated {found['date']}.", confidence=0.97,
                    attributes={"kind": "estimate_date", "estimate_date": found["date"]}))
            except ValueError:
                errs.append(PipelineError(code="extraction_failed", step="document_agent",
                                          message=f"bad estimate date {found['date']}", ref=att.ref))
        if found["zone"]:
            # keep original (accented) wording for display
            m = re.search(FIELDS["zone"], text, re.I) or re.search(FIELDS["zone"], norm, re.I)
            zone_text = m.group(1).strip() if m else found["zone"]
            evs.append(Evidence(
                evidence_id=f"{prefix}-zone", source_type="pdf", source_ref=f"{att.ref}#zone",
                claim=f"The repair estimate covers: {zone_text}.", confidence=0.95,
                attributes={"kind": "estimate_zone", "text": zone_text, "zone": parse_zone(zone_text)}))
    return evs, errs
