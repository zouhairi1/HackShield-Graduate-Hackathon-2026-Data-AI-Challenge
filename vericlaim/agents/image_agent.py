"""Image agent: damage evidence from photos.

Perception order (first that succeeds):
  1. vision cache  data/vision-cache/<sha256>.json  (recorded Claude-vision outputs, replayable without a key)
  2. Claude vision (raster images, only if an API key / VERICLAIM_USE_CLAUDE=1 is configured)
  3. SVG annotation reader (synthetic starter-kit images: reads <title>/<desc>/<text> + red damage markers)
  4. fallback: image readable but not analysed -> damage unknown, low confidence -> human review
Every model output is validated with Pydantic; invalid output -> extraction_failed -> next fallback.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from ..models import Attachment, Evidence, PipelineError
from ..zones import parse_zone, strip_accents

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "vision-cache"
RASTER = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}
MAGIC = {b"\x89PNG": "png", b"\xff\xd8\xff": "jpeg", b"RIFF": "webp", b"GIF8": "gif"}

# usage log for cost reporting (filled by Claude calls)
USAGE_LOG: list[dict] = []


class ImageFinding(BaseModel):
    damage_present: Optional[bool]
    zone: str = Field(description="vehicle zone shown/damaged, e.g. 'front left door'")
    severity: Literal["none", "minor", "moderate", "severe", "unknown"]
    image_quality: Literal["good", "poor", "unusable"]
    confidence: float = Field(ge=0, le=1)
    description: str


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "img"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def claude_enabled() -> bool:
    return bool(os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("VERICLAIM_USE_CLAUDE") == "1")


def _claude_vision(path: Path) -> ImageFinding:
    import anthropic  # optional dependency

    key = os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
    model = os.getenv("LLM_MODEL") or "claude-opus-5-5"
    data = base64.standard_b64encode(path.read_bytes()).decode()
    schema = ImageFinding.model_json_schema()
    schema["additionalProperties"] = False
    t0 = time.perf_counter()
    resp = client.beta.messages.create(
        model=model,
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": RASTER[path.suffix.lower()], "data": data}},
            {"type": "text", "text": (
                "You are a vehicle-damage perception module for an insurance prototype. Describe only what is "
                "visible: is there body damage, on which zone of the vehicle, how severe, and is the photo usable. "
                "Do not guess; if unclear set damage_present to null and lower confidence.")},
        ]}],
    )
    USAGE_LOG.append({"file": path.name, "model": model, "input_tokens": resp.usage.input_tokens,
                      "output_tokens": resp.usage.output_tokens, "latency_s": time.perf_counter() - t0})
    if resp.stop_reason == "refusal":
        raise RuntimeError("model refused")
    text = next(b.text for b in resp.content if b.type == "text")
    return ImageFinding.model_validate_json(text)  # raises ValidationError on invalid output


def _svg_annotation(path: Path) -> ImageFinding:
    root = ET.fromstring(path.read_bytes())
    texts = " ".join((el.text or "") for el in root.iter() if el.tag.split("}")[-1] in {"title", "desc", "text"})
    t = strip_accents(texts)
    red_marker = any((el.get("fill") or "").lower() in {"#dc4b4b", "#ff0000", "red"} for el in root.iter())
    negated = bool(re.search(r"(aucun|sans|no|without) dommage|intact|no damage|aucun dommage", t))
    positive = bool(re.search(r"dommage|damage", t)) and not negated
    if negated and not red_marker:
        return ImageFinding(damage_present=False, zone=texts, severity="none", image_quality="good",
                            confidence=0.85, description="Annotation states no notable damage; no damage marker.")
    if positive and red_marker:
        return ImageFinding(damage_present=True, zone=texts, severity="moderate", image_quality="good",
                            confidence=0.85, description="Annotation and red damage marker agree on visible damage.")
    return ImageFinding(damage_present=None, zone=texts, severity="unknown", image_quality="poor",
                        confidence=0.4, description="Annotation and visual marker disagree or are missing.")


def _check_raster(path: Path) -> None:
    head = path.read_bytes()[:8]
    if not any(head.startswith(m) for m in MAGIC):
        raise ValueError("file is not a valid image (bad magic bytes)")


def analyse(att: Attachment) -> tuple[Optional[Evidence], list[PipelineError]]:
    path = Path(att.path)
    errs: list[PipelineError] = []
    ev_id = f"ev-image-{_slug(path.stem)}"
    ext = path.suffix.lower()
    finding: Optional[ImageFinding] = None
    provenance = ""

    try:
        if path.stat().st_size == 0:
            raise ValueError("empty file")
        if ext in RASTER:
            _check_raster(path)
    except (ValueError, OSError) as e:
        errs.append(PipelineError(code="low_quality", step="image_agent", message=str(e), ref=att.ref))
        return None, errs

    digest = sha256(path)
    cached = CACHE_DIR / f"{digest}.json"
    if cached.is_file():
        try:
            finding = ImageFinding.model_validate_json(cached.read_text(encoding="utf-8"))
            provenance = "cached-claude-vision"
        except ValidationError as e:
            errs.append(PipelineError(code="extraction_failed", step="image_agent",
                                      message=f"invalid cached output rejected: {e.error_count()} errors", ref=att.ref))

    if finding is None and ext in RASTER and claude_enabled():
        for attempt in range(2):  # one retry on invalid output
            try:
                finding = _claude_vision(path)
                provenance = "claude-vision"
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cached.write_text(finding.model_dump_json(indent=2), encoding="utf-8")
                break
            except Exception as e:  # API error, refusal, invalid JSON/schema
                errs.append(PipelineError(code="extraction_failed", step="image_agent",
                                          message=f"claude vision attempt {attempt + 1}: {type(e).__name__}: {e}"[:300],
                                          ref=att.ref))

    if finding is None and ext == ".svg":
        try:
            finding = _svg_annotation(path)
            provenance = "svg-annotation"
        except ET.ParseError as e:
            errs.append(PipelineError(code="low_quality", step="image_agent", message=f"unreadable SVG: {e}", ref=att.ref))
            return None, errs

    if finding is None:
        finding = ImageFinding(damage_present=None, zone="", severity="unknown", image_quality="good",
                               confidence=0.3, description="Image readable but no perception model available.")
        provenance = "fallback-no-model"

    if finding.image_quality == "unusable":
        errs.append(PipelineError(code="low_quality", step="image_agent", message="image unusable", ref=att.ref))
        return None, errs

    zone = parse_zone(finding.zone)
    status = {True: "shows damage", False: "shows no notable damage", None: "is inconclusive"}[finding.damage_present]
    ev = Evidence(
        evidence_id=ev_id, source_type="image", source_ref=f"{att.ref}#sha256={digest[:12]}",
        claim=f"Image {path.name} {status} (zone areas={zone['areas']} parts={zone['parts']}, "
              f"severity {finding.severity}). {finding.description}",
        confidence=finding.confidence, provenance=provenance,
        attributes={"kind": "image_finding", "damage_present": finding.damage_present, "zone": zone,
                    "severity": finding.severity, "image_quality": finding.image_quality})
    return ev, errs


def run(attachments: list[Attachment]) -> tuple[list[Evidence], list[PipelineError]]:
    evs, errs = [], []
    for att in attachments:
        if att.kind != "image" or not att.exists:
            continue
        ev, e = analyse(att)
        errs += e
        if ev and ev.evidence_id not in {x.evidence_id for x in evs}:
            evs.append(ev)
    return evs, errs
