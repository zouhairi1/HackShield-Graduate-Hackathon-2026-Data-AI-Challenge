"""Bilingual (EN/FR) vehicle-zone lexicon so that form (EN), estimate (FR) and image labels can be compared."""
from __future__ import annotations

import re
import unicodedata

# canonical token -> patterns (accents stripped, lowercase)
_AREAS = {
    "left": [r"\bleft\b", r"\bgauche\b"],
    "right": [r"\bright\b", r"\bdroite?\b"],
    "front": [r"\bfront\b", r"\bavant\b"],
    "rear": [r"\brear\b", r"\bback\b", r"\barriere\b"],
    "side": [r"\blateral\b", r"\bside\b", r"\bcote\b"],
}
_PARTS = {
    "door": [r"\bdoor\b", r"\bportiere\b", r"\bporte\b"],
    "fender": [r"\bfender\b", r"\bwing\b", r"\baile\b"],
    "bumper": [r"\bbumper\b", r"\bpare-chocs?\b"],
    "hood": [r"\bhood\b", r"\bbonnet\b", r"\bcapot\b"],
    "trunk": [r"\btrunk\b", r"\bcoffre\b", r"\bhayon\b"],
    "glass": [r"\bwindshield\b", r"\bglass\b", r"\bpare-brise\b", r"\bvitre\b"],
    "body": [r"\bbody\b", r"\bcarrosserie\b"],
    "engine": [r"\bengine\b", r"\bmoteur\b", r"\bgearbox\b", r"\bboite de vitesses\b"],
}
BODY_PARTS = {"door", "fender", "bumper", "hood", "trunk", "glass", "body"}


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn").lower()


def parse_zone(text: str) -> dict[str, list[str]]:
    t = strip_accents(text or "")
    areas = sorted({k for k, pats in _AREAS.items() if any(re.search(p, t) for p in pats)})
    parts = sorted({k for k, pats in _PARTS.items() if any(re.search(p, t) for p in pats)})
    return {"areas": areas, "parts": parts}


def _sides(z: dict) -> set[str]:
    a = set(z.get("areas", []))
    s = a & {"left", "right"}
    if not s and "side" in a:
        s = {"left", "right"}  # "lateral" without a side matches either
    return s


def _ends(z: dict) -> set[str]:
    return set(z.get("areas", [])) & {"front", "rear"}


def compatible(a: dict, b: dict) -> bool | None:
    """True/False if both zones carry location info, None if one is too vague to compare."""
    if not (a.get("areas") or a.get("parts")) or not (b.get("areas") or b.get("parts")):
        return None
    sa, sb = _sides(a), _sides(b)
    if sa and sb and not (sa & sb):
        return False
    ea, eb = _ends(a), _ends(b)
    # pure front/rear views vs a pure lateral zone
    if ea and eb and not (ea & eb) and not (sa and sb):
        return False
    if (ea and not sa) and (sb and not eb) or (eb and not sb) and (sa and not ea):
        return False
    # pure front/rear impact (no side mentioned) vs damage on a side panel (door) of the vehicle
    if (ea and not sa and "door" not in a.get("parts", []) and "door" in b.get("parts", [])) or \
       (eb and not sb and "door" not in b.get("parts", []) and "door" in a.get("parts", [])):
        return False
    pa, pb = set(a.get("parts", [])), set(b.get("parts", []))
    if pa and pb and not (pa & pb) and not (sa and sb):
        return False
    return True


def is_bodywork(z: dict) -> bool:
    return bool(set(z.get("parts", [])) & BODY_PARTS)


def is_mechanical(z: dict) -> bool:
    return "engine" in z.get("parts", [])
