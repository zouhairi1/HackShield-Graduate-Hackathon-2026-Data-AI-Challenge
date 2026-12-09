"""Vision smoke test (Claude or NVIDIA/Kimi, per VISION_PROVIDER in .env): runs the image agent on the rasterized kit images and reports
finding, provenance, tokens, latency and cost. Valid outputs are cached in data/vision-cache/.

Usage:  python scripts/smoke_vision.py [--fresh]     (--fresh ignores the cache and calls the API)
Needs LLM_API_KEY (or ANTHROPIC_API_KEY) in .env.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from vericlaim.agents import image_agent  # noqa: E402
from vericlaim.models import Attachment  # noqa: E402

import os

# USD per MTok. Claude Opus 5.5 = 4/20. NVIDIA API-catalog trial credits are free -> set VISION_PRICE_IN/OUT if billed.
PRICE = ({"input": 4.0, "output": 20.0} if (os.getenv("VISION_PROVIDER") or "anthropic") == "anthropic"
         else {"input": float(os.getenv("VISION_PRICE_IN", 0)), "output": float(os.getenv("VISION_PRICE_OUT", 0))})


def main() -> None:
    if not image_agent.claude_enabled():
        sys.exit("No API key: set VISION_PROVIDER and LLM_API_KEY in .env (see .env.example).")
    fresh = "--fresh" in sys.argv
    imgs = sorted((ROOT / "data" / "sample-claim-png").glob("*.png"))
    total_cost = 0.0
    for p in imgs:
        if fresh:
            (image_agent.CACHE_DIR / f"{image_agent.sha256(p)}.json").unlink(missing_ok=True)
        att = Attachment(kind="image", path=str(p), ref=p.name, exists=True)
        ev, errs = image_agent.analyse(att)
        print(f"\n== {p.name}")
        for e in errs:
            print(f"   ! {e.code}: {e.message}")
        if ev:
            print(f"   provenance : {ev.provenance}")
            print(f"   damage     : {ev.attributes['damage_present']}  severity={ev.attributes['severity']}  "
                  f"conf={ev.confidence}")
            print(f"   zone       : {ev.attributes['zone']}")
            print(f"   claim      : {ev.claim}")
    for u in image_agent.USAGE_LOG:
        cost = u["input_tokens"] / 1e6 * PRICE["input"] + u["output_tokens"] / 1e6 * PRICE["output"]
        total_cost += cost
        print(f"\n[usage] {u['file']}: model={u['model']} in={u['input_tokens']} out={u['output_tokens']} "
              f"latency={u['latency_s']:.1f}s cost=${cost:.4f}")
    if image_agent.USAGE_LOG:
        n = len(image_agent.USAGE_LOG)
        print(f"\nTOTAL: {n} calls, ${total_cost:.4f} (${total_cost / n:.4f}/image) — measured from response.usage")
    else:
        print("\nNo API call made (all results came from the cache). Use --fresh to call the API.")


if __name__ == "__main__":
    main()
