"""Measure VeriClaim's image agent on real damage photos: VehiDE validation split (Kaggle, Apache 2.0).

The image agent (vericlaim/agents/image_agent.analyse, same code as the pipeline) is run on a fixed random
sample of validation images and compared with the human polygon annotations:
  * damage detection: every VehiDE image shows damage -> recall (= share answered damage_present=true),
    plus the share of "inconclusive" (null) and "no damage" answers;
  * damage type: does the model's free-text description name at least one annotated damage class?
  * severity sanity: images with severe classes (missing part, broken glass, hole) should not be "minor/none";
  * latency, tokens and cost per image (measured from the API usage block).

Usage:  python scripts/eval_vehide.py [--n 100] [--seed 0] [--workers 3]
Needs:  VehiDE extracted in data/vehide/ (see data/vehide/README.md) and a vision provider in .env.
Output: results/vehide_metrics.{md,json}, results/vehide_predictions.jsonl; model outputs cached in
        results/vehide-cache/ (sha256 of each image) so the run can be replayed without the API.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from vericlaim.agents import image_agent  # noqa: E402
from vericlaim.models import Attachment  # noqa: E402

VEHIDE = ROOT / "data" / "vehide"
CLASSES = {  # VehiDE labels (Vietnamese) -> English name, keywords looked for in the model description
    "tray_son": ("scratch / paint damage", ["scratch", "scrape", "scuff", "paint", "abrasion"]),
    "mop_lom": ("dent", ["dent", "deform", "crumpl", "buckl", "push"]),
    "rach": ("tear / crack", ["tear", "torn", "crack", "split", "rip", "gash"]),
    "be_den": ("broken lamp", ["lamp", "light", "headlight", "taillight"]),
    "mat_bo_phan": ("missing part", ["missing", "detached", "absent", "torn off", "removed"]),
    "thung": ("hole / puncture", ["hole", "puncture", "pierc", "perforat"]),
    "vo_kinh": ("broken glass", ["glass", "windshield", "windscreen", "window", "shatter"]),
}
SEVERE = {"mat_bo_phan", "vo_kinh", "thung"}
# public list price used for the cost estimate when the provider bills (NVIDIA trial credits: $0)
PRICE_PER_MTOK = {"input": 0.0, "output": 0.0}


def sample(n: int, seed: int) -> list[tuple[Path, list[str]]]:
    annos = json.loads((VEHIDE / "0Val_via_annos.json").read_text(encoding="utf-8"))
    img_dir = VEHIDE / "validation" / "validation"
    names = sorted(k for k in annos if (img_dir / k).is_file())
    picked = random.Random(seed).sample(names, min(n, len(names)))
    return [(img_dir / k, sorted({r["class"] for r in annos[k]["regions"]})) for k in picked]


def one(item: tuple[Path, list[str]]) -> dict:
    path, classes = item
    att = Attachment(kind="image", path=str(path), ref=f"vehide/validation/{path.name}", exists=True)
    before = len(image_agent.USAGE_LOG)
    t0 = time.perf_counter()
    ev, errs = image_agent.analyse(att)
    lat = time.perf_counter() - t0
    usage = [u for u in image_agent.USAGE_LOG[before:] if u["file"] == path.name]
    a = ev.attributes if ev else {}
    desc = (ev.claim if ev else "").lower()
    named = [c for c in classes if any(k in desc for k in CLASSES[c][1])]
    return {"image": path.name, "classes": classes, "damage_present": a.get("damage_present"),
            "severity": a.get("severity"), "zone": a.get("zone"), "provenance": ev.provenance if ev else None,
            "type_named": named, "latency_s": round(lat, 2),
            "input_tokens": sum(u["input_tokens"] for u in usage), "output_tokens": sum(u["output_tokens"] for u in usage),
            "errors": [e.message for e in errs], "description": ev.claim if ev else None}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if not (VEHIDE / "0Val_via_annos.json").is_file():
        print("VehiDE not found: see data/vehide/README.md", file=sys.stderr)
        return 1
    image_agent.CACHE_DIR = ROOT / "results" / "vehide-cache"
    model = (image_agent.provider() + ":" + (__import__("os").getenv("LLM_MODEL") or "default"))
    if not image_agent.claude_enabled():
        print("No vision provider configured (.env): results would all be 'fallback-no-model'.", file=sys.stderr)

    items = sample(args.n, args.seed)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for i, r in enumerate(pool.map(one, items), 1):
            rows.append(r)
            print(f"{i:3d}/{len(items)} {r['image'][:40]:40s} dp={r['damage_present']!s:5s} sev={r['severity']!s:8s} "
                  f"named={','.join(r['type_named']) or '-':20s} {r['provenance']} {r['latency_s']}s"
                  + (f"  ERR {r['errors'][-1][:80]}" if r['errors'] else ""), flush=True)
    wall = time.perf_counter() - t0

    n = len(rows)
    answered = [r for r in rows if r["provenance"] not in (None, "fallback-no-model")]
    na = len(answered) or 1
    live = [r for r in rows if r["input_tokens"]]
    severe = [r for r in answered if set(r["classes"]) & SEVERE]
    per_class = {}
    for c, (en, _) in CLASSES.items():
        rs = [r for r in answered if c in r["classes"]]
        if rs:
            per_class[c] = {"name": en, "images": len(rs), "named_rate": round(sum(c in r["type_named"] for r in rs) / len(rs), 3)}
    tin = sum(r["input_tokens"] for r in rows); tout = sum(r["output_tokens"] for r in rows)
    m = {
        "dataset": "VehiDE validation (Kaggle hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection, Apache 2.0)",
        "model": model, "sample": {"n": n, "seed": args.seed, "population": 2324},
        "answered_by_model": len(answered), "failed_or_no_model": n - len(answered),
        "damage_detection": {"recall_damage_present_true": round(sum(r["damage_present"] is True for r in answered) / na, 3),
                             "inconclusive_null": round(sum(r["damage_present"] is None for r in answered) / na, 3),
                             "said_no_damage": round(sum(r["damage_present"] is False for r in answered) / na, 3)},
        "damage_type_named_rate": round(sum(bool(r["type_named"]) for r in answered) / na, 3),
        "per_class": per_class,
        "severity_distribution": {s: sum(r["severity"] == s for r in answered) for s in
                                  ["none", "minor", "moderate", "severe", "unknown"]},
        "severe_classes_not_minor_rate": round(sum(r["severity"] in ("moderate", "severe") for r in severe) / (len(severe) or 1), 3),
        "severe_class_images": len(severe),
        "latency_s": {"mean": round(statistics.mean(r["latency_s"] for r in live), 1) if live else None,
                      "p95": round(sorted(r["latency_s"] for r in live)[int(0.95 * (len(live) - 1))], 1) if live else None,
                      "wall_clock_total": round(wall, 1), "workers": args.workers},
        "tokens": {"input_total": tin, "output_total": tout,
                   "input_per_image": round(tin / (len(live) or 1)), "output_per_image": round(tout / (len(live) or 1)),
                   "live_calls": len(live), "cached": sum(r["provenance"] == "cached-vision" for r in rows)},
        "cost_usd": round(tin / 1e6 * PRICE_PER_MTOK["input"] + tout / 1e6 * PRICE_PER_MTOK["output"], 4),
        "limitations": ["VehiDE contains only damaged cars: no negatives, so precision / false-positive rate "
                        "cannot be measured here", "damage type agreement is a keyword match on free text"],
    }
    res = ROOT / "results"
    (res / "vehide_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    with open(res / "vehide_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dd = m["damage_detection"]
    md = ["# Image agent on real photos — VehiDE validation *(measured)*", "",
          f"Model `{model}` · sample {n} of 2,324 validation images (seed {args.seed}) · answered by the model "
          f"{len(answered)}/{n}", "",
          "| Metric | Value |", "|---|---|",
          f"| Damage detected (recall, every image is damaged) | {dd['recall_damage_present_true']:.1%} |",
          f"| Inconclusive (null → human review) | {dd['inconclusive_null']:.1%} |",
          f"| Said \"no damage\" (false negative) | {dd['said_no_damage']:.1%} |",
          f"| Description names an annotated damage type | {m['damage_type_named_rate']:.1%} |",
          f"| Severe classes (missing part, broken glass, hole) rated moderate/severe | "
          f"{m['severe_classes_not_minor_rate']:.1%} ({len(severe)} images) |",
          f"| Latency per image mean / p95 | {m['latency_s']['mean']} s / {m['latency_s']['p95']} s |",
          f"| Tokens per image (input / output) | {m['tokens']['input_per_image']} / {m['tokens']['output_per_image']} |",
          f"| Cost | ${m['cost_usd']} (NVIDIA trial credits) |", "",
          "| VehiDE class | Images | Type named |", "|---|---|---|"]
    md += [f"| {c} ({v['name']}) | {v['images']} | {v['named_rate']:.0%} |" for c, v in per_class.items()]
    md += ["", f"Severity distribution: {m['severity_distribution']}", "",
           "Limitations: " + "; ".join(m["limitations"]) + "."]
    (res / "vehide_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[4:13]))
    print("-> results/vehide_metrics.md, vehide_metrics.json, vehide_predictions.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
