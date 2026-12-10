"""Export the JSON Schemas of VeriClaim's data contracts from the Pydantic models (single source of truth).

  contracts/claim.schema.json     normalized claim, after ingest (both starter-kit input formats map to it)
  contracts/decision.schema.json  decision written to results/runs/<claim_id>/decision.json and results/example-decision.json
  contracts/evidence-store.schema.json is the starter kit's schema and is kept as is (tests validate our stores against it).

Usage: python scripts/export_schemas.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vericlaim.models import Claim, Decision  # noqa: E402

SCHEMAS = {
    "claim.schema.json": (Claim, "VeriClaim normalized claim"),
    "decision.schema.json": (Decision, "VeriClaim decision"),
}


def main() -> int:
    out_dir = ROOT / "contracts"
    for name, (model, title) in SCHEMAS.items():
        schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", **model.model_json_schema()}
        schema["title"] = title
        (out_dir / name).write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"-> contracts/{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
