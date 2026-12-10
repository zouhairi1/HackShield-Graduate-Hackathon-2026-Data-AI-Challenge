"""CLI:  python -m vericlaim run data/synthetic-dataset/claims.json --out results/runs"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .ingest import ClaimsFileError, load_claims
from .pipeline import DEFAULT_CONTRACT, DEFAULT_POLICIES, process, write


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="vericlaim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="process a claims file (list or single claim)")
    run.add_argument("claims")
    run.add_argument("--out", default="results/runs")
    run.add_argument("--policies", default=str(DEFAULT_POLICIES))
    run.add_argument("--contract", default=str(DEFAULT_CONTRACT))
    run.add_argument("--only", help="claim_id to process")
    args = ap.parse_args()

    path = Path(args.claims)
    try:
        claims = load_claims(path)
    except ClaimsFileError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    print(f"{'claim':<14}{'decision':<14}{'route':<14}{'rule':<6}{'fraud':<14}{'amount':>8}  citations")
    for raw in claims:
        if args.only and raw.get("claim_id") != args.only:
            continue
        store, dec, meta = process(raw, path.parent, Path(args.policies), Path(args.contract))
        write(Path(args.out), store, dec, meta)
        amount = "" if dec.eligible_amount_eur is None else f"{dec.eligible_amount_eur:g}"
        flag = " [REJECTED]" if dec.status == "rejected" else ""
        print(f"{dec.claim_id:<14}{dec.decision:<14}{dec.route:<14}{dec.rule:<6}"
              f"{dec.fraud_risk + ' ' + format(dec.fraud_score, '.2f'):<14}{amount:>8}  "
              f"{','.join(dec.citations.clause_ids)}{flag}")
        for s in dec.fraud_signals:
            print(f"{'':<14}- signal{' (info)' if s.informational else ''} +{s.weight}: {s.signal}")
        for e in store.errors:
            print(f"{'':<14}! {e.code} @{e.step}: {e.message}")
    print(f"\nOutputs written to {args.out}/<claim_id>/{{evidence-store,decision,trace}}.json")


if __name__ == "__main__":
    main()
