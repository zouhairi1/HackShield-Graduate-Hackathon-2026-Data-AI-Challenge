# Held-out test split (`data/team-cases/`)

Independent test set, used to measure VeriClaim on cases **not used to build or tune the rules**.

## Protocol
1. `claims.json` (18 claims) and the files in `files/` describe **situations only** (field `_scenario`).
2. The expected outcomes in `expected.json` are written by **Lina Azougagh**, who did not write the decision rules,
   **from the contract and the policies only** (`../synthetic-dataset/contracts/auto-policy-synthetic.md`,
   `../synthetic-dataset/policies.json`), **before** the pipeline is run on these claims.
3. Thresholds and rules are frozen; labels are never changed after the run. Every mismatch is reported as an error.
4. Run: `python scripts/evaluate.py` → section `held_out` in `results/metrics.md`.

## Label format (`expected.json`)
```json
"CLM-HO-001": {"coverage_decision": "covered | not_covered | undetermined",
               "route": "automatic | human_review | fraud_review",
               "required_citations": ["C-01", "..."],
               "fraud_suspicious": true,
               "eligible_amount_eur": 1550,
               "family": "A1"}
```
`eligible_amount_eur` is a number only for covered claims (otherwise `null`).
`expected.json` holds the 18 labels written by Lina (field `_scenario` = the situation tested). The first evaluation run
is frozen in `../../results/metrics-before-fixes.md` (official held-out result).
