# VeriClaim — Team elevate · HackShield Graduate Hackathon E2

Prototype that processes an **automobile insurance claim** and produces an **explainable, traceable decision**:
`covered`, `not_covered`, or `undetermined` sent to **human review** / **fraud review**, with an explainable fraud-risk
score and verified citations of evidence and contract clauses.

- **Live demo (no install):** https://hackshield-graduate-hackathon-2026-data-ai-challenge-aw4hpuxcy.streamlit.app/ — offline mode, same results as a local run
- Branch: `BRANCH_elevate` · Team: **elevate** (Omar Zouhairi, Lina Azougagh)
- Runs **without GPU and without API key** (all required cases pass offline). An optional vision model
  (Kimi K3.1 Pro via NVIDIA, or Claude) analyses real photos.
- The organisers' original README is kept in [docs/README-starter-kit.md](docs/README-starter-kit.md).
- **PDF report (French):** [report/VeriClaim-Rapport-Elevate.pdf](report/VeriClaim-Rapport-Elevate.pdf) — LaTeX source
  `report/rapport.tex`, build with `report/build.ps1`. It contains the team e-mails, as required by the organisers.

---

## 1. Install (Windows PowerShell; same commands on Linux/macOS with `source .venv/bin/activate`)

```powershell
git clone -b BRANCH_elevate https://github.com/zouhairi1/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git
cd HackShield-Graduate-Hackathon-2026-Data-AI-Challenge
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt       # pydantic, jsonschema, python-dotenv, pypdf, pytest, streamlit, pandas
```

Python 3.11 recommended (tested on 3.11.9).

## 2. Run

```powershell
# the 4 required synthetic cases (offline)
python -m vericlaim run data/synthetic-dataset/claims.json

# one case only
python -m vericlaim run data/synthetic-dataset/claims.json --only CLM-SYN-003

# the sample claim of the kit (policy POL-SYN-001 is not in policies.json -> human review)
python -m vericlaim run data/sample-claim/claim.json

# tests and full evaluation (provided + 49 perturbed + 18 held-out cases)
python -m pytest -q                   # 36 tests
python scripts/evaluate.py            # provided + perturbed + held-out -> results/metrics.md, metrics.json, example-decision.json
```

Each claim writes `results/runs/<claim_id>/evidence-store.json`, `decision.json`, `trace.json`.

### Demo UI (Streamlit)

```powershell
streamlit run app.py                  # opens http://localhost:8501
```

The same interface is deployed on Streamlit Community Cloud: **https://hackshield-graduate-hackathon-2026-data-ai-challenge-aw4hpuxcy.streamlit.app/** (offline mode, no API key; the
review log there is temporary).

The interface is in French, with 6 pages:

- **Accueil:** key results and the 4 required demo claims (one click opens each).
- **Nouveau sinistre:** upload your own photos + estimate and analyse them.
- **Analyse de sinistre:** one claim: pipeline steps (reception → AI extraction → evidence analysis → fraud
  detection → decision), proposed decision and route with its rule, fraud gauge with the weighted signals, the
  explanation with evidence-id chips, the 4 sources analysed, the photo with its visual analysis, and the cited
  contract clauses. Held-out and perturbed claims show their expected label. The top search box finds any claim id.
- **Revue humaine:** every claim routed to a human; the reviewer approves or overrides with a mandatory reason,
  logged to `results/review-log.jsonl` (git-ignored). The sidebar badge shows the queue size.
- **Tableau de bord:** all measured results.
- **Audit & Traçabilité:** citation validation, cited evidence, full EvidenceStore, consistency issues, handled
  errors, per-step trace and raw JSON.

Offline by default (vision cache + SVG reader, no API call); switch on *Modèle de vision en direct* to call the provider in `.env`.

### Optional: vision model on real photos

```powershell
pip install -r requirements-optional.txt
copy .env.example .env                # then edit .env (never committed)
```

```ini
VISION_PROVIDER=nvidia                # or: anthropic
LLM_API_KEY=<your key>
LLM_MODEL=moonshotai/kimi-k3.1-pro    # default for nvidia; claude-opus-5-5 for anthropic
```

```powershell
python scripts/smoke_vision.py --fresh                       # calls the model on the 3 kit images
python -m vericlaim run data/synthetic-dataset-png/claims.json  # 4 required cases with PNG photos
```

Without a key, the PNG run **replays our recorded model outputs** from `data/vision-cache/` (keyed by image SHA-256),
so the with-vision results are reproducible by anyone.

## 3. Results on the supplied synthetic claims *(measured)*

| Case | Expected | Our output | Fraud risk | Citations |
|---|---|---|---|---|
| CLM-SYN-001 | covered, automatic | **covered, automatic, 1550 EUR** (1850 − 300 deductible) | low (0.00) | C-01, C-05 |
| CLM-SYN-002 | human review | **undetermined, human_review** (estimate missing, image shows no damage) | unknown | C-03 |
| CLM-SYN-003 | fraud review | **undetermined, fraud_review** — estimate dated before incident, amount 5.3× estimate | high (0.95) | C-01, C-04 |
| CLM-SYN-004 | not covered | **not_covered, automatic** (mechanical failure, third-party-only policy) | low (0.00) | C-02 |

Same 4/4 with the vision model (Kimi K3.1 Pro on the PNG images).

| Metric | Provided (4) | Perturbed (49) | **Held-out (18) — independent, first run** | Held-out after fixes |
|---|---|---|---|---|
| Decision + routing accuracy | 100 % | 100 % | **77.8 %** | 100 % |
| Required clause recall | 100 % | 100 % | **72.2 %** | 100 % |
| Human-review rate | 50 % | 49 % | 38.9 % | 50 % |
| Decisions with an invalid citation | 0 % | 0 % | **0 %** | 0 % |
| Fraud precision / recall / F1 (positive = fraud review) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | **1.00 / 0.50 / 0.667** | 1.00 / 1.00 / 1.00 |
| Latency p95 (offline) | ~10 ms | ~5 ms | ~4 ms | ~5 ms |

**Held-out split** ([data/team-cases/](data/team-cases/README.md)): 18 claims whose expected outcomes were written by a
team member who did not write the rules, from the contract and policies only, before the first run. The **first run is
the reported result** (frozen in [results/metrics-before-fixes.md](results/metrics-before-fixes.md)). We then fixed the
4 errors it revealed (declared amount lower than the estimate treated as ambiguous; frontal declaration vs lateral
damage not detected; incident 4 days after policy start not escalated; two conflicting estimates not compared) and the
clause cited for non-mechanical uncovered events. "After fixes" is no longer an independent measure — it shows the
errors are corrected (5 regression tests added). One remaining difference: HO-003 eligible amount, system
min(declared, estimate) − deductible = 1,200 EUR vs label estimate − deductible = 1,550 EUR (reading of clause C-05).

Vision (Kimi K3.1 Pro, NVIDIA): 3/3 kit images correct, ~1.3K input / 110–190 output tokens, 22–24 s per image,
$0 on NVIDIA trial credits *(measured)*. Full tables: [results/metrics.md](results/metrics.md).

> The perturbed split is generated from the specification of each perturbation (labels are not produced by the
> pipeline), but the same team wrote the rules and the labels: treat it as a robustness check, not an independent test.

### Fraud model on real labels *(measured)*

The synthetic claims are too few to learn fraud from, so we also trained models on the Kaggle *Vehicle Insurance Claim
Fraud Detection* dataset (15,420 real claims, 6.0 % fraud): `python scripts/train_fraud_model.py` (needs
`requirements-optional.txt`; put `fraud_oracle.csv` in `data/kaggle-fraud/`). Temporal split: train 1994–1995, test 1996;
the threshold is chosen on a validation part of the training years.

| Model | ROC-AUC (test 1996) | PR-AUC | Precision | Recall | F1 | Random 5-fold ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic regression | 0.739 | 0.096 | 0.083 | 0.239 | 0.124 | 0.805 |
| Gradient boosting | **0.763** | **0.142** | 0.104 | **0.582** | **0.177** | **0.819** |

Baseline (flag everything): precision 0.052. Strongest features: fault (policy holder ×1.3 vs third party ×0.15),
address change shortly before the claim, base policy. Incidents within 15 days of policy start show 1.2–2.7× the base
fraud rate, which supports VeriClaim's `early_claim` / `very_early_claim` signals. Even the best model reaches only 10 %
precision: **fraud cannot be decided automatically from such scores** — it confirms our design, where fraud signals
route a claim to a human (fraud review) and never reject it. The model is not wired into the arbiter: the synthetic
claims do not carry these features, and every signal in a decision must cite evidence from the claim.

**Fairness.** The dataset contains personal attributes (*Sex*, *Age*, *AgeOfPolicyHolder*, *MaritalStatus*), and the
models above use them (Age is among the top features). We retrained the same models without them *(measured)*:
gradient boosting keeps the same ranking quality (ROC-AUC **0.762** vs 0.763, PR-AUC 0.144 vs 0.142, 5-fold 0.819), and
the gap between men and women in flagged claims shrinks (flagged men / flagged women: ×1.39 → ×1.17, observed fraud rate
ratio ×1.32). Removing them costs nothing, so a production model must be trained without personal attributes, and
then audited for proxies (other columns can still carry the same information). VeriClaim's own fraud score uses no
personal attribute: only claim evidence (dates, amounts, damage, documents).
Full tables: [results/fraud_model_metrics.md](results/fraud_model_metrics.md).

### Image agent on real photos — VehiDE *(measured)*

`python scripts/eval_vehide.py --n 100` runs the pipeline's own image agent (Kimi K3.1 Pro on NVIDIA) on 100 random
VehiDE validation photos (seed 0) and compares it with the human annotations (7 damage classes).

| Metric | Value |
|---|---|
| Damage detected (every VehiDE photo is damaged) | **92 %** · inconclusive 2 % · "no damage" 6 % |
| Description names an annotated damage type | 87 % (broken glass 93 %, scratch 82 %, dent 78 %, hole 42 %) |
| Severe classes (missing part, broken glass, hole) rated moderate/severe | 82.6 % (46 photos) |
| Tokens per photo | ~2,000 input / ~195 output · $0 (NVIDIA trial credits) |
| Cost with Claude Opus 5.5 *(estimated)* | ≈ $0.008–0.012 per photo: tokens measured with Kimi (1,300–2,000 in / 110–230 out) × Claude Opus 5.5 list price ($4 / $20 per million tokens); Claude's own token count can differ |
| Latency per photo (free shared queue) | 22–27 s when idle, mean 74 s / p95 148 s under load |

What it means for decisions: a "no damage" or inconclusive answer never pays automatically — it raises
`damage_not_visible` or the human-review route. VehiDE has no undamaged cars, so false positives are not measured here.
All 100 answers are recorded in `results/vehide-cache/` (replay without API) and `results/vehide_predictions.jsonl`.
Full tables: [results/vehide_metrics.md](results/vehide_metrics.md).

## 4. Architecture

```text
claim.json + attachments
  -> ingest: normalize both kit claim formats, validate            (invalid_input)
  -> deterministic orchestrator, specialists in parallel:
       form agent      -> ev-form-*
       document agent  -> ev-pdf-*       .txt / .pdf repair estimate (pypdf)       (low_quality, extraction_failed)
       image agent     -> ev-image-*     cache -> vision model -> SVG reader -> fallback
       contract agent  -> ev-policy-*, ev-contract-c-0x   policy lookup + BM25 clause retrieval
  -> EvidenceStore (Pydantic; compatible with contracts/evidence-store.schema.json)
  -> consistency auditor: dates, amounts, zones (EN/FR lexicon), severity, event vs estimate
  -> fraud aggregator: weighted signals, each citing evidence ids
  -> BLIND arbiter: receives only a serialized copy of the EvidenceStore
  -> citation validator: existence, explanation refs, support -> otherwise decision REJECTED (citation_invalid)
  -> decision.json + evidence-store.json + trace.json (timings, errors, token usage)
```

**Deterministic vs probabilistic.** Everything is plain Python except image perception. Model output is evidence,
never a decision: it is validated against a Pydantic schema, retried once, and on failure the image degrades to a
low-confidence finding that forces human review.

### Decision precedence (first match wins) — `vericlaim/arbiter.py`

| Rule | Condition | Decision | Route | Clauses |
|---|---|---|---|---|
| D1 | invalid input / unknown policy | undetermined | human_review | C-03 |
| D2 | incident outside the policy period | not_covered | automatic | C-01 |
| D3 | event type not covered | not_covered | automatic | C-02 (mechanical failure) · C-01 (other guarantee missing) |
| D4 | key evidence missing (repair estimate or usable image) | undetermined | human_review | C-03 |
| D5 | material contradiction or fraud score ≥ 0.6 | undetermined | fraud_review | C-01, C-04 |
| D6 | ambiguity, confidence < 0.7, or no image confirms the damage | undetermined | human_review | C-03 |
| D7 | otherwise | covered | automatic | C-01, C-05 · amount = min(declared, estimate) − deductible |

### Fraud score — `vericlaim/fraud.py`

Sum of weighted signals (capped at 1): estimate predates incident 0.40 · declared/estimate ratio > 1.5 0.30 ·
declared exceeds estimate by 10–50 % 0.10 · damage not visible 0.20 · zone mismatch 0.15 · declaration contradicts
estimate and photos 0.30 (material, C-04) · severity mismatch 0.15 · estimate does not match the event 0.20 ·
conflicting estimates 0.15 · amount > 5000 EUR 0.10 · incident < 7 days after policy start 0.60 · < 30 days 0.15.
Risk: < 0.3 low · 0.3–0.6 medium · ≥ 0.6 high · `unknown` when key evidence or the policy is missing.
When nothing can be paid (D2/D3) the signals are still reported but marked informational.
**A high score sends the claim to a human; it is never presented as proof of fraud** (clause C-04).

### Traceability

- Every evidence has an id `ev-…`, a `source_ref`, a confidence and a `provenance`
  (`deterministic`, `svg-annotation`, `nvidia-kimi-k3.1-pro`, `claude-vision`, `cached-vision`, `fallback-no-model`).
- Contract clauses are evidence too (`ev-contract-c-01` … with `clause_id`); decisions list `evidence_ids` and `clause_ids`.
- `vericlaim/citations.py` rejects a decision that cites an unknown evidence or clause, references an id in its
  explanation that it does not cite, lacks the evidence its rule requires, or states an amount that cannot be
  recomputed from the cited evidence.
- The arbiter signature is `decide(store)`; a test deletes the raw files and checks that the decision is unchanged.

### Error states

`invalid_input` · `low_quality` · `extraction_failed` · `citation_invalid` · `needs_human_review` — all recorded in
`evidence-store.json` / `trace.json`. A crashing agent or an unreadable file never stops the pipeline: it becomes an
error state and the claim goes to human review (0 crash on the 71 test claims). An unexpected bug in the core steps
(reception, arbiter, citation validator) would still stop it.

- An unusable claims file (missing, not JSON, wrong shape) gives a one-line `error:` message and exit code 2, not a traceback.
- An incident dated after the claim's `declared_at` is `invalid_input` → human review (D1), not a D2 refusal.
- A claim with no attachments is never paid automatically. It is refused automatically only when the form and the
  policy alone prove non-coverage (outside the period, excluded event, e.g. CLM-HO-008); otherwise it goes to human review.

## 5. Modifications to the starter project and choices

| Starter-kit issue | Our handling |
|---|---|
| Schema requires `ev-…` ids, expected results cite `C-01` | clauses stored as `ev-contract-c-0x` evidence; decisions carry both id lists |
| Two claim formats (`sample-claim` vs `synthetic-dataset`) | one normalizer (`vericlaim/ingest.py`) |
| `POL-SYN-001` (sample claim) missing from `policies.json` | `invalid_input` → human review |
| "PDF" is a `.txt`, images are SVG (not accepted by vision APIs) | `.txt` and `.pdf` supported; SVGs read by an annotation reader; PNG copies in `data/sample-claim-png/` for the vision model |
| CLM-SYN-004: €1,850 bodywork estimate for a €3,100 engine failure, third-party-only policy | not covered (C-02); contradictions kept as informational signals → risk low as expected |
| CLM-SYN-002: only image shows no damage, estimate missing | human review (C-03), fraud risk `unknown` (missing evidence is not fraud) |
| CLM-SYN-003: estimate dated 2026-11-18, incident 2026-11-25, €9,800 vs €1,850 | fraud review (C-01, C-04), contradictions listed |
| Claim text in English, estimate/images in French | bilingual zone lexicon (`vericlaim/zones.py`) |
| README asked for Write access to the central repo | organisers' clarification: fork + `BRANCH_<team>`; we deliver in our fork |

EvidenceStore extensions are additive and keep the starter schema valid (a test checks it).

## 6. Datasets and licenses

| Data | Use | Source / license |
|---|---|---|
| `data/synthetic-dataset`, `data/sample-claim` | required cases, attachments | starter kit, synthetic |
| `data/perturbed` (49 cases, 20 families) | robustness split | generated by `scripts/perturb.py` |
| `data/sample-claim-png` | PNG renders of the kit SVGs for the vision model | derived from the kit |
| Kaggle *Vehicle Insurance Claim Fraud Detection* (`fraud_oracle.csv`) | fraud model on real labels | [Kaggle](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection), CC0 1.0 — not committed |
| [VehiDE](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection) | image agent measured on 100 real validation photos | Kaggle, Apache 2.0 — images not committed (model answers are) |

No personal data, no API key and no third-party dataset are committed.

## 7. Repository layout

```text
app.py                Streamlit demo (analyse, review queue, metrics)
vericlaim/            pipeline package (models, ingest, agents/, consistency, fraud, arbiter, citations, pipeline, CLI)
tests/                pytest suite, 36 tests (required cases, perturbations, traceability, providers mocked, regressions)
scripts/              perturb.py, evaluate.py, smoke_vision.py, train_fraud_model.py, eval_vehide.py
data/perturbed/       generated test split          data/vision-cache/   recorded model outputs (replay)
data/team-cases/      held-out split (independent labels)
data/sample-claim-png/ PNG kit images               data/synthetic-dataset-png/ required cases with PNG photos
report/               technical report (PDF + LaTeX source + build script), screenshots/
results/              metrics.md/json, metrics-before-fixes.md/json, fraud_model_metrics.md/json, example-decision.json
contracts/            JSON schemas: EvidenceStore (starter kit), claim and decision (exported from the Pydantic models
                      by scripts/export_schemas.py; tests validate real outputs against all three)
```

## 8. Limitations

- The offline SVG reader relies on the synthetic annotations of the kit images; it is not real perception
  (real photos go to the vision model, or to human review if none is available).
- Fraud weights are hand-set and frozen; the Kaggle model validates the red flags but does not calibrate the weights.
- The Kaggle fraud model was trained with personal attributes (sex, age, marital status); removing them costs nothing
  (measured above), so a production version must drop them and be audited for proxy variables.
- The perturbed split is partly circular (same authors for rules and labels); the held-out split is small (18 claims)
  and, after fixing its errors, is no longer independent — a new unseen set would be needed for a fresh measure.
- BM25 only ranks the clauses; which clause is cited is decided by the rules. The contract has 5 clauses.
- Vision latency on the free NVIDIA queue is 20–75 s per image and the service can be overloaded (handled by
  backoff, then fallback to human review).
