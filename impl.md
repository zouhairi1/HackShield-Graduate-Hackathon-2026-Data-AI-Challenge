# VeriClaim — Final Implementation Plan

> **Deadline: December 11, 2026 at midnight.** Late submissions are not accepted. Target: **submit by Dec 11, 20:00.**
> **Deliverables:** (1) full source code in our GitHub **fork**, on branch `BRANCH_Elevate`; (2) a **PDF report**.
> **Questions:** only to the official HackShield mailbox (see the invitation email).

**Legend**
- `[ ]` todo · `[x]` done
- **P0** = must have (no submission without it) · **P1** = should have (score differentiator) · **P2** = nice to have (only once P0 and P1 are green)
- **(Pts N)** = points in the grading grid (`EVALUATION.md`, total 100)

## Golden rules

1. **A working end-to-end pipeline first.** No P1/P2 work before the 4 required cases pass.
2. **Deterministic code decides; models only perceive.** LLM/YOLO outputs are evidence, never decisions.
3. **Every decision cites evidence that exists.** An invalid citation means the output is rejected, never silently fixed.
4. **The fraud score is a suspicion indicator, not proof.** Use wording like "risk signals detected, sent to review", never "fraud detected".
5. **Measured ≠ estimated.** Every number in the README/report is tagged *(measured)* or *(estimated)*.
6. **The repo runs without a GPU, without the YOLO model and without an API key**, and **the 4 required cases still pass in that mode** (judges will most likely run it without our key).

---

## Status — Dec 9 (scaffold done)

`python -m vericlaim run data/synthetic-dataset/claims.json` → **4/4 required cases pass offline** (001 covered 1550 EUR / 002 human review, risk unknown / 003 fraud review, risk high / 004 not covered, risk low). `python -m pytest` → **21 tests pass** without an API key. `python scripts/evaluate.py` → `results/metrics.{md,json}` + `results/example-decision.json`.

**Review decisions applied (vs the first version of this plan)**
- [x] **Offline perception chain** for images: `vision cache (sha256) → Claude vision (raster only) → SVG annotation reader → fallback`. CLM-SYN-001 is auto-approved offline thanks to the SVG reader (provenance `svg-annotation`, documented as a synthetic-data shortcut); a raster photo with no model → `fallback-no-model` → human review (never auto-approved).
- [x] **Record/replay vision cache** `data/vision-cache/<sha256>.json`: every Claude vision output is validated and cached → commit the cache so judges reproduce our *with-vision* results without a key.
- [x] **Fraud risk labels match the kit exactly:** `unknown` when key evidence is missing or the policy is unknown (002); when nothing can be paid (excluded event / outside period) the signals are still listed but marked **informational** and not scored (004 → `low`).
- [x] **Citation validator, 3 levels:** existence (evidence + clause ids), explanation refs ⊆ citations, **support** (each rule's required evidence kinds are cited; eligible amount recomputed from cited evidence).
- [x] **Parallel specialists** (`ThreadPoolExecutor`), agent crash → `extraction_failed`, graph always finishes.
- [x] **EN/FR zone lexicon** (`vericlaim/zones.py`): "aile avant gauche / portière" ↔ "left front fender / door".
- [x] **Perturbation generator** `scripts/perturb.py` → 49 labelled variants in 20 families (labels written from the spec, not from the pipeline).
- [x] Own 30-line BM25 (no `rank_bm25` dependency). Env vars follow the kit's `.env.example`: `LLM_API_KEY`, `LLM_MODEL` (default `claude-opus-5-5`; `ANTHROPIC_API_KEY` or `ant auth login` + `VERICLAIM_USE_CLAUDE=1` also work).
- [x] Server-side refusal fallback (`fallbacks="default"`) enabled on the Claude vision call.

**Next, in order (highest score per hour)**
1. [ ] ~~Fork~~ ✅ done (zouhairi1) · **branch `BRANCH_Elevate`** + push the scaffold. Ask the mailbox: branch naming, PDF submission channel, clause citation format.
2. [ ] **Held-out cases written by a teammate who did not write the rules** (`data/team-cases/`, 10–15 cases) — the perturbed split is partly circular (same authors wrote labels and rules); say so in the report.
3. [ ] **Fraud model on real labels (P1, ~2–3 h):** Kaggle *Vehicle Insurance Claim Fraud Detection* (CC0) → logistic regression / LightGBM, stratified split, report precision/recall/F1/ROC-AUC + confusion matrix; plug in as **one weighted signal** (`ml_fraud_prior`), never the decision. Do not commit the CSV.
4. [ ] **VehiDE vision measurement (P1, ~2 h):** 100 validation images → Claude vision (fills the cache) → damage-present accuracy + damage-type agreement vs annotations; cost & latency *measured*. YOLO stays P2.
5. [ ] **Streamlit (promoted to P1, ~3 h):** upload/choose claim → specialists' evidence → EvidenceStore table → decision + clickable citations → **human-review queue** page (approve/override with a reason, logged).
6. [ ] README for the fork, PDF report, final checks (sections 7–9).

---

## Timeline with cut lines

| When | Goal | Cut line (if late) |
| --- | --- | --- |
| **Dec 9 (Day 1)** | Setup, API smoke test, contracts, ingest + validation, form/document/contract agents, fraud rules, arbiter, citation validator → **CLM-SYN-001 and 004 pass** | If not done by midnight: drop the Claude image agent and use the rule/metadata image fallback |
| **Dec 10 (Day 2)** | Image agent (Claude vision), consistency checks, **all 4 cases + perturbations pass**, held-out cases, `evaluate.py` · Colab YOLO **time-boxed to 2 h** | YOLO not trained after 2 h → drop it, mention it as future work |
| **Dec 11 (Day 3)** | Metrics, README, **PDF report**, final checks, submit by 20:00 · Streamlit only if time remains | No Streamlit → CLI demo + JSON outputs + screenshots |

---

## A. Environment strategy

Dev machine: Python 3.11.9, 16 GB RAM, Intel UHD graphics (**no NVIDIA GPU / no CUDA**), ~60 GB free.

| Where | What runs there | Why |
| --- | --- | --- |
| **Local `.venv`** (VS Code) | The whole pipeline, tests, `evaluate.py`, demo, git | Nothing in the pipeline needs a GPU; evaluators run the repo from the README |
| **Google Colab (free T4)** | **Only** (a) SVG → PNG conversion and (b) optional YOLO fine-tuning on VehiDE | `cairosvg` is painful on Windows; training needs a GPU |
| **Back to local** | YOLO inference on CPU with `best.pt` (~100–300 ms/image) | Copy only the weights file + training metrics |

Do **not** develop inside Colab notebooks: they disconnect, git is awkward and judges can't run them easily.

---

## B. Technology stack

| Layer | Choice | Priority |
| --- | --- | --- |
| Language | Python 3.11 | P0 |
| Data contracts | `pydantic` v2 + `jsonschema` | P0 |
| Documents | `pypdf` (PDF), plain read (`.txt`) | P0 |
| Contract RAG | `rank_bm25` over clauses C-01…C-05 (deterministic, explainable) | P0 |
| Fraud score | Weighted rules, each signal citing `evidence_ids` | P0 |
| Orchestration | Plain Python (no agent framework) | P0 |
| Tests | `pytest` | P0 |
| Config / secrets | `python-dotenv` + `.env` (gitignored) | P0 |
| Image analysis | Claude API vision, `claude-opus-5-5`, structured output, `effort: low` | P1 (fallback = P0) |
| Image fallback | Rules: unreadable/empty → `low_quality`; otherwise `damage=unknown`, low confidence → human review | P0 |
| Trained vision | `ultralytics` YOLO nano on VehiDE (Colab, max 2 h). **AGPL-3.0**: mention it in the report | P2 |
| Demo UI | `streamlit` | P2 |
| SVG → PNG | `cairosvg`, run **once on Colab**, PNGs committed. **Not** a runtime dependency | P0 (one-off) |

**Dependency files** (no `pip freeze`: it over-pins and pulls in torch):
- `requirements.txt` (P0, light): `pydantic`, `jsonschema`, `anthropic`, `python-dotenv`, `pypdf`, `rank-bm25`, `pytest`
- `requirements-optional.txt`: `ultralytics` (pulls in PyTorch), `streamlit`

**Claude API**
- Auth: `ant auth login` (browser sign-in), or `ANTHROPIC_API_KEY` in `.env`.
- Cost *(estimated, to replace with measured)*: ~5–7K input + ~1–2K output tokens per claim at $4 / $20 per MTok → **≈ $0.05–0.08 per claim**. Log `response.usage` for every call.

Reference call for the image agent:

```python
resp = client.beta.messages.parse(
    model="claude-opus-5-5",
    max_tokens=16000,
    output_config={"effort": "low"},
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",
    messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
        {"type": "text", "text": "Describe visible vehicle damage. Do not guess; if unclear, lower confidence."},
    ]}],
    output_format=ImageFinding,   # Pydantic: damage_present, zone, severity, confidence, image_quality
)
finding = resp.parsed_output      # → ev-image-* evidence
```

Any API error, refusal or validation failure → `extraction_failed` → fallback, logged in `trace.json`.

---

## C. Architecture

```text
                    claim.json + attachments
                              |
                              v
               +-----------------------------+
               |  ingest.py                  |  normalize both claim formats
               |  Validation                 |  -> invalid_input
               +-----------------------------+
                              |
                              v
               +-----------------------------+
               |  pipeline.py (deterministic |  steps, retries, timings,
               |  orchestrator, plain code)  |  error states, trace.json
               +-----------------------------+
          |            |              |                 |
          v            v              v                 v
   +-----------+ +------------+ +---------------+ +-----------------+
   | Form      | | Document   | | Image agent   | | Contract agent  |
   | agent     | | agent      | | Claude vision | | policy lookup + |
   | ev-form-* | | ev-pdf-*   | | -> fallback   | | BM25 clauses    |
   |           | |            | | ev-image-*    | | ev-contract-c-0x|
   +-----------+ +------------+ +---------------+ +-----------------+
          \            |              |                 /
           v           v              v                v
               +-----------------------------+
               |  EvidenceStore (Pydantic,   |  only validated evidence
               |  schema-compatible JSON)    |  enters the store
               +-----------------------------+
                     |                   |
                     v                   v
        +----------------------+  +-----------------------+
        | consistency.py       |  | fraud.py              |
        | date / amount / zone |  | weighted signals      |
        | / coverage checks    |  | each with evidence_ids|
        +----------------------+  +-----------------------+
                     \                   /
                      v                 v
               +-----------------------------+
               |  arbiter.py (BLIND: sees    |  covered / not_covered /
               |  only the EvidenceStore)    |  undetermined + route
               +-----------------------------+
                              |
                              v
               +-----------------------------+
               |  citations.py validator     |  unknown id -> citation_invalid,
               |                             |  output rejected
               +-----------------------------+
                              |
                              v
           decision.json  +  letter (P2)  +  trace.json
           route: automatic | human_review | fraud_review
```

- **Deterministic:** validation, orchestration, consistency checks, fraud rules, eligible amount, citation check, routing.
- **Probabilistic:** image understanding (Claude vision / YOLO). Its output is always Pydantic-validated before entering the store.
- **Blind arbiter:** `arbiter.decide(store: EvidenceStore)` receives no file paths. A test hides the raw files and checks that the decision is unchanged.

### D. Decision rules — precedence (`arbiter.py`)

Rules are applied **in order**; the first match wins. Signals from later rules are still recorded in the output.

| # | Condition | Decision | Route | Cites |
| --- | --- | --- | --- | --- |
| 1 | Invalid input / unknown policy / pipeline error | `undetermined` | `human_review` | error state |
| 2 | Incident date outside the policy period | `not_covered` | `automatic` | C-01 |
| 3 | Incident type not covered (e.g. mechanical failure, or policy without `collision_damage`) | `not_covered` | `automatic` | C-02 |
| 4 | Key evidence missing (no repair estimate, or no usable damage image) | `undetermined` | `human_review` | C-03 |
| 5 | Material contradictions, or fraud score ≥ 0.6 | `undetermined` | `fraud_review` | C-01, C-04 |
| 6 | Any key evidence with confidence < 0.7, or consistency = `ambiguous` | `undetermined` | `human_review` | C-03 |
| 7 | Otherwise | `covered` | `automatic` | C-01, C-05; amount = estimate − deductible |

**Why coverage comes before fraud (CLM-SYN-004):** when the policy does not cover the event, nothing is paid, so a fraud review would change nothing. The attachment mismatch is still recorded as a fraud signal and reported. This refines the kit's `fraud_risk: low` label and is documented in the report.

**Offline mode (no API key / no YOLO) — revised:** the starter-kit images are SVGs (the Claude API does not take SVG), so they are read by the **SVG annotation reader** (title/desc/text + red damage marker, confidence 0.85, provenance `svg-annotation`) → CLM-SYN-001 still passes `covered/automatic` offline. Raster photos use the vision cache, then Claude; with neither, the image is `fallback-no-model` (confidence 0.3) → `human_review` (D6): a real photo is never auto-approved without a perception model. Tests cover cache replay, fallback, and invalid model output.

**Fraud risk mapping:** `score < 0.3` low · `0.3–0.6` medium · `≥ 0.6` high · `unknown` when key evidence or the policy is missing. When nothing can be paid (D2/D3) signals are reported as informational (score 0 → `low`). Thresholds are tuned on the 4 provided cases only, then **frozen** before the held-out run.

### Project layout

```text
vericlaim/
  __init__.py
  __main__.py          # CLI: python -m vericlaim run <claims.json> --out results/
  models.py            # Pydantic: Claim, Policy, Evidence, EvidenceStore, Decision
  ingest.py            # load + normalize both claim formats, validation
  agents/
    form_agent.py
    document_agent.py
    image_agent.py     # Claude vision -> fallback (rules / YOLO)
    contract_agent.py  # policy lookup + BM25 clause retrieval
  consistency.py
  fraud.py
  arbiter.py           # precedence table (section D)
  citations.py
  letter.py            # P2
  pipeline.py          # orchestrator + timings + error states
contracts/             # + claim.schema.json, decision.schema.json
data/sample-claim-png/ # rasterized synthetic images (committed)
data/team-cases/       # our held-out cases
models/                # best.pt if trained (< 25 MB)
notebooks/colab_svg_and_yolo.ipynb
scripts/evaluate.py
tests/
  test_required_cases.py
  test_perturbations.py
  test_blind_arbiter.py
  test_citations.py
app.py                 # P2 streamlit demo
results/               # example-decision.json, metrics.json, metrics.md (committed)
report/                # PDF report
```

---

## 0. Setup — Day 1 morning (P0)

- [x] Fork `HackShield-Graduate-Hackathon-2026-Data-AI-Challenge` on GitHub → https://github.com/zouhairi1/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge (team **Elevate**)
- [x] Point the existing clone at the fork (the email overrides `COLLABORATION.md`), keeping the organisers' repo as `upstream` (user runs these; Claude never pushes):
      `git remote rename origin upstream`
      `git remote add origin https://github.com/<fork-owner>/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git`
      `git fetch origin` · `git remote -v`
- [ ] Fork owner adds the other teammate as collaborator (fork → Settings → Collaborators → Add people)
- [ ] Create the branch, **using the exact team name from registration**: `git checkout -b BRANCH_Elevate`
- [x] Add to `.gitignore`: `data/vehide/*`, `!data/vehide/README.md`, `.venv/`, `results/runs/`
- [ ] Copy `.env.example` → `.env` and set `LLM_API_KEY` (+ optional `LLM_MODEL`), or use `ant auth login` + `VERICLAIM_USE_CLAUDE=1`. Never commit `.env`
- [ ] Create the environment:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1   # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```
- [ ] **API smoke test (~30 s):** run the image agent once on one PNG/JPG (code in `vericlaim/agents/image_agent.py`, never run live yet). Check auth, structured output, `usage` tokens and latency
- [x] ~~Colab: convert the 3 SVGs → PNGs~~ — **not needed**: SVGs are read directly by the SVG annotation reader
- [ ] **Send to the official mailbox today:**
  - [ ] How should clauses be cited (`C-01` or `ev-…` evidence ids)?
  - [ ] How is the PDF report submitted (committed to the fork, or by email)?
- [ ] (P2) Download VehiDE into `data/vehide/` only if the YOLO track is attempted (check the Apache 2.0 license)

---

## 1. Known issues in the starter kit → our handling (P0 to document)

Each item goes in the README **and** in the report section "Modifications made to the starter project".

- [x] **Citation format conflict:** the schema requires `ev-…` ids, but the expected results cite `C-01`.
      → Contract evidence `ev-contract-c-01`…`c-05` with `attributes.clause_id`; the decision lists both `evidence_ids` and `clause_ids`.
- [x] **CLM-SYN-004:** the attached estimate is a €1,850 bodywork quote vs a €3,100 engine-failure claim, and the policy covers only `third_party_liability`.
      → `not_covered` / `automatic` / C-02 (rule D3), and the mismatch is recorded as a signal.
- [x] **CLM-SYN-002:** the only image (front bumper) shows **no damage** for €4,200 claimed, and the estimate is missing.
      → `human_review` / C-03 (rule D4); the image/claim mismatch is recorded.
- [x] **CLM-SYN-003:** the estimate is dated 2026-11-18, **before** the 2026-11-25 incident, and €9,800 is declared vs €1,850 in the estimate.
      → `fraud_review` / C-01 + C-04 (rule D5).
- [x] **Two claim formats** (`sample-claim` vs `synthetic-dataset`) → one normalizer.
- [x] **`POL-SYN-001`** is missing from `policies.json` → `invalid_input` → human review (rule D1).
- [x] **"PDF" is a `.txt`, images are SVG** → `.txt`/`.pdf` supported (pypdf); SVGs read by the annotation reader (no PNG conversion needed).

---

## 2. Data contracts — Day 1 (P0)

- [x] Pydantic models mirroring `contracts/evidence-store.schema.json` (kept compatible)
- [ ] `contracts/claim.schema.json`: the normalized input
- [x] EvidenceStore extension (backward-compatible): fraud signals as `{signal, weight, evidence_ids}`, plus `status` / `errors`
- [ ] `contracts/decision.schema.json`: `claim_id, decision, route, fraud_score, fraud_risk, fraud_signals, eligible_amount_eur, citations{evidence_ids, clause_ids}, confidence, needs_human_review, explanation, errors`
- [x] Error states: `invalid_input`, `low_quality`, `extraction_failed`, `citation_invalid`, `needs_human_review`

---

## 3. Pipeline — Days 1–2 (Pts 25 completeness, 20 multimodal)

**P0, Day 1**
- [x] Validation: schema, attachments exist, supported types, policy exists
- [x] Form agent → `ev-form-*` (date, type, description, amount, policy)
- [x] Document agent → `ev-pdf-*` (amount, estimate date, zones, vehicle)
- [x] Contract agent → policy (dates, coverage, deductible) + BM25 clauses → `ev-contract-c-0x`
- [x] Image fallback agent → `ev-image-*` with low confidence / `low_quality`
- [x] Fraud aggregator: weighted signals citing evidence ids
- [x] Blind arbiter with the precedence table (section D)
- [x] Citation validator → `citation_invalid`, output rejected
- [x] Orchestrator writes `results/<claim_id>/{evidence-store,decision,trace}.json` with per-step timings
- [x] CLI: `python -m vericlaim run data/synthetic-dataset/claims.json --out results/`

**P0, Day 2**
- [x] Consistency auditor: incident date vs estimate date, declared vs estimated amount, declared zone vs image zone vs estimate zones, incident type vs coverage

**P1, Day 2**
- [x] Claude vision image agent (structured output, one retry, then `extraction_failed` → fallback)

**P2**
- [ ] YOLO inference as a second image opinion (only if trained)
- [ ] Decision letter generator

---

## 4. Tests — Day 2 (Pts 15 evaluation, 10 code)

**P0**
- [x] `CLM-SYN-001` → `covered`, `automatic`, low risk, C-01 + C-05, eligible = 1850 − 300 = **1550 EUR**
- [x] `CLM-SYN-002` → `human_review`, C-03, no invented conclusion
- [x] `CLM-SYN-003` → `fraud_review`, contradictions listed, C-01 + C-04, no accusation
- [x] `CLM-SYN-004` → `not_covered`, `automatic`, C-02, mismatch signal recorded
- [x] Perturbation: missing attachment
- [x] Perturbation: incident date outside the policy period
- [x] Perturbation: unreadable/corrupted file
- [x] Invalid model output (malformed JSON) → rejected and logged
- [x] Invented citation → `citation_invalid`
- [x] Blind arbiter: raw files hidden → same decision
- [x] `results/example-decision.json` generated by `scripts/evaluate.py` (commit it with the first push)

**P1**
- [ ] **Held-out set:** 8–12 extra synthetic cases in `data/team-cases/`, written **before** final tuning and run only once thresholds are frozen

---

## 5. Metrics — Day 2 evening → Day 3 (Pts 15 fraud/decision, 15 evaluation)

Each figure is reported as *(measured)* or *(estimated)*, and separately for **provided cases** vs **held-out cases**.

**P0**
- [x] `scripts/evaluate.py` → `results/metrics.json` + `results/metrics.md`
- [x] Decision accuracy and routing accuracy
- [x] Human-review rate
- [x] Rate of decisions without a valid citation (**must be 0 %**)
- [x] Latency mean and p95 per claim, failure rate per agent
- [x] Cost per claim (from logged `usage`)
- [ ] Examples: ≥ 2 correct predictions, ≥ 1 error, ≥ 1 false positive, each explained

**P1**
- [x] Fraud: precision / recall / F1, confusion matrix, score distribution, chosen threshold (held-out set)
- [x] Extraction exact match (date, amount, zone)
- [ ] Schema errors and regenerated outputs count

**P2**
- [ ] YOLO metrics on the VehiDE validation split (mAP / F1)

---

## 6. Demo — Day 3 (Pts 5 presentation, 10 traceability)

- [ ] **P0 CLI demo:** normal case (001) → suspicious case (003) → degraded case (missing file), showing EvidenceStore ids, decision, citations, fraud score and limits
- [ ] P0 screenshots for the report
- [ ] P2 Streamlit UI showing the same flow
- [ ] Prepared answers: deterministic vs probabilistic parts? How is the arbiter kept blind? How are invented citations detected? Which cases always go to a human? What remains unmeasured?

---

## 7. README for our fork (P0)

- [ ] Overview + architecture diagram (section C)
- [ ] Install: `pip install -r requirements.txt`, `.env`, optional extras
- [ ] Run: CLI, tests, `evaluate.py`, (demo)
- [ ] Output format + links to the schemas
- [ ] Results table for the 4 synthetic cases *(measured)*
- [ ] Decision precedence (section D)
- [ ] Datasets and licenses (synthetic pack; VehiDE Apache 2.0 if used; Ultralytics AGPL-3.0 if used)
- [ ] Starter-kit issues and our choices (section 1)
- [ ] Limitations, latency, cost

---

## 8. PDF report — Day 3 (P0, every section the email requires)

- [ ] Table: **team name (same as registration)**, group members, emails — ⚠ emails are personal data: submit this PDF through the channel the mailbox confirms; if a copy is committed to the public fork, remove the emails from that copy
- [ ] Project description
- [ ] Implemented architecture and workflow (diagram + precedence table)
- [ ] Datasets used and their sources (+ licenses)
- [ ] Models, algorithms and technologies used
- [ ] Modifications made to the starter project (section 1)
- [ ] Test cases and experimental protocol (provided vs held-out split, frozen thresholds, perturbations)
- [ ] Results and evaluation metrics (*measured* vs *estimated* tags)
- [ ] Examples of correct predictions, errors and false positives
- [ ] Fraud-detection performance (stated as risk signals, not proof)
- [ ] Decision accuracy and human-review rate
- [ ] Processing time, estimated cost, system limitations
- [ ] Challenges encountered and future improvements (YOLO, real PDFs, audio, larger test set)
- [ ] Export to PDF; submit as the mailbox answer says (default: commit to `report/VeriClaim_<SquadName>.pdf`)

---

## 9. Final submission check — Dec 11, before 20:00 (P0)

- [ ] `git grep -i -E "api_key|secret|password|sk-ant"` finds nothing sensitive; `.env` is not tracked
- [ ] No datasets committed: `git ls-files | grep -i vehide` shows only the README
- [ ] `git status`: `results/*.json|md`, the PNGs and `models/best.pt` (if any) are tracked
- [ ] No personal data in the commits
- [ ] Fresh clone of the fork → follow the README → `pytest` passes, with **and without** an API key
- [ ] Everything is pushed to `BRANCH_<SquadName>` in our fork; the fork is visible to the evaluators
- [ ] PDF report submitted
- [ ] Submission confirmation kept (screenshot / email)
