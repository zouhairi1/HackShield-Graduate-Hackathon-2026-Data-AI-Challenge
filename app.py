"""VeriClaim demo UI:  streamlit run app.py

Pages
  1. Analyse a claim  - pick a claim (supplied, PNG, held-out, perturbed) or upload your own files,
                        see each specialist's evidence, the EvidenceStore, the decision and its citations.
  2. Review queue     - every claim routed to a human (human_review / fraud_review), with approve /
                        override + mandatory reason, appended to results/review-log.jsonl.
  3. Metrics          - the measured results (results/*.md).

Deep links (used for the report screenshots): ?page=Analyse%20a%20claim&split=0&claim=CLM-SYN-003
Offline by default: images are read from the recorded vision cache or the SVG annotations.
Tick "Live vision model" in the sidebar to call the provider configured in .env.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import dotenv_values

from vericlaim.ingest import load_claims
from vericlaim.pipeline import process

ROOT = Path(__file__).resolve().parent
SPLITS = {
    "Supplied cases (SVG photos)": ROOT / "data/synthetic-dataset/claims.json",
    "Supplied cases (PNG photos, vision model)": ROOT / "data/synthetic-dataset-png/claims.json",
    "Held-out split (labels by a teammate)": ROOT / "data/team-cases/claims.json",
    "Perturbed split (49 robustness cases)": ROOT / "data/perturbed/claims.json",
}
REVIEW_LOG = ROOT / "results" / "review-log.jsonl"
VISION_KEYS = ["VISION_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL", "ANTHROPIC_API_KEY", "NVIDIA_API_KEY"]
ROUTE_COLOR = {"automatic": "green", "human_review": "orange", "fraud_review": "red"}
DECISION_ICON = {"covered": "✅", "not_covered": "⛔", "undetermined": "❔"}

st.set_page_config(page_title="VeriClaim", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------- setup
def set_live_vision(on: bool) -> None:
    """Live = load the provider from .env; offline = remove it (cache / SVG reader still work)."""
    env = dotenv_values(ROOT / ".env") if on else {}
    for k in VISION_KEYS:
        if on and env.get(k):
            os.environ[k] = env[k]
        else:
            os.environ.pop(k, None)


@st.cache_data(show_spinner=False)
def run_claim(raw_json: str, base_dir: str, live: bool) -> dict:
    store, dec, meta = process(json.loads(raw_json), Path(base_dir))
    return {"store": json.loads(store.model_dump_json()), "decision": json.loads(dec.model_dump_json()), "meta": meta}


def claims_of(path: Path) -> list[dict]:
    return load_claims(path) if path.is_file() else []


def expected_of(path: Path) -> dict:
    exp = path.parent / "expected.json"
    return json.loads(exp.read_text(encoding="utf-8")) if exp.is_file() else {}


QP = st.query_params  # deep links, e.g. ?page=Review%20queue&split=2&claim=CLM-HO-014


def _idx(options: list, value) -> int:
    return options.index(value) if value in options else 0


def linkify(text: str) -> str:
    return re.sub(r"\[(ev-[a-z0-9-]+(?:,\s*ev-[a-z0-9-]+)*)\]",
                  lambda m: " ".join(f"`{x.strip()}`" for x in m.group(1).split(",")), text)


# ---------------------------------------------------------------- views
def show_result(res: dict, expected: dict | None = None) -> None:
    store, dec, meta = res["store"], res["decision"], res["meta"]
    ev_by_id = {e["evidence_id"]: e for e in store["evidences"]}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Decision", f"{DECISION_ICON[dec['decision']]} {dec['decision']}")
    c2.markdown(f"**Route**  \n:{ROUTE_COLOR[dec['route']]}[**{dec['route']}**]  \nrule `{dec['rule']}`")
    c3.metric("Eligible amount", "—" if dec["eligible_amount_eur"] is None else f"{dec['eligible_amount_eur']:,.0f} EUR")
    c4.metric("Fraud risk", f"{dec['fraud_risk']} ({dec['fraud_score']:.2f})")
    if dec["status"] == "rejected":
        st.error("Decision REJECTED by the citation validator: " + "; ".join(e["message"] for e in dec["errors"]))
    if expected:
        ok = expected.get("coverage_decision") == dec["decision"] and expected.get("route") == dec["route"]
        (st.success if ok else st.warning)(
            f"Expected label: {expected.get('coverage_decision')} / {expected.get('route')} "
            f"{expected.get('required_citations')} — {'match' if ok else 'MISMATCH'}")

    st.markdown("#### Explanation")
    st.info(linkify(dec["explanation"]))

    st.markdown("#### Citations")
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Contract clauses**")
        for cid in dec["citations"]["clause_ids"]:
            ev = ev_by_id.get(f"ev-contract-{cid.lower()}")
            with st.expander(f"{cid} — {ev['attributes']['title'] if ev else '?'}", expanded=True):
                st.write(ev["claim"] if ev else "clause not found")
    with cols[1]:
        st.markdown("**Evidence cited**")
        for eid in dec["citations"]["evidence_ids"]:
            ev = ev_by_id.get(eid)
            with st.expander(f"`{eid}` ({ev['source_type'] if ev else '?'})"):
                if ev:
                    st.write(ev["claim"])
                    st.caption(f"source: {ev['source_ref']} · confidence {ev['confidence']} · provenance {ev['provenance']}")

    if dec["fraud_signals"]:
        st.markdown("#### Fraud signals")
        st.dataframe(pd.DataFrame([{"signal": s["code"], "weight": s["weight"],
                                    "informational": s["informational"], "why": s["signal"],
                                    "evidence": ", ".join(s["evidence_ids"])} for s in dec["fraud_signals"]]),
                     hide_index=True, width="stretch")
    issues = store.get("consistency", {}).get("issue_details", [])
    if issues:
        st.markdown(f"#### Consistency: **{store['consistency']['status']}**")
        st.dataframe(pd.DataFrame([{"issue": i["code"], "severity": i["severity"], "message": i["message"],
                                    "evidence": ", ".join(i["evidence_ids"])} for i in issues]),
                     hide_index=True, width="stretch")

    st.markdown("#### EvidenceStore (what each specialist produced)")
    st.dataframe(pd.DataFrame([{"evidence_id": e["evidence_id"], "source": e["source_type"], "claim": e["claim"],
                                "confidence": e["confidence"], "provenance": e["provenance"]}
                               for e in store["evidences"]]), hide_index=True, width="stretch")
    if store["errors"]:
        st.markdown("#### Pipeline errors (handled as states, never a crash)")
        st.dataframe(pd.DataFrame(store["errors"]), hide_index=True, width="stretch")

    with st.expander(f"Trace — {meta['total_ms']} ms"):
        st.dataframe(pd.DataFrame(meta["steps"]), hide_index=True, width="stretch")
        if meta["llm_usage"]:
            st.write("LLM usage", meta["llm_usage"])
    with st.expander("Raw JSON (decision.json / evidence-store.json)"):
        st.json({"decision": dec, "evidence_store": store}, expanded=False)


def page_analyse(live: bool) -> None:
    st.title("🛡️ VeriClaim — analyse a claim")
    mode = st.radio("Source", ["Choose a test claim", "Upload my own claim"], horizontal=True)
    if mode == "Choose a test claim":
        split = st.selectbox("Split", list(SPLITS), index=int(QP.get("split", 0)))
        path = SPLITS[split]
        claims = claims_of(path)
        if not claims:
            st.warning(f"{path.relative_to(ROOT)} not found")
            return
        labels = {c["claim_id"]: c for c in claims}
        exp = expected_of(path)
        cid = st.selectbox("Claim", list(labels), index=_idx(list(labels), QP.get("claim")), format_func=lambda k: f"{k} — {labels[k].get('_scenario') or (labels[k].get('incident') or {}).get('description', '')}"[:110])
        raw = labels[cid]
        with st.expander("Claim file"):
            st.json(raw)
        with st.spinner("Running the pipeline…"):
            res = run_claim(json.dumps(raw), str(path.parent), live)
        show_result(res, exp.get(cid))
        return

    with st.form("upload"):
        a, b, c = st.columns(3)
        policy = a.selectbox("Policy", ["POL-SYN-AUTO-001", "POL-SYN-AUTO-002", "POL-SYN-AUTO-003", "POL-SYN-AUTO-004"])
        inc_date = b.date_input("Incident date", value=date(2026, 11, 17))
        inc_type = c.selectbox("Incident type", ["collision", "mechanical_failure", "glass", "theft", "other"])
        desc = st.text_area("Description (EN or FR)", "Lateral impact while parking.")
        amount = st.number_input("Declared amount (EUR)", min_value=0.0, value=1850.0, step=50.0)
        files = st.file_uploader("Attachments: damage photos (png/jpg/svg) and repair estimate (txt/pdf)",
                                 accept_multiple_files=True)
        go = st.form_submit_button("Analyse")
    if not go:
        return
    tmp = Path(tempfile.mkdtemp(prefix="vericlaim-"))
    names = []
    for f in files or []:
        (tmp / f.name).write_bytes(f.getvalue())
        names.append(f.name)
    raw = {"claim_id": "CLM-UPLOAD-" + datetime.now().strftime("%H%M%S"), "policy_id": policy,
           "incident": {"date": inc_date.isoformat(), "type": inc_type, "description": desc},
           "estimated_amount_eur": amount, "attachments": names, "reported_by": "policyholder"}
    with st.spinner("Running the pipeline…"):
        res = run_claim(json.dumps(raw), str(tmp), live)
    show_result(res)


def page_queue(live: bool) -> None:
    st.title("🧑‍⚖️ Human review queue")
    st.caption("Claims the system refuses to decide alone. A reviewer approves the proposal or overrides it; "
               "every action is logged with its reason (results/review-log.jsonl).")
    split = st.selectbox("Split", list(SPLITS), index=int(QP.get("split", 2)))
    path = SPLITS[split]
    rows = []
    for raw in claims_of(path):
        res = run_claim(json.dumps(raw), str(path.parent), live)
        d = res["decision"]
        if d["needs_human_review"] or d["route"] != "automatic":
            rows.append((raw, res))
    done = {}
    if REVIEW_LOG.is_file():
        for line in REVIEW_LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["claim_id"]] = r
    st.markdown(f"**{len(rows)}** claims in the queue · **{sum(r[0]['claim_id'] in done for r in rows)}** reviewed")
    st.dataframe(pd.DataFrame([{"claim": raw["claim_id"], "route": res["decision"]["route"],
                                "rule": res["decision"]["rule"], "proposal": res["decision"]["decision"],
                                "fraud": f"{res['decision']['fraud_risk']} {res['decision']['fraud_score']:.2f}",
                                "reviewed": done.get(raw["claim_id"], {}).get("action", "")}
                               for raw, res in rows]), hide_index=True, width="stretch")
    if not rows:
        return
    ids = [r[0]["claim_id"] for r in rows]
    cid = st.selectbox("Open a claim", ids, index=_idx(ids, QP.get("claim")))
    raw, res = next(r for r in rows if r[0]["claim_id"] == cid)
    show_result(res, expected_of(path).get(cid))
    st.markdown("### Reviewer decision")
    with st.form(f"review-{cid}"):
        action = st.radio("Action", ["approve proposal", "override"], horizontal=True)
        a, b = st.columns(2)
        new_dec = a.selectbox("Final decision", ["covered", "not_covered", "undetermined"])
        new_amt = b.number_input("Final amount (EUR)", min_value=0.0, value=0.0, step=50.0)
        reviewer = st.text_input("Reviewer")
        reason = st.text_area("Reason (required)")
        if st.form_submit_button("Save"):
            if not reason.strip() or not reviewer.strip():
                st.error("Reviewer and reason are required.")
            else:
                d = res["decision"]
                entry = {"time": datetime.now().isoformat(timespec="seconds"), "claim_id": cid, "reviewer": reviewer,
                         "action": action, "system_decision": d["decision"], "system_route": d["route"],
                         "system_rule": d["rule"],
                         "final_decision": d["decision"] if action == "approve proposal" else new_dec,
                         "final_amount_eur": d["eligible_amount_eur"] if action == "approve proposal" else new_amt,
                         "reason": reason}
                REVIEW_LOG.parent.mkdir(exist_ok=True)
                with open(REVIEW_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                st.success(f"Saved: {action} → {entry['final_decision']}")
    if cid in done:
        st.caption(f"Last review: {done[cid]}")


def page_metrics() -> None:
    st.title("📊 Measured results")
    for title, f in [("Pipeline evaluation (provided / perturbed / held-out)", "metrics.md"),
                     ("Official held-out result (first run, before fixes)", "metrics-before-fixes.md"),
                     ("Fraud model on real labels (Kaggle)", "fraud_model_metrics.md"),
                     ("Image agent on real photos (VehiDE)", "vehide_metrics.md")]:
        p = ROOT / "results" / f
        with st.expander(title, expanded=f == "metrics.md"):
            st.markdown(p.read_text(encoding="utf-8") if p.is_file() else f"_{f} not generated yet_")


# ---------------------------------------------------------------- main
st.sidebar.title("VeriClaim")
PAGES = ["Analyse a claim", "Review queue", "Metrics"]
page = st.sidebar.radio("Page", PAGES, index=_idx(PAGES, QP.get("page")))
live = st.sidebar.checkbox("Live vision model (uses .env provider)", value=False,
                           help="Off: recorded model outputs (cache) and SVG annotations only — no API call.")
set_live_vision(live)
st.sidebar.caption("Deterministic decision rules D1–D7 · every decision cites evidence ids and contract clauses · "
                   "no API key needed offline.")
{"Analyse a claim": lambda: page_analyse(live), "Review queue": lambda: page_queue(live),
 "Metrics": page_metrics}[page]()
