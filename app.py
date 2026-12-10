"""VeriClaim demo UI:  streamlit run app.py

Pages
  1. Analyse a claim  - pick a claim (supplied, PNG, held-out, perturbed) or upload your own files,
                        see the decision, its citations, fraud and consistency checks, the EvidenceStore.
  2. Review queue     - every claim routed to a human (human_review / fraud_review), with approve /
                        override + mandatory reason, appended to results/review-log.jsonl.
  3. Metrics          - the measured results (results/*.md and *.json).

Deep links (used for the report screenshots): ?page=Analyse%20a%20claim&split=0&claim=CLM-SYN-003
Offline by default: images are read from the recorded vision cache or the SVG annotations.
Switch on "Live vision model" in the sidebar to call the provider configured in .env.
Theme: .streamlit/config.toml (navy sidebar, royal-blue accent; green/amber/red only for outcomes).
"""
from __future__ import annotations

import html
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

# outcome -> (label, tone); tones map to the status palette in CSS
DECISION = {"covered": ("Covered", "ok"), "not_covered": ("Not covered", "risk"),
            "undetermined": ("Undetermined", "neutral")}
ROUTE = {"automatic": ("Automatic", "ok"), "human_review": ("Human review", "warn"),
         "fraud_review": ("Fraud review", "risk")}
RISK = {"low": ("Low", "ok"), "medium": ("Medium", "warn"), "high": ("High", "risk"),
        "unknown": ("Not assessed", "neutral")}
TONE_HEX = {"ok": "#0F7B5F", "warn": "#B76E00", "risk": "#C2362F", "neutral": "#5B6B82", "info": "#2457D6"}

st.set_page_config(page_title="VeriClaim · Claims intelligence", page_icon="🛡️", layout="wide")

CSS = """
<style>
:root{
  --ink:#0F172A; --muted:#5B6B82; --line:#E3E8F0; --card:#FFFFFF; --canvas:#F5F7FB;
  --brand:#2457D6; --brand-soft:#EAF0FD; --navy:#0B1B33;
  --ok:#0F7B5F; --ok-soft:#E6F4EF; --warn:#B76E00; --warn-soft:#FDF3E1;
  --risk:#C2362F; --risk-soft:#FBEAE8; --neutral:#5B6B82; --neutral-soft:#EEF1F5;
}
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select{
  font-family:"Inter","Segoe UI",system-ui,-apple-system,sans-serif;
}
.block-container{padding-top:2.2rem; padding-bottom:3rem; max-width:1320px;}
header[data-testid="stHeader"]{background:transparent;}
.stAppDeployButton, [data-testid="stStatusWidget"]{display:none;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] > div{padding-top:1.2rem;}
.vc-brand{display:flex; align-items:center; gap:.7rem; padding:.2rem 0 1.1rem 0;
  border-bottom:1px solid #22385C; margin-bottom:1.1rem;}
.vc-brand-mark{width:40px; height:40px; border-radius:11px; display:grid; place-items:center;
  background:linear-gradient(135deg,#2F6BFF 0%,#1B3FA8 100%); box-shadow:0 6px 16px rgba(36,87,214,.35);}
.vc-brand-name{font-size:1.18rem; font-weight:700; color:#FFFFFF; letter-spacing:.2px; line-height:1.1;}
.vc-brand-tag{font-size:.74rem; color:#8EA2C0; letter-spacing:.4px; text-transform:uppercase; margin-top:2px;}
.vc-side-label{font-size:.7rem; font-weight:600; letter-spacing:.9px; text-transform:uppercase;
  color:#7D8FAD; margin:.4rem 0 .35rem 0;}
section[data-testid="stSidebar"] [role="radiogroup"]{gap:.15rem; width:100%;}
section[data-testid="stSidebar"] [role="radiogroup"] > div{width:100%;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]{
  width:100% !important; box-sizing:border-box; padding:.55rem .75rem; border-radius:9px; margin:0;
  transition:background .15s; cursor:pointer;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover{background:#14294A !important;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked){
  background:#1C3766 !important; box-shadow:inset 3px 0 0 #7EA6FF;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]){display:none;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p{font-size:.94rem; font-weight:500;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p{color:#FFFFFF; font-weight:600;}
.vc-side-card{border:1px solid #22385C; background:#10233F; border-radius:10px; padding:.75rem .85rem;
  font-size:.8rem; color:#B7C4D9; line-height:1.5; margin-top:.4rem;}
.vc-side-card b{color:#E6ECF5; font-weight:600;}
.vc-side-note{font-size:.72rem; color:#7D8FAD; line-height:1.45; margin-top:.9rem;}

/* ---------- page header ---------- */
.vc-hero{margin-bottom:1.3rem;}
.vc-eyebrow{font-size:.74rem; font-weight:700; letter-spacing:1.1px; text-transform:uppercase; color:var(--brand);}
.vc-title{font-size:1.9rem; font-weight:750; color:var(--ink); letter-spacing:-.4px; margin:.15rem 0 .25rem 0;}
.vc-sub{font-size:.98rem; color:var(--muted); max-width:860px; line-height:1.55;}
.vc-section{font-size:.78rem; font-weight:700; letter-spacing:.9px; text-transform:uppercase;
  color:var(--muted); margin:1.4rem 0 .6rem 0;}

/* ---------- KPI tiles ---------- */
.vc-kpis{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.9rem; margin:.4rem 0 1rem 0;}
.vc-kpi{background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem;
  box-shadow:0 1px 2px rgba(15,23,42,.04),0 4px 14px rgba(15,23,42,.04); position:relative; overflow:hidden;}
.vc-kpi::before{content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--accent,#2457D6);}
.vc-kpi-label{font-size:.74rem; font-weight:600; letter-spacing:.7px; text-transform:uppercase; color:var(--muted);}
.vc-kpi-value{font-size:1.55rem; font-weight:700; color:var(--ink); margin:.35rem 0 .2rem 0; line-height:1.2;}
.vc-kpi-sub{font-size:.8rem; color:var(--muted);}
.vc-meter{height:6px; background:#EDF1F7; border-radius:99px; overflow:hidden; margin-top:.5rem;}
.vc-meter > span{display:block; height:100%; border-radius:99px;}

/* ---------- pills, chips ---------- */
.vc-pill{display:inline-flex; align-items:center; gap:.4rem; padding:.28rem .7rem; border-radius:99px;
  font-size:.95rem; font-weight:650; line-height:1.2;}
.vc-pill::before{content:""; width:8px; height:8px; border-radius:50%; background:currentColor;}
.vc-pill.sm{font-size:.78rem; padding:.18rem .55rem;}
.vc-ok{color:var(--ok); background:var(--ok-soft);}
.vc-warn{color:var(--warn); background:var(--warn-soft);}
.vc-risk{color:var(--risk); background:var(--risk-soft);}
.vc-neutral{color:var(--neutral); background:var(--neutral-soft);}
.vc-info{color:var(--brand); background:var(--brand-soft);}
.vc-chip{display:inline-block; font-family:"Cascadia Code",Consolas,ui-monospace,monospace; font-size:.78rem;
  padding:.08rem .45rem; border-radius:6px; background:var(--brand-soft); color:#1B3FA8;
  border:1px solid #D3DFFB; margin:0 .1rem; white-space:nowrap;}
.vc-chip.clause{background:#F1ECFD; color:#5B34C7; border-color:#E0D6FA;}
.vc-src{font-size:.7rem; font-weight:600; letter-spacing:.6px; text-transform:uppercase; color:var(--muted);
  background:var(--neutral-soft); padding:.12rem .45rem; border-radius:5px;}

/* ---------- cards ---------- */
.vc-card{background:var(--card); border:1px solid var(--line); border-radius:12px; padding:.9rem 1rem;
  margin-bottom:.7rem; box-shadow:0 1px 2px rgba(15,23,42,.04);}
.vc-card-head{display:flex; align-items:center; gap:.55rem; flex-wrap:wrap; margin-bottom:.45rem;}
.vc-card-title{font-weight:650; color:var(--ink); font-size:.93rem;}
.vc-card-body{color:#334155; font-size:.88rem; line-height:1.55; white-space:pre-line;}
.vc-card-meta{color:var(--muted); font-size:.76rem; margin-top:.5rem;}
.vc-explain{background:var(--card); border:1px solid var(--line); border-left:4px solid var(--brand);
  border-radius:12px; padding:1rem 1.2rem; font-size:.97rem; line-height:1.65; color:#1E293B;}
.vc-banner{display:flex; align-items:center; gap:.7rem; flex-wrap:wrap; border-radius:12px;
  padding:.7rem 1rem; font-size:.88rem; margin:.2rem 0 1rem 0; border:1px solid transparent;}
.vc-banner.ok{background:var(--ok-soft); border-color:#C6E6DA; color:#0B5E48;}
.vc-banner.warn{background:var(--warn-soft); border-color:#F3DDB1; color:#8A5300;}
.vc-banner.risk{background:var(--risk-soft); border-color:#F2C9C5; color:#9A2A24;}
.vc-banner b{font-weight:700;}

/* ---------- streamlit widgets ---------- */
.stTabs [data-baseweb="tab-list"]{gap:.3rem; border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{padding:.55rem .9rem; font-weight:600;}
.stTabs h1{font-size:1.35rem !important; margin-top:.6rem;} .stTabs h2{font-size:1.1rem !important;}
.stTabs h3{font-size:1rem !important;}
div[data-testid="stExpander"] details{background:var(--card); border-radius:12px;}
div[data-testid="stForm"]{background:var(--card); border-radius:14px; padding:1.2rem 1.3rem;}
div[data-testid="stDataFrame"]{border-radius:10px; overflow:hidden;}
.stButton button, .stFormSubmitButton button{font-weight:600; border-radius:9px;}
@media (max-width:1000px){ .vc-kpis{grid-template-columns:repeat(2,minmax(0,1fr));} }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SHIELD = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" '
          'stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
          '<path d="m9 12 2 2 4-4"/></svg>')


# ---------------------------------------------------------------- helpers
def esc(x) -> str:
    return html.escape(str(x))


def ui(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def pill(label: str, tone: str, small: bool = False) -> str:
    return f'<span class="vc-pill vc-{tone}{" sm" if small else ""}">{esc(label)}</span>'


def chips(text: str) -> str:
    """Escape text, then turn [ev-a, ev-b] references into evidence chips."""
    return re.sub(r"\[(ev-[a-z0-9-]+(?:,\s*ev-[a-z0-9-]+)*)\]",
                  lambda m: "".join(f'<span class="vc-chip">{x.strip()}</span>' for x in m.group(1).split(",")),
                  esc(text))


def hero(eyebrow: str, title: str, sub: str) -> None:
    ui(f'<div class="vc-hero"><div class="vc-eyebrow">{esc(eyebrow)}</div>'
       f'<div class="vc-title">{esc(title)}</div><div class="vc-sub">{esc(sub)}</div></div>')


def section(title: str) -> None:
    ui(f'<div class="vc-section">{esc(title)}</div>')


def kpi(label: str, value: str, sub: str = "", accent: str = "#2457D6", meter: float | None = None,
        meter_color: str | None = None) -> str:
    bar = "" if meter is None else (f'<div class="vc-meter"><span style="width:{max(0, min(1, meter)) * 100:.0f}%;'
                                    f'background:{meter_color or accent}"></span></div>')
    return (f'<div class="vc-kpi" style="--accent:{accent}"><div class="vc-kpi-label">{esc(label)}</div>'
            f'<div class="vc-kpi-value">{value}</div><div class="vc-kpi-sub">{sub}</div>{bar}</div>')


def kpi_row(tiles: list[str]) -> None:
    ui('<div class="vc-kpis">' + "".join(tiles) + "</div>")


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


def load_json(name: str) -> dict:
    p = ROOT / "results" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


QP = st.query_params  # deep links, e.g. ?page=Review%20queue&split=2&claim=CLM-HO-014


def _idx(options: list, value) -> int:
    return options.index(value) if value in options else 0


# ---------------------------------------------------------------- claim result
def show_result(res: dict, expected: dict | None = None) -> None:
    store, dec, meta = res["store"], res["decision"], res["meta"]
    ev_by_id = {e["evidence_id"]: e for e in store["evidences"]}
    d_label, d_tone = DECISION[dec["decision"]]
    r_label, r_tone = ROUTE[dec["route"]]
    k_label, k_tone = RISK.get(dec["fraud_risk"], (dec["fraud_risk"], "neutral"))
    amount = "—" if dec["eligible_amount_eur"] is None else f"{dec['eligible_amount_eur']:,.0f} €".replace(",", " ")

    kpi_row([
        kpi("Coverage decision", pill(d_label, d_tone), f"status · {esc(dec['status'])}", TONE_HEX[d_tone]),
        kpi("Route", pill(r_label, r_tone), f'rule <span class="vc-chip">{esc(dec["rule"])}</span>', TONE_HEX[r_tone]),
        kpi("Eligible amount", esc(amount), "after deductible, capped by the estimate", "#2457D6"),
        kpi("Fraud risk", f'{pill(k_label, k_tone)} <span style="font-size:1.05rem;color:#5B6B82">'
                          f'{dec["fraud_score"]:.2f}</span>',
            ("evidence incomplete · score not computed" if dec["fraud_risk"] == "unknown" else
             f"{len(dec['fraud_signals'])} signal(s) · thresholds 0.30 / 0.60"), TONE_HEX[k_tone],
            meter=dec["fraud_score"], meter_color=TONE_HEX[k_tone]),
    ])

    if dec["status"] == "rejected":
        ui('<div class="vc-banner risk"><b>Decision rejected by the citation validator</b> · '
           + esc("; ".join(e["message"] for e in dec["errors"])) + "</div>")
    if expected:
        ok = expected.get("coverage_decision") == dec["decision"] and expected.get("route") == dec["route"]
        cites = " ".join(f'<span class="vc-chip clause">{esc(c)}</span>' for c in expected.get("required_citations") or [])
        ui(f'<div class="vc-banner {"ok" if ok else "warn"}"><b>{"✓ Matches" if ok else "✗ Differs from"} the label</b>'
           f' · expected {esc(expected.get("coverage_decision"))} / {esc(expected.get("route"))} {cites}</div>')

    section("Why this decision")
    ui(f'<div class="vc-explain">{chips(dec["explanation"])}</div>')

    issues = store.get("consistency", {}).get("issue_details", [])
    t1, t2, t3, t4 = st.tabs([
        ":material/gavel: Citations",
        f":material/policy: Fraud & consistency ({len(dec['fraud_signals'])} · {len(issues)})",
        f":material/database: EvidenceStore ({len(store['evidences'])})",
        f":material/timeline: Trace · {meta['total_ms']:.0f} ms",
    ])

    with t1:
        left, right = st.columns(2, gap="large")
        with left:
            section("Contract clauses")
            for cid in dec["citations"]["clause_ids"]:
                ev = ev_by_id.get(f"ev-contract-{cid.lower()}")
                title = ev["attributes"].get("title", "") if ev else "clause not found"
                ui(f'<div class="vc-card"><div class="vc-card-head"><span class="vc-chip clause">{esc(cid)}</span>'
                   f'<span class="vc-card-title">{esc(title)}</span></div>'
                   f'<div class="vc-card-body">{esc(ev["claim"]) if ev else ""}</div></div>')
        with right:
            section("Evidence cited")
            for eid in dec["citations"]["evidence_ids"]:
                ev = ev_by_id.get(eid)
                if not ev:
                    ui(f'<div class="vc-card"><span class="vc-chip">{esc(eid)}</span> not found</div>')
                    continue
                ui(f'<div class="vc-card"><div class="vc-card-head"><span class="vc-chip">{esc(eid)}</span>'
                   f'<span class="vc-src">{esc(ev["source_type"])}</span></div>'
                   f'<div class="vc-card-body">{esc(ev["claim"])}</div>'
                   f'<div class="vc-card-meta">{esc(ev["source_ref"])} · confidence {ev["confidence"]:.2f}'
                   f' · {esc(ev["provenance"])}</div></div>')

    with t2:
        section("Fraud signals")
        if dec["fraud_signals"]:
            st.dataframe(
                pd.DataFrame([{"signal": s["code"], "weight": s["weight"], "informational": s["informational"],
                               "why": s["signal"], "evidence": ", ".join(s["evidence_ids"])}
                              for s in dec["fraud_signals"]]),
                hide_index=True, width="stretch",
                column_config={"weight": st.column_config.ProgressColumn("weight", min_value=0, max_value=1,
                                                                         format="%.2f")})
        else:
            st.caption("No fraud signal raised.")
        status = store.get("consistency", {}).get("status", "—")
        section(f"Consistency audit · {status}")
        if issues:
            st.dataframe(pd.DataFrame([{"issue": i["code"], "severity": i["severity"], "message": i["message"],
                                        "evidence": ", ".join(i["evidence_ids"])} for i in issues]),
                         hide_index=True, width="stretch")
        else:
            st.caption("Form, documents, photos and policy agree.")

    with t3:
        section("What each specialist produced")
        st.dataframe(
            pd.DataFrame([{"evidence_id": e["evidence_id"], "source": e["source_type"], "claim": e["claim"],
                           "confidence": e["confidence"], "provenance": e["provenance"]} for e in store["evidences"]]),
            hide_index=True, width="stretch",
            column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1,
                                                                         format="%.2f"),
                           "claim": st.column_config.TextColumn("claim", width="large")})
        if store["errors"]:
            section("Pipeline errors · handled as states, never a crash")
            st.dataframe(pd.DataFrame(store["errors"]), hide_index=True, width="stretch")

    with t4:
        section("Pipeline steps")
        st.dataframe(pd.DataFrame(meta["steps"]), hide_index=True, width="stretch")
        if meta["llm_usage"]:
            section("Vision model usage")
            st.dataframe(pd.DataFrame(meta["llm_usage"]), hide_index=True, width="stretch")
        with st.expander("Raw JSON · decision.json / evidence-store.json"):
            st.json({"decision": dec, "evidence_store": store}, expanded=False)


# ---------------------------------------------------------------- pages
def page_analyse(live: bool) -> None:
    hero("Claim analysis", "Analyse a claim",
         "Four specialist agents read the form, the estimates, the photos and the contract in parallel. "
         "A blind arbiter decides from validated evidence only, and every statement cites its source.")
    mode = st.segmented_control("Source", ["Test claim", "Upload my own claim"], default="Test claim",
                                label_visibility="collapsed") or "Test claim"
    if mode == "Test claim":
        a, b = st.columns([1, 2], gap="medium")
        split = a.selectbox("Dataset", list(SPLITS), index=int(QP.get("split", 0)))
        path = SPLITS[split]
        claims = claims_of(path)
        if not claims:
            st.warning(f"{path.relative_to(ROOT)} not found")
            return
        labels = {c["claim_id"]: c for c in claims}
        exp = expected_of(path)
        cid = b.selectbox("Claim", list(labels), index=_idx(list(labels), QP.get("claim")),
                          format_func=lambda k: f"{k} — {labels[k].get('_scenario') or (labels[k].get('incident') or {}).get('description', '')}"[:110])
        raw = labels[cid]
        with st.expander("Claim file (input JSON)", icon=":material/description:"):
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
        files = st.file_uploader("Attachments · damage photos (png/jpg/svg) and repair estimate (txt/pdf)",
                                 accept_multiple_files=True)
        go = st.form_submit_button("Analyse claim", type="primary", icon=":material/play_arrow:")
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
    hero("Human in the loop", "Review queue",
         "Claims the system refuses to decide alone. A reviewer approves the proposal or overrides it, "
         "and every action is logged with its reason.")
    split = st.selectbox("Dataset", list(SPLITS), index=int(QP.get("split", 2)))
    path = SPLITS[split]
    all_claims = claims_of(path)
    rows = []
    for raw in all_claims:
        res = run_claim(json.dumps(raw), str(path.parent), live)
        d = res["decision"]
        if d["needs_human_review"] or d["route"] != "automatic":
            rows.append((raw, res))
    done = {}
    if REVIEW_LOG.is_file():
        for line in REVIEW_LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["claim_id"]] = r
    n_fraud = sum(r[1]["decision"]["route"] == "fraud_review" for r in rows)
    n_rev = sum(r[0]["claim_id"] in done for r in rows)
    kpi_row([
        kpi("In queue", str(len(rows)), f"of {len(all_claims)} claims in this dataset", "#2457D6"),
        kpi("Fraud review", str(n_fraud), "suspicious · investigator", TONE_HEX["risk"]),
        kpi("Human review", str(len(rows) - n_fraud), "ambiguous or incomplete", TONE_HEX["warn"]),
        kpi("Reviewed", str(n_rev), "decisions logged with a reason", TONE_HEX["ok"],
            meter=n_rev / len(rows) if rows else 0),
    ])
    if not rows:
        st.info("Nothing to review: every claim in this dataset was decided automatically.")
        return
    df = pd.DataFrame([{"claim": raw["claim_id"], "route": ROUTE[res["decision"]["route"]][0],
                        "rule": res["decision"]["rule"], "proposal": DECISION[res["decision"]["decision"]][0],
                        "fraud risk": RISK.get(res["decision"]["fraud_risk"], ("?",))[0],
                        "fraud score": res["decision"]["fraud_score"],
                        "reviewed": done.get(raw["claim_id"], {}).get("action", "—")} for raw, res in rows])
    tone_css = {"Fraud review": "color:#C2362F;font-weight:600", "Human review": "color:#B76E00;font-weight:600",
                "High": "color:#C2362F;font-weight:600", "Medium": "color:#B76E00;font-weight:600",
                "Low": "color:#0F7B5F;font-weight:600", "Not assessed": "color:#5B6B82"}
    st.dataframe(df.style.map(lambda v: tone_css.get(v, ""), subset=["route", "fraud risk"]),
                 hide_index=True, width="stretch",
                 column_config={"fraud score": st.column_config.ProgressColumn("fraud score", min_value=0,
                                                                               max_value=1, format="%.2f")})
    ids = [r[0]["claim_id"] for r in rows]
    section("Open a claim")
    cid = st.selectbox("Open a claim", ids, index=_idx(ids, QP.get("claim")), label_visibility="collapsed")
    raw, res = next(r for r in rows if r[0]["claim_id"] == cid)
    show_result(res, expected_of(path).get(cid))

    section("Reviewer decision")
    with st.form(f"review-{cid}"):
        action = st.radio("Action", ["approve proposal", "override"], horizontal=True)
        a, b = st.columns(2)
        new_dec = a.selectbox("Final decision (if override)", ["covered", "not_covered", "undetermined"])
        new_amt = b.number_input("Final amount in EUR (if override)", min_value=0.0, value=0.0, step=50.0)
        reviewer = st.text_input("Reviewer")
        reason = st.text_area("Reason (required)")
        if st.form_submit_button("Save review", type="primary", icon=":material/check:"):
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
        st.caption(f"Last review: {done[cid]['time']} · {done[cid]['reviewer']} · {done[cid]['action']} → "
                   f"{done[cid]['final_decision']} · {done[cid]['reason']}")


def page_metrics() -> None:
    hero("Evaluation", "Measured results",
         "Every number below is produced by a script in scripts/ and can be regenerated. "
         "The held-out split was labelled by a teammate before the pipeline was run on it.")
    m = load_json("metrics.json").get("metrics", {})
    first = load_json("metrics-before-fixes.json").get("metrics", {}).get("held_out", {})
    fraud = load_json("fraud_model_metrics.json").get("models", {}).get("gradient_boosting", {})
    veh = load_json("vehide_metrics.json")
    pct = lambda x: "—" if x is None else f"{x * 100:.0f}%"  # noqa: E731
    prov, pert = m.get("provided", {}), m.get("perturbed", {})
    kpi_row([
        kpi("Supplied cases", pct(prov.get("decision_and_route_accuracy")),
            f"{prov.get('n_claims', '—')} required cases · decision and route", TONE_HEX["ok"]),
        kpi("Held-out (official)", f"{first.get('decision_and_route_accuracy', 0) * 100:.1f}%",
            f"{first.get('n_claims', '—')} claims · first run, before any fix", "#2457D6"),
        kpi("Robustness", pct(pert.get("decision_and_route_accuracy")),
            f"{pert.get('n_claims', '—')} perturbed claims", TONE_HEX["ok"]),
        kpi("Invalid citations", pct(prov.get("invalid_citation_rate")), "every citation resolves to evidence",
            TONE_HEX["ok"]),
    ])
    kpi_row([
        kpi("Fraud model ROC-AUC", f"{fraud.get('roc_auc', 0):.3f}", "15 420 real claims · temporal split",
            "#5B34C7"),
        kpi("Fraud recall", pct(fraud.get("recall")), f"precision {pct(fraud.get('precision'))} · base rate 6%",
            "#5B34C7"),
        kpi("Damage detected", pct(veh.get("damage_detection", {}).get("recall_damage_present_true")),
            f"{veh.get('sample', {}).get('n', '—')} real VehiDE photos", "#0E7490"),
        kpi("Damage type named", pct(veh.get("damage_type_named_rate")), "vision model vs VehiDE labels", "#0E7490"),
    ])
    tabs = st.tabs([":material/fact_check: Pipeline", ":material/flag: Held-out first run",
                    ":material/query_stats: Fraud model", ":material/photo_camera: Image agent"])
    for tab, f in zip(tabs, ["metrics.md", "metrics-before-fixes.md", "fraud_model_metrics.md", "vehide_metrics.md"]):
        p = ROOT / "results" / f
        with tab:
            st.markdown(p.read_text(encoding="utf-8") if p.is_file() else f"_{f} not generated yet_")


# ---------------------------------------------------------------- shell
PAGES = ["Analyse a claim", "Review queue", "Metrics"]
ICONS = {"Analyse a claim": ":material/manage_search:", "Review queue": ":material/how_to_reg:",
         "Metrics": ":material/monitoring:"}
with st.sidebar:
    ui(f'<div class="vc-brand"><div class="vc-brand-mark">{SHIELD}</div><div>'
       f'<div class="vc-brand-name">VeriClaim</div><div class="vc-brand-tag">Claims intelligence</div></div></div>')
    ui('<div class="vc-side-label">Workspace</div>')
    page = st.radio("Page", PAGES, index=_idx(PAGES, QP.get("page")), label_visibility="collapsed",
                    format_func=lambda p: f"{ICONS[p]}  {p}")
    ui('<div class="vc-side-label" style="margin-top:1.3rem">Vision</div>')
    live = st.toggle("Live vision model", value=False,
                     help="Off: recorded model outputs (cache) and SVG annotations only — no API call, no key.")
    set_live_vision(live)
    ui('<div class="vc-side-card"><b>How it decides</b><br>4 agents in parallel · Pydantic-validated evidence · '
       'blind arbiter, rules D1–D7 · every decision cites evidence ids and contract clauses.</div>')
    ui('<div class="vc-side-note">Prototype on synthetic data · outputs are not real insurance decisions.<br>'
       'Team elevate · HackShield 2026</div>')

{"Analyse a claim": lambda: page_analyse(live), "Review queue": lambda: page_queue(live),
 "Metrics": page_metrics}[page]()
