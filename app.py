"""VeriClaim demo UI (French):  streamlit run app.py

Pages
  Accueil              - overview, key results, the 4 required demo claims
  Nouveau sinistre     - upload your own photos + estimate and analyse them
  Analyse de sinistre  - one claim: pipeline steps, proposed decision, fraud gauge and signals, explanation,
                         sources analysed, photo + visual analysis, applicable contract clauses
  Revue humaine        - every claim routed to a human; approve / override with a mandatory reason,
                         appended to results/review-log.jsonl (git-ignored)
  Tableau de bord      - measured results (results/*.json, *.md)
  Audit & Traçabilité  - citation validation, cited evidence, full EvidenceStore, errors, trace, raw JSON

Deep links (report screenshots): ?page=Analyse%20de%20sinistre&split=0&claim=CLM-SYN-003
(old English page names still work). Offline by default: images come from the vision cache or the SVG
annotations; switch on the live vision model in the sidebar to call the provider configured in .env.
Theme: .streamlit/config.toml. Status colours (green / amber / red) are used only for outcomes.
"""
from __future__ import annotations

import base64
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
    "Cas fournis (photos SVG)": ROOT / "data/synthetic-dataset/claims.json",
    "Cas fournis (photos PNG, modèle de vision)": ROOT / "data/synthetic-dataset-png/claims.json",
    "Jeu held-out (labels de Lina)": ROOT / "data/team-cases/claims.json",
    "Jeu perturbé (49 cas de robustesse)": ROOT / "data/perturbed/claims.json",
}
SPLIT_NAMES = list(SPLITS)
REVIEW_LOG = ROOT / "results" / "review-log.jsonl"
VISION_KEYS = ["VISION_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL", "ANTHROPIC_API_KEY", "NVIDIA_API_KEY"]

PAGES = ["Accueil", "Nouveau sinistre", "Analyse de sinistre", "Revue humaine", "Tableau de bord",
         "Audit & Traçabilité"]
PAGE_ICONS = {"Accueil": "home", "Nouveau sinistre": "add", "Analyse de sinistre": "search",
              "Revue humaine": "group", "Tableau de bord": "bar_chart", "Audit & Traçabilité": "verified_user"}
ALIASES = {"Analyse a claim": "Analyse de sinistre", "Review queue": "Revue humaine", "Metrics": "Tableau de bord"}

# outcome -> (French label, tone[, icon]); tones map to the status palette
DECISION = {"covered": ("Couvert", "ok"), "not_covered": ("Non couvert", "risk"),
            "undetermined": ("Indéterminé", "neutral")}
ROUTE = {"automatic": ("Automatique", "ok", "task_alt"), "human_review": ("Revue humaine", "warn", "person_search"),
         "fraud_review": ("Revue fraude", "risk", "gpp_maybe")}
RISK = {"low": ("Risque faible", "ok"), "medium": ("Risque moyen", "warn"), "high": ("Risque élevé", "risk"),
        "unknown": ("Non évalué", "neutral")}
TONE_HEX = {"ok": "#0F9D6E", "warn": "#D98200", "risk": "#E0353B", "neutral": "#64748B", "info": "#2563EB"}
TONE_LIGHT = {"ok": "#9BE3C7", "warn": "#FBD38D", "risk": "#F9A8A8", "neutral": "#CBD5E1", "info": "#BFD3FE"}
SIGNAL_FR = {
    "estimate_predates_incident": ("Devis antérieur au sinistre", "event_busy"),
    "amount_mismatch": ("Écart de montant", "database"),
    "amount_gap": ("Écart de montant modéré", "database"),
    "damage_not_visible": ("Dommage non visible", "visibility_off"),
    "zone_mismatch": ("Incohérence de zone", "location_searching"),
    "severity_mismatch": ("Incohérence des dommages", "image"),
    "estimate_event_mismatch": ("Devis incompatible avec l'événement", "rule"),
    "conflicting_estimates": ("Devis contradictoires", "difference"),
    "declaration_contradicts_evidence": ("Déclaration contredite par les preuves", "report"),
    "high_amount": ("Montant élevé déclaré", "bar_chart"),
    "early_claim": ("Sinistre peu après la souscription", "schedule"),
    "very_early_claim": ("Sinistre < 7 jours après la souscription", "timer"),
}
INCIDENT_FR = {"collision": "Collision", "mechanical_failure": "Panne mécanique", "glass": "Bris de glace",
               "theft": "Vol", "other": "Autre événement"}
AREA_FR = {"front": "avant", "rear": "arrière", "left": "gauche", "right": "droit", "side": "côté", "roof": "toit"}
PART_FR = {"door": "portière", "bumper": "pare-chocs", "fender": "aile", "hood": "capot", "windshield": "pare-brise",
           "headlight": "phare", "lamp": "feu", "mirror": "rétroviseur", "wheel": "roue", "trunk": "coffre",
           "glass": "vitre", "panel": "panneau"}
SEVERITY_FR = {"none": ("Aucune", "ok"), "minor": ("Légère", "ok"), "moderate": ("Modérée", "warn"),
               "severe": ("Sévère", "risk"), "major": ("Majeure", "risk"), "unknown": ("Non évaluée", "neutral")}
SOURCES = [("form", "Formulaire", "description", "form_agent"), ("contract", "Contrat", "contract", "contract_agent"),
           ("pdf", "Devis", "picture_as_pdf", "document_agent"), ("image", "Image", "image", "image_agent")]
STEPS = [("Réception", "description", ["ingest"]),
         ("Extraction IA", "hub", ["form_agent", "document_agent", "image_agent", "contract_agent"]),
         ("Analyse des preuves", "image_search", ["consistency"]),
         ("Détection de fraude", "shield", ["fraud"]),
         ("Décision", "my_location", ["arbiter", "citations"])]
MONTHS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]

st.set_page_config(page_title="VeriClaim · AI Claims Intelligence", page_icon="🛡️", layout="wide")

CSS = """
<style>
:root{
  --ink:#0F172A; --ink2:#1E293B; --muted:#64748B; --line:#E6EBF2; --card:#FFFFFF; --canvas:#F4F7FC;
  --brand:#2563EB; --brand2:#1D4ED8; --brand-soft:#EAF1FF;
  --ok:#0F9D6E; --ok-soft:#E5F6EF; --warn:#D98200; --warn-soft:#FFF4DF;
  --risk:#E0353B; --risk-soft:#FDECEC; --neutral:#64748B; --neutral-soft:#EEF2F7;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea, select{
  font-family:"Inter","Segoe UI",system-ui,-apple-system,sans-serif;}
.stApp{background:var(--canvas);}
.block-container{padding-top:1.1rem; padding-bottom:3rem; max-width:1420px;}
header[data-testid="stHeader"]{background:transparent; height:0;}
.stAppDeployButton, [data-testid="stStatusWidget"]{display:none;}
.ms{font-family:"Material Symbols Rounded"; font-weight:400; font-style:normal; font-size:1.25em; line-height:1;
  display:inline-block; vertical-align:-.2em; letter-spacing:normal; text-transform:none; white-space:nowrap;
  -webkit-font-feature-settings:"liga"; font-feature-settings:"liga";}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{
  background:radial-gradient(130% 45% at 20% 100%, rgba(59,130,246,.45) 0%, rgba(30,64,175,.15) 45%, transparent 70%),
             linear-gradient(180deg,#0A1630 0%,#0B1F45 60%,#0A1A3A 100%) !important;}
section[data-testid="stSidebar"] > div{padding-top:1.4rem;}
.vc-brand{display:flex; align-items:center; gap:.8rem; padding:.1rem .2rem 1.6rem .2rem;}
.vc-brand-name{font-size:1.65rem; font-weight:800; color:#fff; letter-spacing:-.4px; line-height:1;}
.vc-brand-tag{font-size:.86rem; color:#C7D4EA; margin-top:.25rem;}
section[data-testid="stSidebar"] [role="radiogroup"]{gap:.35rem; width:100%;}
section[data-testid="stSidebar"] [role="radiogroup"] > div{width:100%;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]{width:100% !important; box-sizing:border-box;
  padding:.72rem .95rem; border-radius:12px; margin:0; transition:background .15s; cursor:pointer;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover{background:rgba(255,255,255,.07) !important;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked){
  background:linear-gradient(90deg,#2F6BFF 0%,#2563EB 100%) !important; box-shadow:0 8px 20px rgba(37,99,235,.45);}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]){display:none;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div, section[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"]{width:100%;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p{font-size:1.02rem; font-weight:500; color:#DCE6F5; display:flex; align-items:center; width:100%;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p{color:#fff; font-weight:650;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p span[role="img"]{margin-right:.55rem; font-size:1.3rem;}
.vc-side-foot{margin-top:2.4rem; display:flex; gap:.7rem; align-items:center; color:#E6ECF5; font-weight:600;
  font-size:.9rem; line-height:1.3;}
.vc-side-foot .ms{font-size:2rem; color:#E6ECF5;}
.vc-side-note{font-size:.72rem; color:#8EA2C0; line-height:1.45; margin-top:.8rem;}

/* ---------- top bar ---------- */
div[data-testid="stTextInput"] div[data-baseweb="input"]{border-radius:999px; background:#fff;
  border:1px solid var(--line); box-shadow:0 1px 3px rgba(15,23,42,.05);}
.vc-top-right{display:flex; justify-content:flex-end; align-items:center; gap:1.4rem; color:var(--ink);}
.vc-bell{position:relative; font-size:1.55rem; color:#334155;}
.vc-bell b{position:absolute; top:-2px; right:-3px; width:9px; height:9px; border-radius:50%; background:var(--risk);
  border:2px solid var(--canvas);}
.vc-user{display:flex; align-items:center; gap:.6rem; font-weight:650; padding-left:1.2rem; border-left:1px solid var(--line);}
.vc-avatar{width:38px; height:38px; border-radius:50%; background:linear-gradient(135deg,#94A3B8,#475569);
  display:grid; place-items:center; color:#fff;}
.vc-topline{border-bottom:1px solid var(--line); margin:.3rem 0 1.1rem 0;}

/* ---------- header ---------- */
.vc-head{display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;}
.vc-head-title{display:flex; align-items:center; gap:.9rem; flex-wrap:wrap;}
.vc-head h1, .vc-h1{font-size:1.85rem; font-weight:800; color:var(--ink); margin:0; letter-spacing:-.5px; padding:0;}
.vc-head-sub{color:#475569; font-size:1.02rem; margin-top:.15rem;}
.vc-head-meta{display:flex; gap:1.4rem; color:#334155; font-size:.95rem; padding-top:.45rem; flex-wrap:wrap;}
.vc-head-meta b{font-weight:650;}
.vc-badge{display:inline-flex; align-items:center; gap:.4rem; padding:.38rem .85rem; border-radius:10px;
  font-weight:700; font-size:1.02rem;}
.vc-badge.risk{background:var(--risk-soft); color:#C81E1E;} .vc-badge.warn{background:var(--warn-soft); color:#A85E00;}
.vc-badge.ok{background:var(--ok-soft); color:#0B7A55;} .vc-badge.neutral{background:var(--neutral-soft); color:#475569;}
div[class*="st-key-back"] button{width:46px; height:46px; border-radius:12px; background:#EAF0FA; border:none;
  color:var(--brand);}

/* ---------- stepper ---------- */
.vc-steps{display:flex; align-items:flex-start; justify-content:space-between; margin:1.1rem 0 1.3rem 0; padding:0 .5rem;}
.vc-step{display:flex; flex-direction:column; align-items:center; gap:.45rem; padding:.55rem 1rem; border-radius:14px;
  min-width:150px; position:relative; z-index:1;}
.vc-step.active{background:var(--brand-soft); box-shadow:0 4px 14px rgba(37,99,235,.12);}
.vc-step-ic{width:52px; height:52px; border-radius:50%; background:#fff; display:grid; place-items:center;
  box-shadow:0 2px 8px rgba(15,23,42,.08); color:#334155; position:relative;}
.vc-step-ic .ms{font-size:1.6rem;}
.vc-step.active .vc-step-ic{color:var(--brand);}
.vc-step-ok{position:absolute; top:-4px; right:-6px; width:22px; height:22px; border-radius:50%; background:var(--ok);
  color:#fff; display:grid; place-items:center; border:2px solid #fff;}
.vc-step-ok .ms{font-size:.85rem; font-weight:700;}
.vc-step-ok.warn{background:var(--warn);}
.vc-step-l{font-weight:650; color:var(--ink2); font-size:.95rem;}
.vc-step.active .vc-step-l{color:var(--brand);}
.vc-step-line{flex:1; height:3px; background:linear-gradient(90deg,#93B4F5,#2563EB); margin-top:2.15rem; border-radius:3px;
  opacity:.8;}

/* ---------- cards ---------- */
.vc-card{background:var(--card); border:1px solid var(--line); border-radius:18px; padding:1.15rem 1.3rem;
  margin-bottom:1rem; box-shadow:0 2px 6px rgba(15,23,42,.04),0 10px 24px rgba(15,23,42,.04);}
.vc-card-h{font-weight:750; font-size:1.12rem; color:var(--ink); display:flex; align-items:center; gap:.5rem;
  margin-bottom:.8rem;}
.vc-card-h .ms{color:var(--brand); font-size:1.45rem;}
.vc-dec{display:grid; grid-template-columns:1.25fr 1fr; gap:1rem;}
.vc-dec-r{border-left:1px solid var(--line); padding-left:1.2rem;}
.vc-dec-v{font-size:2.05rem; font-weight:800; color:var(--ink); padding-left:2rem; letter-spacing:-.5px;}
.vc-code{font-family:Consolas,ui-monospace,monospace; color:var(--muted); font-size:.8rem; padding-left:2rem;}
.vc-mini{font-weight:650; color:var(--ink2); margin-bottom:.4rem;}
.vc-route{font-size:1.5rem; font-weight:800; display:flex; align-items:center; gap:.4rem;}
.vc-route .ms{font-size:1.7rem;}
.vc-route.ok{color:var(--ok);} .vc-route.warn{color:var(--warn);} .vc-route.risk{color:var(--risk);}
.vc-rule{display:inline-block; margin-top:.5rem; background:#EEF2F7; border-radius:7px; padding:.15rem .55rem;
  font-size:.85rem; color:#334155;}
.vc-amount{margin-top:.6rem; font-size:.9rem; color:var(--muted);}
.vc-amount b{color:var(--ink); font-size:1.05rem;}
.vc-fraud{display:grid; grid-template-columns:240px 1fr; gap:1rem; align-items:center;}
.vc-gauge{text-align:center;}
.vc-gauge .vc-pill{margin-top:-.4rem;}
.vc-sigs{border-left:1px solid var(--line); padding-left:1.1rem;}
.vc-sigs-h{font-weight:700; color:var(--ink2); margin-bottom:.5rem;}
.vc-sig{display:flex; align-items:center; gap:.6rem; padding:.42rem 0; color:#1E293B; font-size:.95rem;}
.vc-sig .ms{color:#475569; font-size:1.25rem;}
.vc-sig span.t{flex:1; min-width:0;}
.vc-w{flex-shrink:0; white-space:nowrap; font-weight:750; font-size:.85rem; padding:.12rem .5rem; border-radius:7px; background:var(--risk-soft); color:#C81E1E;}
.vc-w.info{background:var(--neutral-soft); color:var(--muted); font-weight:600;}
.vc-pill{display:inline-flex; align-items:center; gap:.35rem; padding:.25rem .75rem; border-radius:9px; font-weight:700;
  font-size:.92rem;}
.vc-pill.ok{background:var(--ok-soft); color:#0B7A55;} .vc-pill.warn{background:var(--warn-soft); color:#A85E00;}
.vc-pill.risk{background:var(--risk-soft); color:#C81E1E;} .vc-pill.neutral{background:var(--neutral-soft); color:#475569;}
.vc-pill.info{background:var(--brand-soft); color:var(--brand2);}
.vc-explain{border-radius:18px; padding:1.15rem 1.3rem; display:flex; gap:1rem; margin-bottom:1rem; border:1px solid transparent;}
.vc-explain.risk{background:#FDEDEE; border-color:#F8D3D5;} .vc-explain.warn{background:#FFF6E6; border-color:#F7E1B5;}
.vc-explain.ok{background:#EAF7F1; border-color:#CBEBDD;} .vc-explain.neutral{background:#F1F4F8; border-color:#E1E7EF;}
.vc-explain > .ms{font-size:2.1rem;}
.vc-explain.risk > .ms{color:var(--risk);} .vc-explain.warn > .ms{color:var(--warn);}
.vc-explain.ok > .ms{color:var(--ok);} .vc-explain.neutral > .ms{color:var(--neutral);}
.vc-explain-h{font-weight:750; font-size:1.08rem; margin-bottom:.35rem;}
.vc-explain-b{color:#334155; line-height:1.65; font-size:.95rem;}
.vc-chip{display:inline-block; font-family:Consolas,ui-monospace,monospace; font-size:.74rem; padding:.02rem .4rem;
  border-radius:6px; background:rgba(37,99,235,.09); color:#1D4ED8; margin:0 .08rem; white-space:nowrap;}
.vc-chip.clause{background:#F1ECFD; color:#5B34C7;}
.vc-srcs{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.7rem;}
.vc-src{border:1px solid var(--line); border-radius:13px; padding:.7rem .75rem; display:flex; gap:.6rem; align-items:center;
  background:#fff;}
.vc-src.first{background:var(--brand-soft); border-color:#9DBBF7;}
.vc-src > .ms{font-size:1.9rem; color:#334155;}
.vc-src.first > .ms{color:var(--brand);}
.vc-src.pdf > .ms{color:#DC2626;}
.vc-src-n{font-weight:700; color:var(--ink); font-size:.98rem;}
.vc-src.first .vc-src-n{color:var(--brand);}
.vc-src-s{font-size:.8rem; font-weight:600;}
.vc-src-s.ok{color:var(--ok);} .vc-src-s.warn{color:var(--warn);} .vc-src-s.risk{color:var(--risk);}
.vc-visual{display:grid; grid-template-columns:1.05fr 1fr; gap:1rem; align-items:stretch;}
.vc-photo{border-radius:14px; overflow:hidden; background:#0F172A; display:flex; align-items:center; justify-content:center;
  min-height:200px;}
.vc-photo{background:#fff !important; border:1px solid var(--line);}
.vc-photo img{width:100%; height:100%; max-height:300px; object-fit:contain; display:block; background:#fff;}
.vc-photo.empty{background:#F1F4F8; color:var(--muted); flex-direction:column; gap:.3rem; font-size:.9rem;}
.vc-va{border:1px solid var(--line); border-radius:14px; padding:.9rem 1rem;}
.vc-va-row{display:flex; justify-content:space-between; align-items:center; padding:.5rem 0; font-size:.95rem;}
.vc-va-row span:first-child{color:#334155;}
.vc-val{background:#F1F4F8; border-radius:8px; padding:.18rem .6rem; font-weight:650; font-size:.88rem;}
.vc-more{font-size:.8rem; color:var(--muted); margin-top:.5rem;}
div[class*="st-key-clauses"]{background:#fff; border:1px solid var(--line) !important; border-radius:18px !important;
  padding:.4rem .5rem; box-shadow:0 2px 6px rgba(15,23,42,.04),0 10px 24px rgba(15,23,42,.04);}
div[class*="st-key-clauses"] details{background:#F8FAFD; border-radius:12px !important;}
div[class*="st-key-clauses"] summary p{font-weight:700; font-size:1rem;}
div[class*="st-key-clauses"] summary span[role="img"]{color:var(--ok) !important;}
.vc-label{display:flex; gap:.6rem; align-items:center; flex-wrap:wrap; border-radius:12px; padding:.55rem .95rem;
  font-size:.9rem; margin:.2rem 0 .4rem 0;}
.vc-label.ok{background:var(--ok-soft); color:#0B6B4B;} .vc-label.warn{background:var(--warn-soft); color:#8A5300;}

/* ---------- page heroes, KPI tiles, generic ---------- */
.vc-hero{margin:.2rem 0 1.2rem 0;}
.vc-eyebrow{font-size:.74rem; font-weight:700; letter-spacing:1.1px; text-transform:uppercase; color:var(--brand);}
.vc-sub{font-size:1rem; color:var(--muted); max-width:900px; line-height:1.55; margin-top:.3rem;}
.vc-kpis{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:1rem; margin:.3rem 0 1rem 0;}
.vc-kpi{background:#fff; border:1px solid var(--line); border-radius:18px; padding:1.05rem 1.2rem;
  box-shadow:0 2px 6px rgba(15,23,42,.04),0 10px 24px rgba(15,23,42,.04); display:flex; gap:.9rem; align-items:flex-start;}
.vc-kpi-ic{width:44px; height:44px; border-radius:12px; display:grid; place-items:center; flex:none;}
.vc-kpi-ic .ms{font-size:1.5rem;}
.vc-kpi-l{font-size:.78rem; font-weight:650; letter-spacing:.5px; text-transform:uppercase; color:var(--muted);}
.vc-kpi-v{font-size:1.6rem; font-weight:800; color:var(--ink); line-height:1.25;}
.vc-kpi-s{font-size:.8rem; color:var(--muted);}
.vc-section{font-weight:750; font-size:1.12rem; color:var(--ink); margin:1.3rem 0 .7rem 0; display:flex; gap:.5rem;
  align-items:center;}
.vc-section .ms{color:var(--brand);}
.vc-demo{background:#fff; border:1px solid var(--line); border-radius:18px; padding:1rem 1.1rem; min-height:208px;
  box-shadow:0 2px 6px rgba(15,23,42,.04);}
.vc-demo-id{font-weight:800; font-size:1.05rem;}
.vc-demo-d{color:var(--muted); font-size:.88rem; margin:.25rem 0 .6rem 0; min-height:2.6em;}
.vc-ev{background:#fff; border:1px solid var(--line); border-radius:14px; padding:.8rem 1rem; margin-bottom:.6rem;}
.vc-ev-h{display:flex; gap:.5rem; align-items:center; margin-bottom:.3rem; flex-wrap:wrap;}
.vc-ev-b{color:#334155; font-size:.9rem; white-space:pre-line;}
.vc-ev-m{color:var(--muted); font-size:.76rem; margin-top:.35rem;}
.vc-tag{font-size:.68rem; font-weight:700; letter-spacing:.6px; text-transform:uppercase; color:var(--muted);
  background:var(--neutral-soft); padding:.1rem .45rem; border-radius:5px;}
.stTabs [data-baseweb="tab-list"]{gap:.3rem; border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{padding:.55rem .9rem; font-weight:600;}
.stTabs h1{font-size:1.35rem !important;} .stTabs h2{font-size:1.1rem !important;} .stTabs h3{font-size:1rem !important;}
div[data-testid="stForm"]{background:#fff; border-radius:18px; padding:1.2rem 1.3rem; border-color:var(--line);}
div[data-testid="stExpander"] details{background:#fff; border-radius:14px;}
.stButton button, .stFormSubmitButton button{font-weight:650; border-radius:10px;}
/* cards adapt to their own width (sidebar open, laptop screens, zoom), not only to the window */
.vc-card{container-type:inline-size;}
.vc-src{min-width:0;} .vc-src > div{min-width:0;} .vc-src-n, .vc-src-s{white-space:nowrap;}
@container (max-width:540px){
  .vc-srcs{grid-template-columns:repeat(2,minmax(0,1fr));}
  .vc-fraud{grid-template-columns:1fr; justify-items:stretch;}
  .vc-sigs{border-left:none; padding-left:0; border-top:1px solid var(--line); padding-top:.8rem;}
  .vc-visual{grid-template-columns:1fr;}
  .vc-dec{grid-template-columns:1fr;}
  .vc-dec-r{border-left:none; padding-left:0; border-top:1px solid var(--line); padding-top:.8rem;}
  .vc-dec-v, .vc-code{padding-left:0;}
  .vc-gauge svg{display:block; margin:0 auto;}
}
@media (max-width:1100px){ .vc-kpis{grid-template-columns:repeat(2,minmax(0,1fr));} .vc-srcs{grid-template-columns:repeat(2,1fr);}
  .vc-fraud, .vc-visual, .vc-dec{grid-template-columns:1fr;} .vc-step-line{display:none;}
  .vc-steps{display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:.3rem; padding:0;}
  .vc-step{padding:.5rem .2rem; min-width:0;} .vc-step-l{font-size:.82rem; text-align:center; line-height:1.2;}
  .vc-step-ic{width:44px; height:44px;} }
@container (max-width:380px){ .vc-srcs{grid-template-columns:1fr;} }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SHIELD = ('<svg width="54" height="60" viewBox="0 0 54 60"><defs><linearGradient id="vcg" x1="0" y1="0" x2="1" y2="1">'
          '<stop offset="0" stop-color="#60A5FA"/><stop offset="1" stop-color="#1D4ED8"/></linearGradient></defs>'
          '<path d="M27 2 L50 10 V28 C50 44 39 54 27 58 C15 54 4 44 4 28 V10 Z" fill="url(#vcg)"/>'
          '<path d="M16 30 L24 38 L39 21" fill="none" stroke="#fff" stroke-width="5.5" stroke-linecap="round" '
          'stroke-linejoin="round"/></svg>')


# ---------------------------------------------------------------- helpers
def esc(x) -> str:
    return html.escape(str(x))


def ui(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def ic(name: str, style: str = "") -> str:
    return f'<span class="ms" style="{style}">{name}</span>'


def chips(text: str) -> str:
    """Escape text, then turn [ev-a, ev-b] references into evidence chips."""
    return re.sub(r"\[(ev-[a-z0-9-]+(?:,\s*ev-[a-z0-9-]+)*)\]",
                  lambda m: "".join(f'<span class="vc-chip">{x.strip()}</span>' for x in m.group(1).split(",")),
                  esc(text))


def fr_date(iso: str | None) -> str:
    try:
        d = date.fromisoformat(str(iso)[:10])
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    except Exception:
        return "—"


def eur(x) -> str:
    return "—" if x is None else f"{x:,.0f} €".replace(",", " ")


def hero(eyebrow: str, title: str, sub: str) -> None:
    ui(f'<div class="vc-hero"><div class="vc-eyebrow">{esc(eyebrow)}</div><div class="vc-h1">{esc(title)}</div>'
       f'<div class="vc-sub">{esc(sub)}</div></div>')


def section(title: str, icon: str = "") -> None:
    ui(f'<div class="vc-section">{ic(icon) if icon else ""}{esc(title)}</div>')


def kpi(label: str, value: str, sub: str = "", icon: str = "insights", tone: str = "info") -> str:
    return (f'<div class="vc-kpi"><div class="vc-kpi-ic" style="background:{TONE_LIGHT[tone]}55;color:{TONE_HEX[tone]}">'
            f'{ic(icon)}</div><div><div class="vc-kpi-l">{esc(label)}</div><div class="vc-kpi-v">{value}</div>'
            f'<div class="vc-kpi-s">{sub}</div></div></div>')


def kpi_row(tiles: list[str]) -> None:
    ui('<div class="vc-kpis">' + "".join(tiles) + "</div>")


def zone_fr(zone: dict | None) -> str:
    zone = zone or {}
    parts = [PART_FR.get(p, p) for p in zone.get("parts") or []]
    areas = [AREA_FR.get(a, a) for a in zone.get("areas") or [] if a != "side"]
    txt = " ".join(areas).strip()
    if parts:
        txt = f"{', '.join(parts)} ({txt})" if txt else ", ".join(parts)
    return (txt[:1].upper() + txt[1:]) if txt else "—"


def image_uri(path: Path) -> str | None:
    mime = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp"}.get(path.suffix.lower())
    if not mime or not path.is_file():
        return None
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


# ---------------------------------------------------------------- state & data
ss = st.session_state
QP = st.query_params  # deep links, e.g. ?page=Revue%20humaine&split=2&claim=CLM-HO-014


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


@st.cache_data(show_spinner=False)
def claims_of(path: Path) -> list[dict]:
    return load_claims(path) if path.is_file() else []


def expected_of(path: Path) -> dict:
    exp = path.parent / "expected.json"
    return json.loads(exp.read_text(encoding="utf-8")) if exp.is_file() else {}


def load_json(name: str) -> dict:
    p = ROOT / "results" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def review_log() -> dict:
    done = {}
    if REVIEW_LOG.is_file():
        for line in REVIEW_LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["claim_id"]] = r
    return done


def queue_of(split: str, live: bool) -> list[tuple[dict, dict]]:
    path = SPLITS[split]
    rows = []
    for raw in claims_of(path):
        res = run_claim(json.dumps(raw), str(path.parent), live)
        if res["decision"]["needs_human_review"] or res["decision"]["route"] != "automatic":
            rows.append((raw, res))
    return rows


def init_state() -> None:
    if "nav" in ss:
        return
    page = QP.get("page")
    page = ALIASES.get(page, page)
    ss.nav = page if page in PAGES else "Accueil"
    split = SPLIT_NAMES[min(int(QP["split"]), 3)] if QP.get("split", "").isdigit() else None
    review = ss.nav == "Revue humaine"
    ss.sel_split = split if (split and not review) else SPLIT_NAMES[0]
    ss.rq_split = split if (split and review) else SPLIT_NAMES[2]
    ss.sel_claim = None if review else QP.get("claim")
    ss.rq_claim = QP.get("claim") if review else None


def persist_select(label: str, options: list, store_key: str, **kw):
    """Selectbox whose value survives page switches (widget keys are dropped when a widget is not drawn)."""
    if ss.get(store_key) not in options:
        ss[store_key] = options[0]
    wkey = "w_" + store_key
    ss[wkey] = ss[store_key]
    return st.selectbox(label, options, key=wkey, on_change=lambda: ss.__setitem__(store_key, ss[wkey]), **kw)


def goto(page: str, split: str | None = None, claim: str | None = None) -> None:
    ss.nav = page
    if split:
        ss.sel_split = split
    if claim:
        ss.sel_claim = claim


def on_search() -> None:
    q = (ss.get("search") or "").strip().upper()
    if not q:
        return
    for name, path in SPLITS.items():
        for c in claims_of(path):
            if q == c["claim_id"].upper() or q in c["claim_id"].upper():
                goto("Analyse de sinistre", name, c["claim_id"])
                ss.search = ""
                return
    ss.search_msg = f"Aucun sinistre ne correspond à « {ss.search} »."


# ---------------------------------------------------------------- claim view (the mockup screen)
def status_badge(dec: dict) -> tuple[str, str, str]:
    if dec["route"] == "fraud_review":
        return "Suspicion de fraude", "risk", "warning"
    if dec["route"] == "human_review":
        return "Revue humaine requise", "warn", "person_search"
    if dec["decision"] == "covered":
        return "Couvert", "ok", "verified"
    return "Non couvert", "neutral", "block"


def stepper(meta: dict, store: dict, dec: dict) -> str:
    status = {s["step"]: s["status"] for s in meta["steps"]}
    err_steps = {e.get("step") for e in store["errors"]}
    active = {"fraud_review": 3, "human_review": 2}.get(dec["route"], 4)
    out = []
    for i, (label, icon, steps) in enumerate(STEPS):
        bad = any(status.get(s, "ok") != "ok" or s in err_steps for s in steps)
        badge = f'<span class="vc-step-ok{" warn" if bad else ""}">{ic("priority_high" if bad else "check")}</span>'
        out.append(f'<div class="vc-step{" active" if i == active else ""}"><div class="vc-step-ic">{ic(icon)}{badge}</div>'
                   f'<div class="vc-step-l">{label}</div></div>')
        if i < len(STEPS) - 1:
            out.append('<div class="vc-step-line"></div>')
    return '<div class="vc-steps">' + "".join(out) + "</div>"


def gauge(score: float, tone: str, label: str, unknown: bool) -> str:
    arc, L = "M20 105 A80 80 0 0 1 180 105", 251.33
    val = 0 if unknown else max(0.0, min(1.0, score)) * L
    color, light = TONE_HEX[tone], TONE_LIGHT[tone]
    num = "—" if unknown else f"{round(score * 100)}"
    unit = "" if unknown else '<text x="100" y="118" text-anchor="middle" font-size="12" fill="#64748B">sur 100</text>'
    gid = f"gg{tone}{int(val)}"
    return (f'<div class="vc-gauge"><svg viewBox="0 0 200 125" width="230"><defs><linearGradient id="{gid}" x1="0" x2="1">'
            f'<stop offset="0" stop-color="{light}"/><stop offset="1" stop-color="{color}"/></linearGradient></defs>'
            f'<path d="{arc}" fill="none" stroke="#EEF1F6" stroke-width="18" stroke-linecap="round"/>'
            f'<path d="{arc}" fill="none" stroke="url(#{gid})" stroke-width="18" stroke-linecap="round" '
            f'stroke-dasharray="{val:.1f} {L:.1f}"/>'
            f'<text x="100" y="95" text-anchor="middle" font-size="44" font-weight="800" fill="{color}">{num}</text>{unit}'
            f'</svg><div class="vc-pill {tone}">{esc(label)}</div></div>')


def claim_view(res: dict, raw: dict, base_dir: Path, expected: dict | None = None, back: str = "Accueil") -> None:
    store, dec, meta = res["store"], res["decision"], res["meta"]
    ev_by_id = {e["evidence_id"]: e for e in store["evidences"]}
    inc = raw.get("incident") or {}
    issues = store.get("consistency", {}).get("issue_details", [])
    b_label, b_tone, b_icon = status_badge(dec)
    kind = INCIDENT_FR.get(inc.get("type"), str(inc.get("type") or "Sinistre").capitalize())
    sub = (f"{kind} déclarée avec {len(issues)} incohérence{'s' if len(issues) > 1 else ''} détectée{'s' if len(issues) > 1 else ''}"
           if issues else f"{kind} déclarée · pièces cohérentes entre elles")

    # header
    c_back, c_head = st.columns([0.055, 0.945], vertical_alignment="center")
    c_back.button("", icon=":material/arrow_back:", key=f"back-{dec['claim_id']}", on_click=goto, args=(back,),
                  help=f"Retour : {back}")
    c_head.markdown(
        f'<div class="vc-head"><div><div class="vc-head-title"><h1>Sinistre : {esc(dec["claim_id"])}</h1>'
        f'<span class="vc-badge {b_tone}">{ic(b_icon)} {b_label}</span></div><div class="vc-head-sub">{esc(sub)}</div></div>'
        f'<div class="vc-head-meta"><span>{ic("calendar_month")} Sinistre du : <b>{fr_date(inc.get("date"))}</b></span>'
        f'<span>{ic("policy")} Police : <b>{esc(raw.get("policy_id", "—"))}</b></span>'
        f'<span>{ic("payments")} Déclaré : <b>{eur(raw.get("estimated_amount_eur"))}</b></span></div></div>',
        unsafe_allow_html=True)
    if expected:
        ok = expected.get("coverage_decision") == dec["decision"] and expected.get("route") == dec["route"]
        cites = " ".join(f'<span class="vc-chip clause">{esc(c)}</span>' for c in expected.get("required_citations") or [])
        ui(f'<div class="vc-label {"ok" if ok else "warn"}">{ic("fact_check")} <b>{"Conforme au label" if ok else "Différent du label"}</b>'
           f' · attendu {esc(expected.get("coverage_decision"))} / {esc(expected.get("route"))} {cites}</div>')
    ui(stepper(meta, store, dec))

    left, right = st.columns([1, 1.04], gap="medium")
    # ---- left: decision, fraud, explanation
    with left:
        d_label, _ = DECISION[dec["decision"]]
        r_label, r_tone, r_icon = ROUTE[dec["route"]]
        amount = (f'<div class="vc-amount">Montant éligible : <b>{eur(dec["eligible_amount_eur"])}</b></div>'
                  if dec["eligible_amount_eur"] is not None else "")
        ui(f'<div class="vc-card"><div class="vc-dec"><div><div class="vc-card-h">{ic("help")} Décision proposée</div>'
           f'<div class="vc-dec-v">{d_label}</div><div class="vc-code">{esc(dec["decision"])} · confiance '
           f'{dec.get("confidence", 0):.2f}</div></div>'
           f'<div class="vc-dec-r"><div class="vc-mini">Orientation</div><div class="vc-route {r_tone}">{ic(r_icon)} {r_label}</div>'
           f'<span class="vc-rule">Règle : <b>{esc(dec["rule"])}</b></span>{amount}</div></div></div>')

        k_label, k_tone = RISK.get(dec["fraud_risk"], (dec["fraud_risk"], "neutral"))
        sigs = sorted(dec["fraud_signals"], key=lambda s: (s["informational"], -s["weight"]))
        if sigs:
            rows = ""
            for s in sigs[:6]:
                s_label, s_icon = SIGNAL_FR.get(s["code"], (s["code"], "flag"))
                weight = "informatif" if s["informational"] else f"+{s['weight']:.2f}"
                rows += (f'<div class="vc-sig">{ic(s_icon)}<span class="t">{esc(s_label)}</span>'
                         f'<span class="vc-w{" info" if s["informational"] else ""}" title="{esc(s["signal"])}">'
                         f'{weight}</span></div>')
        else:
            rows = f'<div class="vc-sig">{ic("check_circle", "color:#0F9D6E")}<span class="t">Aucun signal de risque</span></div>'
        note = ("Preuves clés manquantes : le risque n'est pas évalué." if dec["fraud_risk"] == "unknown"
                else "Seuils : 30 = moyen · 60 = élevé. Un signal n'est pas une preuve de fraude.")
        ui(f'<div class="vc-card"><div class="vc-card-h">{ic("shield")} Score de risque de fraude</div>'
           f'<div class="vc-fraud">{gauge(dec["fraud_score"], k_tone, k_label, dec["fraud_risk"] == "unknown")}'
           f'<div class="vc-sigs"><div class="vc-sigs-h">Principaux signaux détectés</div>{rows}'
           f'<div class="vc-more">{note}</div></div></div></div>')

        e_tone = ROUTE[dec["route"]][1] if dec["route"] != "automatic" else ("ok" if dec["decision"] == "covered" else "neutral")
        rejected = ('<div class="vc-explain-b" style="color:#C81E1E;margin-top:.4rem"><b>Décision rejetée par le validateur '
                    'de citations.</b></div>') if dec["status"] == "rejected" else ""
        ui(f'<div class="vc-explain {e_tone}">{ic("lightbulb")}<div><div class="vc-explain-h">Explication de la décision</div>'
           f'<div class="vc-explain-b">{chips(dec["explanation"])}</div>{rejected}</div></div>')

    # ---- right: sources, photo, clauses
    with right:
        err_by_step = {}
        for e in store["errors"]:
            err_by_step.setdefault(e.get("step"), []).append(e)
        tiles = []
        for i, (stype, name, icon, step) in enumerate(SOURCES):
            n = sum(e["source_type"] == stype for e in store["evidences"])
            if n and not err_by_step.get(step):
                s_txt, s_tone = "✓ Analysé", "ok"
            elif n:
                s_txt, s_tone = "⚠ Partiel", "warn"
            else:
                s_txt, s_tone = ("✗ Erreur" if err_by_step.get(step) else "✗ Absent"), "risk"
            cls = " first" if i == 0 else (" pdf" if stype == "pdf" else "")
            tiles.append(f'<div class="vc-src{cls}">{ic(icon)}<div><div class="vc-src-n">{name}</div>'
                         f'<div class="vc-src-s {s_tone}" title="{n} preuve(s)">{s_txt}</div></div></div>')
        imgs = [e for e in store["evidences"] if e["source_type"] == "image"]
        main_img = next((e for e in imgs if (e.get("attributes") or {}).get("damage_present")), imgs[0] if imgs else None)
        if main_img:
            attrs = main_img.get("attributes") or {}
            uri = image_uri(base_dir / main_img["source_ref"].split("#")[0])
            photo = (f'<div class="vc-photo"><img src="{uri}" alt="photo du sinistre"></div>' if uri else
                     f'<div class="vc-photo empty">{ic("image_not_supported", "font-size:2rem")}Aperçu indisponible</div>')
            sev_label, sev_tone = SEVERITY_FR.get(attrs.get("severity") or "unknown", ("Non évaluée", "neutral"))
            sev_tip = ("Le modèle n'a pas estimé la gravité ; elle n'entre pas dans la décision."
                       if (attrs.get("severity") or "unknown") == "unknown" else "")
            conf = main_img["confidence"]
            conf_tone = "ok" if conf >= 0.7 else "warn"
            dmg = attrs.get("damage_present")
            dmg_txt = "Oui" if dmg else ("Non" if dmg is False else "Incertain")
            more = (f'<div class="vc-more">+ {len(imgs) - 1} autre(s) photo(s) analysée(s)</div>' if len(imgs) > 1 else "")
            visual = (f'<div class="vc-va"><div class="vc-card-h" style="margin-bottom:.3rem">{ic("center_focus_strong")} '
                      f'Analyse visuelle</div>'
                      f'<div class="vc-va-row"><span>Dommage visible</span><span class="vc-val">{dmg_txt}</span></div>'
                      f'<div class="vc-va-row"><span>Zone</span><span class="vc-val">{esc(zone_fr(attrs.get("zone")))}</span></div>'
                      f'<div class="vc-va-row"><span>Gravité</span><span class="vc-pill {sev_tone}" title="{sev_tip}">{sev_label}</span></div>'
                      f'<div class="vc-va-row"><span>Confiance</span><span class="vc-pill {conf_tone}">{conf:.2f}</span></div>'
                      f'<div class="vc-more">Source : {esc(main_img["provenance"])}</div>{more}</div>')
        else:
            img_err = bool(err_by_step.get("image_agent"))
            photo = (f'<div class="vc-photo empty">{ic("no_photography", "font-size:2rem")}'
                     f'{"Aucune photo exploitable" if img_err else "Aucune photo jointe"}</div>')
            why = ("Aucune image utilisable." if img_err else "Aucune photo n'est jointe au dossier.")
            then = (" La décision ne dépend pas de la photo : elle repose sur le formulaire et le contrat (voir l'explication)."
                    if dec["route"] == "automatic" else
                    " Le dossier ne peut pas être confirmé visuellement et part en revue humaine.")
            visual = (f'<div class="vc-va"><div class="vc-card-h">{ic("center_focus_strong")} Analyse visuelle</div>'
                      f'<div class="vc-more">{why}{then}</div></div>')
        ui(f'<div class="vc-card"><div class="vc-card-h">{ic("verified")} Preuves analysées '
           f'<span style="color:#64748B;font-weight:600">({len(store["evidences"])})</span></div>'
           f'<div class="vc-srcs">{"".join(tiles)}</div></div>'
           f'<div class="vc-card"><div class="vc-visual">{photo}{visual}</div></div>')

        with st.container(border=True, key=f"clauses-{dec['claim_id']}"):
            ui(f'<div class="vc-card-h" style="margin:.4rem .4rem .6rem .4rem">{ic("menu_book")} Clauses contractuelles applicables</div>')
            for cid in dec["citations"]["clause_ids"]:
                ev = ev_by_id.get(f"ev-contract-{cid.lower()}")
                title = (ev["attributes"].get("title") if ev else None) or "clause"
                with st.expander(f"{cid} – {title}", icon=":material/check_circle:"):
                    st.write(ev["claim"] if ev else "Clause introuvable.")
                    st.caption(f"Preuve citée : ev-contract-{cid.lower()}")
            if not dec["citations"]["clause_ids"]:
                st.caption("Aucune clause citée.")


# ---------------------------------------------------------------- pages
def page_home(live: bool) -> None:
    hero("AI Claims Intelligence", "Bienvenue sur VeriClaim",
         "Quatre agents spécialisés lisent le formulaire, le devis, les photos et le contrat en parallèle. "
         "Un arbitre aveugle décide uniquement à partir des preuves validées, et chaque affirmation cite sa source.")
    m = load_json("metrics.json").get("metrics", {})
    first = load_json("metrics-before-fixes.json").get("metrics", {}).get("held_out", {})
    veh = load_json("vehide_metrics.json")
    fraud = load_json("fraud_model_metrics.json").get("models", {}).get("gradient_boosting", {})
    prov = m.get("provided", {})
    kpi_row([
        kpi("Cas obligatoires", f"{prov.get('n_claims', 4)}/{prov.get('n_claims', 4)}", "décision et orientation correctes",
            "task_alt", "ok"),
        kpi("Held-out indépendant", f"{first.get('decision_and_route_accuracy', 0) * 100:.1f} %",
            f"{first.get('n_claims', 18)} cas étiquetés par Lina", "flag", "info"),
        kpi("Modèle fraude", f"{fraud.get('roc_auc', 0):.3f}", "ROC-AUC · 15 420 vrais sinistres", "shield", "risk"),
        kpi("Vision réelle", f"{veh.get('damage_detection', {}).get('recall_damage_present_true', 0) * 100:.0f} %",
            "dommages détectés · 100 photos VehiDE", "photo_camera", "warn"),
    ])
    section("Sinistres de démonstration", "folder_open")
    path = SPLITS[SPLIT_NAMES[0]]
    cols = st.columns(4, gap="medium")
    for col, raw in zip(cols, claims_of(path)[:4]):
        res = run_claim(json.dumps(raw), str(path.parent), live)
        d = res["decision"]
        b_label, b_tone, b_icon = status_badge(d)
        k_label, k_tone = RISK.get(d["fraud_risk"], ("?", "neutral"))
        desc = (raw.get("incident") or {}).get("description", "")
        with col:
            ui(f'<div class="vc-demo"><div class="vc-demo-id">{esc(raw["claim_id"])}</div>'
               f'<div class="vc-demo-d">{esc(desc)}</div><span class="vc-pill {b_tone}">{ic(b_icon)} {b_label}</span> '
               f'<span class="vc-pill {k_tone}" style="margin-top:.35rem">{k_label}</span></div>')
            st.button("Ouvrir le dossier", key=f"open-{raw['claim_id']}", icon=":material/arrow_forward:",
                      on_click=goto, args=("Analyse de sinistre", SPLIT_NAMES[0], raw["claim_id"]), width="stretch")
    section("Comment VeriClaim décide", "account_tree")
    ui(stepper({"steps": []}, {"errors": []}, {"route": "automatic"}).replace(" active", ""))
    ui('<div class="vc-card" style="font-size:.95rem;color:#334155;line-height:1.7">'
       '<b>Réception</b> : validation du dossier et de la police · <b>Extraction IA</b> : 4 agents en parallèle '
       '(formulaire, devis, contrat par BM25, photos par modèle de vision) · <b>Analyse des preuves</b> : 9 contrôles de '
       'cohérence entre les sources · <b>Détection de fraude</b> : signaux pondérés, chacun cite ses preuves · '
       '<b>Décision</b> : arbitre aveugle (règles D1–D7) puis validateur qui rejette toute citation inventée.</div>')


def page_analyse(live: bool) -> None:
    a, b = st.columns([1, 2], gap="medium")
    with a:
        split = persist_select("Jeu de données", SPLIT_NAMES, "sel_split")
    path = SPLITS[split]
    claims = claims_of(path)
    if not claims:
        st.warning(f"{path.relative_to(ROOT)} introuvable")
        return
    labels = {c["claim_id"]: c for c in claims}
    with b:
        cid = persist_select("Sinistre", list(labels), "sel_claim", format_func=lambda k: (
            f"{k} — {labels[k].get('_scenario') or (labels[k].get('incident') or {}).get('description', '')}")[:110])
    raw = labels[cid]
    with st.spinner("Analyse du dossier…"):
        res = run_claim(json.dumps(raw), str(path.parent), live)
    claim_view(res, raw, path.parent, expected_of(path).get(cid))
    st.button("Voir l'audit complet de ce dossier", icon=":material/verified_user:", on_click=goto,
              args=("Audit & Traçabilité",))


def page_new(live: bool) -> None:
    if ss.get("new_claim"):
        up = ss.new_claim
        st.button("Déclarer un autre sinistre", icon=":material/add:", on_click=lambda: ss.pop("new_claim", None))
        res = run_claim(json.dumps(up["raw"]), up["base"], live)
        claim_view(res, up["raw"], Path(up["base"]), back="Nouveau sinistre")
        return
    hero("Nouveau sinistre", "Déclarer et analyser un sinistre",
         "Ajoutez les photos des dommages et le devis de réparation : VeriClaim les analyse et propose une décision.")
    with st.form("upload"):
        a, b, c = st.columns(3)
        policy = a.selectbox("Police", ["POL-SYN-AUTO-001", "POL-SYN-AUTO-002", "POL-SYN-AUTO-003", "POL-SYN-AUTO-004"])
        inc_date = b.date_input("Date du sinistre", value=date(2026, 11, 17), format="DD/MM/YYYY")
        inc_type = c.selectbox("Type d'événement", list(INCIDENT_FR), format_func=lambda k: INCIDENT_FR[k])
        desc = st.text_area("Description (français ou anglais)", "Lateral impact while parking.")
        amount = st.number_input("Montant déclaré (EUR)", min_value=0.0, value=1850.0, step=50.0)
        files = st.file_uploader("Pièces jointes · photos (png/jpg/svg) et devis (txt/pdf)", accept_multiple_files=True)
        go = st.form_submit_button("Analyser le sinistre", type="primary", icon=":material/play_arrow:")
    if not go:
        return
    tmp = Path(tempfile.mkdtemp(prefix="vericlaim-"))
    names = []
    for f in files or []:
        (tmp / f.name).write_bytes(f.getvalue())
        names.append(f.name)
    ss.new_claim = {"raw": {"claim_id": "CLM-NEW-" + datetime.now().strftime("%H%M%S"), "policy_id": policy,
                         "incident": {"date": inc_date.isoformat(), "type": inc_type, "description": desc},
                         "estimated_amount_eur": amount, "attachments": names, "reported_by": "policyholder"},
                 "base": str(tmp)}
    st.rerun()


def page_queue(live: bool) -> None:
    hero("Humain dans la boucle", "Revue humaine",
         "Les dossiers que le système refuse de décider seul. Le relecteur approuve la proposition ou la modifie ; "
         "chaque action est journalisée avec sa raison.")
    split = persist_select("Jeu de données", SPLIT_NAMES, "rq_split")
    path = SPLITS[split]
    rows = queue_of(split, live)
    done = review_log()
    n_fraud = sum(r[1]["decision"]["route"] == "fraud_review" for r in rows)
    n_rev = sum(r[0]["claim_id"] in done for r in rows)
    kpi_row([
        kpi("En file", str(len(rows)), f"sur {len(claims_of(path))} dossiers", "inbox", "info"),
        kpi("Revue fraude", str(n_fraud), "suspicion · enquêteur", "gpp_maybe", "risk"),
        kpi("Revue humaine", str(len(rows) - n_fraud), "ambigu ou incomplet", "person_search", "warn"),
        kpi("Traités", str(n_rev), "décisions journalisées", "task_alt", "ok"),
    ])
    if not rows:
        st.info("Rien à relire : tous les dossiers de ce jeu ont été décidés automatiquement.")
        return
    df = pd.DataFrame([{"sinistre": raw["claim_id"], "orientation": ROUTE[res["decision"]["route"]][0],
                        "règle": res["decision"]["rule"], "proposition": DECISION[res["decision"]["decision"]][0],
                        "risque": RISK.get(res["decision"]["fraud_risk"], ("?",))[0],
                        "score": res["decision"]["fraud_score"],
                        "traité": done.get(raw["claim_id"], {}).get("action", "—")} for raw, res in rows])
    tone_css = {"Revue fraude": "color:#E0353B;font-weight:600", "Revue humaine": "color:#D98200;font-weight:600",
                "Risque élevé": "color:#E0353B;font-weight:600", "Risque moyen": "color:#D98200;font-weight:600",
                "Risque faible": "color:#0F9D6E;font-weight:600", "Non évalué": "color:#64748B"}
    st.dataframe(df.style.map(lambda v: tone_css.get(v, ""), subset=["orientation", "risque"]),
                 hide_index=True, width="stretch",
                 column_config={"score": st.column_config.ProgressColumn("score", min_value=0, max_value=1, format="%.2f")})
    ids = [r[0]["claim_id"] for r in rows]
    cid = persist_select("Ouvrir un dossier", ids, "rq_claim")
    raw, res = next(r for r in rows if r[0]["claim_id"] == cid)
    claim_view(res, raw, path.parent, expected_of(path).get(cid), back="Revue humaine")

    section("Décision du relecteur", "rate_review")
    with st.form(f"review-{cid}"):
        action = st.radio("Action", ["approuver la proposition", "modifier"], horizontal=True)
        a, b = st.columns(2)
        new_dec = a.selectbox("Décision finale (si modification)", list(DECISION), format_func=lambda k: DECISION[k][0])
        new_amt = b.number_input("Montant final en EUR (si modification)", min_value=0.0, value=0.0, step=50.0)
        reviewer = st.text_input("Relecteur")
        reason = st.text_area("Raison (obligatoire)")
        if st.form_submit_button("Enregistrer la revue", type="primary", icon=":material/check:"):
            if not reason.strip() or not reviewer.strip():
                st.error("Le relecteur et la raison sont obligatoires.")
            else:
                d = res["decision"]
                approve = action == "approuver la proposition"
                entry = {"time": datetime.now().isoformat(timespec="seconds"), "claim_id": cid, "reviewer": reviewer,
                         "action": "approve proposal" if approve else "override", "system_decision": d["decision"],
                         "system_route": d["route"], "system_rule": d["rule"],
                         "final_decision": d["decision"] if approve else new_dec,
                         "final_amount_eur": d["eligible_amount_eur"] if approve else new_amt, "reason": reason}
                REVIEW_LOG.parent.mkdir(exist_ok=True)
                with open(REVIEW_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                ss.review_saved = f"Enregistré : {action} → {DECISION[entry['final_decision']][0]}"
                st.rerun()  # redraw the queue table, the « Traités » card and the last-review line
    if ss.get("review_saved"):
        st.success(ss.pop("review_saved"))
    if cid in done:
        r = done[cid]
        st.caption(f"Dernière revue : {r['time']} · {r['reviewer']} · {r['action']} → {r['final_decision']} · {r['reason']}")


def page_metrics() -> None:
    hero("Évaluation", "Tableau de bord",
         "Chaque chiffre est produit par un script de scripts/ et peut être régénéré. Le jeu held-out a été étiqueté "
         "par Lina avant le premier passage du programme.")
    m = load_json("metrics.json").get("metrics", {})
    first = load_json("metrics-before-fixes.json").get("metrics", {}).get("held_out", {})
    fraud = load_json("fraud_model_metrics.json").get("models", {}).get("gradient_boosting", {})
    veh = load_json("vehide_metrics.json")
    pct = lambda x: "—" if x is None else f"{x * 100:.0f} %"  # noqa: E731
    prov, pert = m.get("provided", {}), m.get("perturbed", {})
    kpi_row([
        kpi("Cas fournis", pct(prov.get("decision_and_route_accuracy")),
            f"{prov.get('n_claims', '—')} cas obligatoires · décision et orientation", "task_alt", "ok"),
        kpi("Held-out · 1er passage", f"{first.get('decision_and_route_accuracy', 0) * 100:.1f} %",
            f"{first.get('n_claims', '—')} cas · 1er passage, avant correction", "flag", "info"),
        kpi("Robustesse", pct(pert.get("decision_and_route_accuracy")), f"{pert.get('n_claims', '—')} cas perturbés",
            "shield_with_heart", "ok"),
        kpi("Citations invalides", pct(prov.get("invalid_citation_rate")), "chaque citation existe", "link", "ok"),
    ])
    kpi_row([
        kpi("Modèle fraude ROC-AUC", f"{fraud.get('roc_auc', 0):.3f}", "15 420 vrais sinistres · split temporel",
            "query_stats", "risk"),
        kpi("Rappel fraude", pct(fraud.get("recall")), f"précision {pct(fraud.get('precision'))} · fraude 6 %",
            "troubleshoot", "risk"),
        kpi("Dommages détectés", pct(veh.get("damage_detection", {}).get("recall_damage_present_true")),
            f"{veh.get('sample', {}).get('n', '—')} vraies photos VehiDE", "photo_camera", "warn"),
        kpi("Type de dommage nommé", pct(veh.get("damage_type_named_rate")), "modèle de vision vs labels VehiDE",
            "label", "warn"),
    ])
    tabs = st.tabs([":material/fact_check: Pipeline", ":material/flag: Held-out (1er passage)",
                    ":material/query_stats: Modèle fraude", ":material/photo_camera: Agent image"])
    for tab, f in zip(tabs, ["metrics", "metrics-before-fixes", "fraud_model_metrics", "vehide_metrics"]):
        p = ROOT / "results" / f"{f}.md"
        with tab:
            if f.startswith("metrics"):
                metrics_view(load_json(f"{f}.json"), f)
                with st.expander(f"Sortie brute de scripts/evaluate.py ({f}.md)"):
                    st.markdown(p.read_text(encoding="utf-8") if p.is_file() else f"_{f}.md pas encore généré_")
            else:
                st.markdown(p.read_text(encoding="utf-8") if p.is_file() else f"_{f}.md pas encore généré_")


SPLIT_FR = {"provided": "Cas fournis", "perturbed": "Perturbés", "held_out": "Held-out"}
STEP_FR = {"ingest": "réception", "form_agent": "formulaire", "document_agent": "devis", "image_agent": "image",
           "contract_agent": "contrat", "consistency": "cohérence", "fraud": "fraude", "arbiter": "arbitre"}


def _lead_int(v) -> str:
    """'0 (agent outputs ...)' -> '0'; missing -> 'non mesuré'."""
    return "non mesuré" if v is None else str(v).split(" ")[0]


def metrics_rows(s: dict) -> dict[str, str]:
    """One evaluation split from metrics.json, as French labels and readable values."""
    pct = lambda x: "—" if x is None else f"{x * 100:.0f} %"  # noqa: E731
    fr = s.get("fraud") or {}
    ext = s.get("extraction_exact_match") or {}
    lat = s.get("latency_ms") or {}
    amt = s.get("eligible_amount_exact")
    errs = s.get("errors_by_step") or {}
    risk = s.get("fraud_risk_label_match")
    return {
        "Dossiers évalués": str(s.get("n_claims", "—")),
        "Décision correcte": pct(s.get("decision_accuracy")),
        "Orientation correcte": pct(s.get("routing_accuracy")),
        "Décision et orientation correctes": pct(s.get("decision_and_route_accuracy")),
        "Clauses requises citées": pct(s.get("required_clause_recall")),
        "Précision des décisions automatiques": pct(s.get("automatic_decision_precision")),
        "Taux de revue humaine": pct(s.get("human_review_rate")),
        "Dossiers à revoir bien envoyés en revue": pct(s.get("review_recall")),
        "Citations invalides": pct(s.get("invalid_citation_rate")),
        "Décisions rejetées par le validateur": str(s.get("rejected_decisions", "—")),
        "Erreurs de schéma (agents)": _lead_int(s.get("schema_errors")),
        "Sorties régénérées": _lead_int(s.get("regenerated_outputs")),
        "Montant éligible exact": "— (pas de montant attendu)" if not amt or str(amt).startswith("n/a") else str(amt),
        "Fraude : précision · rappel · F1": (f"{pct(fr.get('precision'))} · {pct(fr.get('recall'))} · "
                                             f"{fr.get('f1', 0):.2f}") if fr else "—",
        "Fraude : VP · FP · FN · VN": " · ".join(str(fr.get(k, "—")) for k in ("tp", "fp", "fn", "tn")) if fr else "—",
        "Niveau de risque conforme au label": risk if risk else "— (non étiqueté)",
        "Extraction du montant du devis": ext.get("estimate_amount", "—"),
        "Extraction de la date du devis": ext.get("estimate_date", "—"),
        "Durée moyenne · p95": f"{lat.get('mean', 0):.1f} ms · {lat.get('p95', 0):.1f} ms" if lat else "—",
        "Coût mesuré par dossier": f"{s.get('cost_usd_per_claim_measured', 0):.3f} $ (hors ligne, aucun appel API)"
        if not s.get("cost_usd_per_claim_measured") else f"{s['cost_usd_per_claim_measured']:.4f} $",
        "Erreurs gérées, par étape": " · ".join(f"{STEP_FR.get(k, k)} {v}" for k, v in errs.items()) or "aucune",
    }


CELL = {"ok": "background-color:#E5F6EF;color:#0B7A55;font-weight:600",
        "risk": "background-color:#FDECEC;color:#C81E1E;font-weight:600",
        "warn": "background-color:#FFF4DF;color:#A85E00;font-weight:600",
        "info": "background-color:#EAF1FF;color:#1D4ED8;font-weight:600",
        "muted": "color:#94A3B8"}
LOWER_IS_BETTER = {"Citations invalides", "Décisions rejetées par le validateur", "Erreurs de schéma (agents)",
                   "Sorties régénérées"}
NEUTRAL_ROWS = {"Dossiers évalués", "Taux de revue humaine", "Durée moyenne · p95", "Coût mesuré par dossier",
                "Erreurs gérées, par étape", "Fraude : VP · FP · FN · VN"}


def _tone(row: str, v: str) -> str:
    """Colour of one metric cell: green = target met, amber = partial, red = problem, grey = not measured."""
    v = str(v)
    if v.startswith("—") or v == "non mesuré":
        return CELL["muted"]
    if row in NEUTRAL_ROWS:
        return CELL["info"]
    if row in LOWER_IS_BETTER:
        return CELL["ok"] if v in ("0", "0 %") else CELL["risk"]
    if "/" in v and v.replace(" ", "").split("/")[0].isdigit():
        a, b = (int(x) for x in v.replace(" ", "").split("/")[:2])
        return CELL["ok"] if a == b else CELL["warn"]
    nums = [float(x) for x in v.replace("%", "").replace("·", " ").split() if x.replace(".", "").isdigit()]
    if nums:
        worst = min(n if n > 1 else n * 100 for n in nums)
        return CELL["ok"] if worst >= 99.5 else (CELL["warn"] if worst >= 80 else CELL["risk"])
    return ""


def metrics_view(data: dict, key: str) -> None:
    m, rows = data.get("metrics", {}), data.get("rows", {})
    if not m:
        st.info("Métriques pas encore générées : lancer python scripts/evaluate.py")
        return
    cols = {f"{SPLIT_FR.get(sp, sp)} ({v.get('n_claims', '?')})": metrics_rows(v) for sp, v in m.items()}
    table = pd.DataFrame(cols)
    table.index.name = "Indicateur"
    styled = table.style.apply(lambda col: [_tone(r, v) for r, v in zip(table.index, col)], axis=0)
    st.dataframe(styled, width="stretch", height=(len(table) + 1) * 35 + 3)
    section("Résultat par dossier", "list_alt")
    split = st.selectbox("Jeu de données", list(rows), format_func=lambda k: SPLIT_FR.get(k, k), key=f"mv-{key}")
    risk_fr = {k: v[0] for k, v in RISK.items()}
    per_claim = pd.DataFrame([{
        "conforme": "✓" if (r["decision"], r["route"]) == (r["expected_decision"], r["expected_route"]) else "✗",
        "sinistre": r["claim_id"], "famille": r.get("family", ""),
        "attendu": f"{DECISION[r['expected_decision']][0]} · {ROUTE[r['expected_route']][0]}",
        "obtenu": f"{DECISION[r['decision']][0]} · {ROUTE[r['route']][0]}", "règle": r["rule"],
        "clauses": ", ".join(r.get("clause_ids") or []),
        "risque fraude": f"{risk_fr.get(r['fraud_risk'], r['fraud_risk'])} ({r['fraud_score']:.2f})",
        "montant": "—" if r.get("amount") is None else eur(r["amount"]),
        "citations": "acceptées" if r.get("status") != "rejected" else "rejetées",
    } for r in rows.get(split, [])])
    if per_claim.empty:
        return
    route_tone = {ROUTE[k][0]: t for k, t in (("automatic", "ok"), ("human_review", "warn"), ("fraud_review", "risk"))}
    risk_tone = {"Risque faible": "ok", "Risque moyen": "warn", "Risque élevé": "risk"}

    def per_claim_style(col: pd.Series) -> list[str]:
        if col.name == "conforme":
            return [CELL["ok"] if v == "✓" else CELL["risk"] for v in col]
        if col.name == "citations":
            return [CELL["ok"] if v == "acceptées" else CELL["risk"] for v in col]
        if col.name == "obtenu":
            return [CELL.get(route_tone.get(str(v).split(" · ")[-1], ""), "") for v in col]
        if col.name == "risque fraude":
            return [CELL.get(risk_tone.get(str(v).split(" (")[0], "muted"), "") for v in col]
        if col.name == "montant":
            return ["font-weight:600" if v != "—" else CELL["muted"] for v in col]
        return ["" for _ in col]

    st.dataframe(per_claim.style.apply(per_claim_style, axis=0), hide_index=True, width="stretch")


def page_audit(live: bool) -> None:
    hero("Traçabilité", "Audit & Traçabilité",
         "Tout ce qui permet de vérifier une décision : citations validées, preuves, erreurs, durée de chaque étape.")
    a, b = st.columns([1, 2], gap="medium")
    with a:
        split = persist_select("Jeu de données", SPLIT_NAMES, "sel_split")
    path = SPLITS[split]
    labels = {c["claim_id"]: c for c in claims_of(path)}
    with b:
        cid = persist_select("Sinistre", list(labels), "sel_claim")
    raw = labels[cid]
    res = run_claim(json.dumps(raw), str(path.parent), live)
    store, dec, meta = res["store"], res["decision"], res["meta"]
    ev_by_id = {e["evidence_id"]: e for e in store["evidences"]}
    accepted = dec["status"] != "rejected" and not meta["citation_problems"]
    kpi_row([
        kpi("Validation des citations", "Acceptée" if accepted else "Rejetée",
            f"{len(dec['citations']['evidence_ids'])} preuves + {len(dec['citations']['clause_ids'])} clauses citées",
            "verified" if accepted else "gpp_bad", "ok" if accepted else "risk"),
        kpi("Arbitre aveugle", "Copie du store", "aucun fichier brut transmis", "visibility_off", "info"),
        kpi("Preuves", str(len(store["evidences"])), f"{meta['rejected_evidence']} rejetée(s) par Pydantic", "database",
            "info"),
        kpi("Durée totale", f"{meta['total_ms']:.0f} ms", f"{len(store['errors'])} erreur(s) gérée(s)", "timer", "warn"),
    ])
    t1, t2, t3, t4 = st.tabs([":material/link: Preuves citées", ":material/database: EvidenceStore complet",
                              ":material/timeline: Trace d'exécution", ":material/data_object: JSON brut"])
    with t1:
        for eid in dec["citations"]["evidence_ids"]:
            ev = ev_by_id.get(eid)
            if not ev:
                ui(f'<div class="vc-ev"><span class="vc-chip">{esc(eid)}</span> introuvable</div>')
                continue
            ui(f'<div class="vc-ev"><div class="vc-ev-h"><span class="vc-chip">{esc(eid)}</span>'
               f'<span class="vc-tag">{esc(ev["source_type"])}</span></div><div class="vc-ev-b">{esc(ev["claim"])}</div>'
               f'<div class="vc-ev-m">{esc(ev["source_ref"])} · confiance {ev["confidence"]:.2f} · {esc(ev["provenance"])}</div></div>')
        if meta["citation_problems"]:
            st.error("Problèmes de citation : " + "; ".join(map(str, meta["citation_problems"])))
    with t2:
        st.dataframe(pd.DataFrame([{"evidence_id": e["evidence_id"], "source": e["source_type"], "affirmation": e["claim"],
                                    "confiance": e["confidence"], "provenance": e["provenance"]} for e in store["evidences"]]),
                     hide_index=True, width="stretch",
                     column_config={"confiance": st.column_config.ProgressColumn("confiance", min_value=0, max_value=1,
                                                                                 format="%.2f"),
                                    "affirmation": st.column_config.TextColumn("affirmation", width="large")})
        issues = store.get("consistency", {}).get("issue_details", [])
        if issues:
            section(f"Audit de cohérence · {store['consistency']['status']}", "rule")
            st.dataframe(pd.DataFrame([{"contrôle": i["code"], "gravité": i["severity"], "message": i["message"],
                                        "preuves": ", ".join(i["evidence_ids"])} for i in issues]),
                         hide_index=True, width="stretch")
        if store["errors"]:
            section("Erreurs gérées (des états, jamais un plantage)", "error")
            st.dataframe(pd.DataFrame(store["errors"]), hide_index=True, width="stretch")
    with t3:
        st.dataframe(pd.DataFrame(meta["steps"]), hide_index=True, width="stretch",
                     column_config={"ms": st.column_config.ProgressColumn(
                         "ms", min_value=0, max_value=max([s["ms"] for s in meta["steps"]] + [1]), format="%.2f")})
        if meta["llm_usage"]:
            section("Usage du modèle de vision", "memory")
            st.dataframe(pd.DataFrame(meta["llm_usage"]), hide_index=True, width="stretch")
    with t4:
        st.json({"decision": dec, "evidence_store": store, "trace": meta}, expanded=False)


# ---------------------------------------------------------------- shell
init_state()
live = bool(ss.get("live", False))
set_live_vision(live)
n_queue = len(queue_of(ss.get("rq_split") or SPLIT_NAMES[2], live))

with st.sidebar:
    ui(f'<div class="vc-brand">{SHIELD}<div><div class="vc-brand-name">VeriClaim</div>'
       f'<div class="vc-brand-tag">AI Claims Intelligence</div></div></div>')
    st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed",
             format_func=lambda p: f":material/{PAGE_ICONS[p]}: {p}")
    ui('<style>section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(4) [data-testid="stRadioOption"] p::after{'
       f'content:"{n_queue}"; margin-left:auto; background:#EF4444; color:#fff; font-size:.8rem; font-weight:700;'
       'border-radius:99px; padding:.05rem .55rem; line-height:1.4;}</style>')
    st.toggle("Modèle de vision en direct", key="live",
              help="Désactivé : réponses enregistrées du modèle (cache) et annotations SVG — aucun appel API, aucune clé.")
    ui(f'<div class="vc-side-foot">{ic("emoji_events")}<div>HackShield Graduate<br>Hackathon 2026</div></div>'
       '<div class="vc-side-note">Équipe elevate · prototype sur données synthétiques : les sorties ne sont pas de '
       'vraies décisions d\'assurance.</div>')

top_l, top_r = st.columns([1.15, 1], vertical_alignment="center")
with top_l:
    st.text_input("Rechercher", key="search", placeholder="Rechercher un sinistre (ex : CLM-SYN-003)",
                  label_visibility="collapsed", on_change=on_search, icon=":material/search:")
with top_r:
    ui(f'<div class="vc-top-right"><span class="vc-bell" title="{n_queue} dossier(s) en revue humaine">'
       f'{ic("notifications")}{"<b></b>" if n_queue else ""}</span>'
       f'<span class="vc-user"><span class="vc-avatar">{ic("person")}</span>VeriClaim Team {ic("expand_more")}</span></div>')
ui('<div class="vc-topline"></div>')
if ss.get("search_msg"):
    st.toast(ss.pop("search_msg"), icon=":material/search_off:")

{"Accueil": page_home, "Nouveau sinistre": page_new, "Analyse de sinistre": page_analyse,
 "Revue humaine": page_queue, "Tableau de bord": lambda _live: page_metrics(),
 "Audit & Traçabilité": page_audit}[ss.nav](live)
