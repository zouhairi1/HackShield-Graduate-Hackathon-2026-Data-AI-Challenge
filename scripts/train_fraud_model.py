"""Fraud model on real labels: Kaggle "Vehicle Insurance Claim Fraud Detection" (fraud_oracle.csv, CC0).

Purpose (see README, "Fraud model on real labels"):
  1. measure how well a learned model separates fraudulent claims on real labelled data;
  2. check empirically the red flags used by VeriClaim's rule-based fraud score (early claim, ...).
The model is NOT used by the arbiter: the synthetic claims do not carry the Kaggle features
(fault, base policy, driver profile...), so a model score would be unsupported by cited evidence.

Fairness: the dataset holds personal attributes (Sex, Age, AgeOfPolicyHolder, MaritalStatus). The main
models keep every column (reference numbers); the same models are retrained without these attributes and
the flag rate by sex is reported for both, so the cost of removing them is measured.

Split: temporal — train on 1994-1995, test on 1996 (no future leakage); the decision threshold is
chosen on a validation part of the training years (stratified 20 %), never on the test year.

Usage:  python scripts/train_fraud_model.py [--csv data/kaggle-fraud/fraud_oracle.csv]
Output: results/fraud_model_metrics.json, results/fraud_model_metrics.md
Needs:  pip install -r requirements-optional.txt   (scikit-learn)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGET = "FraudFound_P"
DROP = ["PolicyNumber", "RepNumber", "Year"]  # identifiers / split variable
SEED = 42
PERSONAL = ["Sex", "Age", "AgeOfPolicyHolder", "MaritalStatus"]  # protected / personal attributes


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    # 1 row has Age 0 / DayOfWeekClaimed "0" (known dataset defect): keep it, the encoders handle it
    return df


def models(cat_cols: list[str], num_cols: list[str]) -> dict[str, Pipeline]:
    onehot = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                                ("num", StandardScaler(), num_cols)])
    ordinal = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                  cat_cols), ("num", "passthrough", num_cols)])
    n_cat = len(cat_cols)
    return {
        "logistic_regression": Pipeline([("prep", onehot), ("clf", LogisticRegression(
            max_iter=3000, class_weight="balanced", C=0.5))]),
        "gradient_boosting": Pipeline([("prep", ordinal), ("clf", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced",
            categorical_features=list(range(n_cat)), random_state=SEED))]),
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.995, 200)))
    return float(max(grid, key=lambda t: f1_score(y, p >= t, zero_division=0)))


def scores(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    yhat = p >= t
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    return {"roc_auc": round(roc_auc_score(y, p), 3), "pr_auc": round(average_precision_score(y, p), 3),
            "threshold": round(t, 4), "precision": round(precision_score(y, yhat, zero_division=0), 3),
            "recall": round(recall_score(y, yhat), 3), "f1": round(f1_score(y, yhat), 3),
            "flagged_rate": round(float(yhat.mean()), 3),
            "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}}


def red_flags(df: pd.DataFrame) -> list[dict]:
    """Observed fraud rate for the dataset columns closest to VeriClaim's rule signals."""
    base = df[TARGET].mean()
    rows = []
    for col, vericlaim_signal in [("Days_Policy_Accident", "early_claim / very_early_claim"),
                                  ("Days_Policy_Claim", "early_claim"),
                                  ("AddressChange_Claim", "(not modelled)"),
                                  ("Fault", "(not modelled)"),
                                  ("BasePolicy", "coverage (D3)"),
                                  ("PoliceReportFiled", "(not modelled)")]:
        for val, g in df.groupby(col):
            rows.append({"column": col, "value": str(val), "n": int(len(g)),
                         "fraud_rate": round(float(g[TARGET].mean()), 3),
                         "lift": round(float(g[TARGET].mean() / base), 2), "vericlaim_signal": vericlaim_signal})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data/kaggle-fraud/fraud_oracle.csv"))
    args = ap.parse_args()
    path = Path(args.csv)
    if not path.is_file():
        print(f"Dataset not found: {path}\nDownload https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection "
              f"and put fraud_oracle.csv in data/kaggle-fraud/", file=sys.stderr)
        return 1

    df = load(path)
    feats = [c for c in df.columns if c not in DROP + [TARGET]]
    num_cols = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feats if c not in num_cols]
    df[cat_cols] = df[cat_cols].astype(str)

    train_all, test = df[df.Year <= 1995], df[df.Year == 1996]
    train, val = train_test_split(train_all, test_size=0.2, stratify=train_all[TARGET], random_state=SEED)
    X = lambda d: d[cat_cols + num_cols]

    out = {"dataset": {"file": path.name, "source": "https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection",
                       "license": "CC0 1.0", "rows": int(len(df)), "features": len(feats),
                       "fraud_rate": round(float(df[TARGET].mean()), 3)},
           "split": {"train": f"1994-1995 ({len(train)} rows, threshold chosen on {len(val)} validation rows)",
                     "test": f"1996 ({len(test)} rows, {int(test[TARGET].sum())} frauds)"},
           "baseline_flag_all": {"precision": round(float(test[TARGET].mean()), 3), "recall": 1.0},
           "models": {}}

    for name, pipe in models(cat_cols, num_cols).items():
        t0 = time.perf_counter()
        pipe.fit(X(train), train[TARGET])
        fit_s = time.perf_counter() - t0
        t = best_threshold(val[TARGET].to_numpy(), pipe.predict_proba(X(val))[:, 1])
        # refit on all training years, keep the validation threshold
        pipe.fit(X(train_all), train_all[TARGET])
        p = pipe.predict_proba(X(test))[:, 1]
        m = scores(test[TARGET].to_numpy(), p, t)
        m["fit_seconds"] = round(fit_s, 2)
        t1 = time.perf_counter(); pipe.predict_proba(X(test)); m["predict_ms_per_claim"] = round(
            (time.perf_counter() - t1) * 1000 / len(test), 4)
        imp = permutation_importance(pipe, X(test), test[TARGET], scoring="average_precision",
                                     n_repeats=5, random_state=SEED)
        top = sorted(zip(cat_cols + num_cols, imp.importances_mean), key=lambda x: -x[1])[:8]
        m["top_features_permutation_pr_auc"] = [{"feature": f, "importance": round(float(v), 4)} for f, v in top]
        cv = cross_val_score(pipe, X(df), df[TARGET], scoring="roc_auc",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        m["random_5fold_roc_auc"] = {"mean": round(float(cv.mean()), 3), "std": round(float(cv.std()), 3)}
        out["models"][name] = m
        print(f"[{name}] test 1996: ROC-AUC {m['roc_auc']} PR-AUC {m['pr_auc']} "
              f"P/R/F1 {m['precision']}/{m['recall']}/{m['f1']} (t={m['threshold']}) | random 5-fold ROC-AUC "
              f"{m['random_5fold_roc_auc']['mean']}")

    # same models without personal attributes; flag rate by sex for both variants (fairness check)
    cat_np = [c for c in cat_cols if c not in PERSONAL]
    num_np = [c for c in num_cols if c not in PERSONAL]
    Xnp = lambda d: d[cat_np + num_np]
    full = models(cat_cols, num_cols)
    out["without_personal_attributes"] = {"removed": PERSONAL, "models": {}}
    for name, pipe in models(cat_np, num_np).items():
        pipe.fit(Xnp(train), train[TARGET])
        t = best_threshold(val[TARGET].to_numpy(), pipe.predict_proba(Xnp(val))[:, 1])
        pipe.fit(Xnp(train_all), train_all[TARGET])
        p = pipe.predict_proba(Xnp(test))[:, 1]
        m = scores(test[TARGET].to_numpy(), p, t)
        cv = cross_val_score(pipe, Xnp(df), df[TARGET], scoring="roc_auc",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        m["random_5fold_roc_auc"] = {"mean": round(float(cv.mean()), 3), "std": round(float(cv.std()), 3)}
        ref = full[name]
        ref.fit(X(train), train[TARGET])
        t_ref = best_threshold(val[TARGET].to_numpy(), ref.predict_proba(X(val))[:, 1])
        ref.fit(X(train_all), train_all[TARGET])
        p_ref = ref.predict_proba(X(test))[:, 1]
        m["flag_rate_by_sex"] = {
            "with_personal": {str(g): round(float((p_ref[(test.Sex == g).to_numpy()] >= t_ref).mean()), 3)
                              for g in sorted(test.Sex.unique())},
            "without_personal": {str(g): round(float((p[(test.Sex == g).to_numpy()] >= t).mean()), 3)
                                 for g in sorted(test.Sex.unique())},
            "fraud_rate": {str(g): round(float(test[TARGET][test.Sex == g].mean()), 3) for g in sorted(test.Sex.unique())}}
        out["without_personal_attributes"]["models"][name] = m
        print(f"[{name} without {'/'.join(PERSONAL)}] test 1996: ROC-AUC {m['roc_auc']} PR-AUC {m['pr_auc']} "
              f"P/R/F1 {m['precision']}/{m['recall']}/{m['f1']} | random 5-fold {m['random_5fold_roc_auc']['mean']} "
              f"| flag rate by sex {m['flag_rate_by_sex']}")

    out["red_flags"] = red_flags(df)
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / "fraud_model_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = ["# Fraud model on real labels (Kaggle, CC0)", "",
          f"Dataset: {out['dataset']['rows']} claims, {out['dataset']['features']} features, "
          f"fraud rate {out['dataset']['fraud_rate']:.1%}. Split: train {out['split']['train']}; "
          f"test {out['split']['test']}. Baseline (flag everything): precision {out['baseline_flag_all']['precision']}.",
          "", "Temporal test (1996, threshold fixed on 1994-95 validation). Last column: ROC-AUC with a random "
              "stratified 5-fold split (all years) — the setting usually reported for this dataset; the temporal "
              "test is harder and more realistic.",
          "", "| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Flagged | TP | FP | FN | TN | Random 5-fold ROC-AUC |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in out["models"].items():
        c = m["confusion"]
        md.append(f"| {n} | {m['roc_auc']} | {m['pr_auc']} | {m['precision']} | {m['recall']} | {m['f1']} | "
                  f"{m['flagged_rate']:.1%} | {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} | "
                  f"{m['random_5fold_roc_auc']['mean']} ± {m['random_5fold_roc_auc']['std']} |")
    for n, m in out["models"].items():
        md += ["", f"Top features ({n}, permutation importance on PR-AUC): " +
               ", ".join(f"{x['feature']} ({x['importance']})" for x in m["top_features_permutation_pr_auc"])]
    w = out["without_personal_attributes"]
    md += ["", f"## Without personal attributes ({', '.join(w['removed'])})", "",
           "Same models, same split and threshold rule, retrained without the personal attributes. "
           "Flag rate by sex = share of test claims flagged, with all columns vs without personal attributes "
           "(observed fraud rate by sex in the last column).", "",
           "| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Random 5-fold ROC-AUC | Flag rate by sex: all columns | Flag rate by sex: without personal | Fraud rate by sex |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda d: " · ".join(f"{k} {v:.1%}" for k, v in d.items())
    for n, m in w["models"].items():
        f = m["flag_rate_by_sex"]
        md.append(f"| {n} | {m['roc_auc']} | {m['pr_auc']} | {m['precision']} | {m['recall']} | {m['f1']} | "
                  f"{m['random_5fold_roc_auc']['mean']} ± {m['random_5fold_roc_auc']['std']} | "
                  f"{fmt(f['with_personal'])} | {fmt(f['without_personal'])} | {fmt(f['fraud_rate'])} |")
    md += ["", "## Red flags: observed fraud rate (all years)", "",
           "| Column | Value | n | Fraud rate | Lift | VeriClaim signal |", "|---|---|---|---|---|---|"]
    md += [f"| {r['column']} | {r['value']} | {r['n']} | {r['fraud_rate']:.1%} | {r['lift']} | {r['vericlaim_signal']} |"
           for r in out["red_flags"]]
    md += ["", "The model is a measurement, not a decision input: the synthetic claims do not carry these features, "
               "so VeriClaim keeps its rule-based, evidence-cited fraud score."]
    (res / "fraud_model_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("-> results/fraud_model_metrics.json, results/fraud_model_metrics.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
