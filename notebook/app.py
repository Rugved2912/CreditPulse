"""Loan Default Risk Screener (v2).  Run with:  streamlit run app.py"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Loan Risk Screener", page_icon="🏦", layout="wide")


# ---------- 1. load the model and the info file (cached, so it loads only once) ----------
@st.cache_resource
def load():
    bundle = joblib.load(HERE / "models" / "loan_model_v2.joblib")
    meta = json.loads((HERE / "models" / "model_meta_v2.json").read_text())
    return bundle, meta


try:
    bundle, meta = load()
except FileNotFoundError:
    st.error("Model files not found. Run Steps A–B in the notebook so the `models/` folder is created next to app.py.")
    st.stop()

pipe, THR = bundle["pipeline"], bundle["threshold"]
RAW_NUM, CAT = meta["raw_numeric"], meta["categorical"]
ALL_INPUTS = RAW_NUM + CAT

LABELS = {  # friendly names for coded values; anything not listed is shown as-is
    "occupancy_type": {"pr": "Primary residence", "sr": "Secondary residence", "ir": "Investment property"},
    "Neg_ammortization": {"neg": "Negative amortization", "not_neg": "No negative amortization"},
    "business_or_commercial": {"b/c": "Business / commercial", "nob/c": "Not business / commercial"},
}
pretty = lambda c: c.replace("_", " ").replace("dtir1", "Debt-to-income (dtir1)").replace("LTV", "LTV (%)").capitalize() \
    if c not in ("LTV", "dtir1") else {"LTV": "Loan-to-value, LTV (%)", "dtir1": "Debt-to-income, dtir1 (%)"}[c]


# ---------- 2. the one function that turns user inputs into a score ----------
def score(df: pd.DataFrame) -> np.ndarray:
    df = df.copy()
    # same feature we engineered in the notebook (Step 3) -- must match exactly
    df["loan_to_income"] = (df["loan_amount"] / df["income"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    return pipe.predict_proba(df[bundle["numeric"] + bundle["categorical"]])[:, 1]


def verdict(s: float):
    if s >= THR:
        return "error", "High risk: refer for manual review"
    if s >= THR * 0.7:
        return "warning", "Borderline: review recommended"
    return "success", "Lower risk"


# ---------- 3. the page ----------
st.title("🏦 Loan Default Risk Screener")
st.caption(f"Model: **{bundle['model_name']}**. A decision-support tool that ranks applicants by risk; it does not approve or reject loans.")
tab1, tab2, tab3 = st.tabs(["Single applicant", "Batch (CSV)", "About the model"])

with tab1:
    with st.form("applicant"):
        cols = st.columns(3)
        row = {}
        for i, c in enumerate(RAW_NUM):
            s = meta["stats"][c]
            with cols[i % 3]:
                if c == "Credit_Score":
                    row[c] = st.slider(pretty(c), int(s["min"]), int(s["max"]), int(s["median"]))
                else:
                    row[c] = st.number_input(pretty(c), min_value=0.0, value=float(round(s["median"], 2)),
                                             step=1.0 if s["median"] < 1000 else 1000.0,
                                             help=f"Typical range in training data: {s['p01']:,.0f} to {s['p99']:,.0f}")
        for i, c in enumerate(CAT):
            with cols[(len(RAW_NUM) + i) % 3]:
                row[c] = st.selectbox(pretty(c), meta["categories"][c],
                                      format_func=lambda v, c=c: LABELS.get(c, {}).get(v, str(v)))
        submitted = st.form_submit_button("Assess risk", type="primary")

    if submitted:
        s = float(score(pd.DataFrame([row]))[0])
        kind, text = verdict(s)
        left, right = st.columns([1, 2])
        left.metric("Risk score", f"{s:.0%}")
        left.caption(f"Flag threshold: {THR:.0%}")
        getattr(right, kind)(f"**{text}**")
        right.progress(min(s, 1.0))
        st.caption("This is a relative risk score, not a literal probability of default. "
                   f"Roughly {meta['default_rate']:.0%} of loans in the training data defaulted.")

with tab2:
    st.write("Upload a CSV with these columns: `" + "`, `".join(ALL_INPUTS) + "`")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        data = pd.read_csv(up)
        missing = [c for c in ALL_INPUTS if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            out = data.copy()
            out["risk_score"] = score(data).round(4)
            out["flagged"] = (out["risk_score"] >= THR).astype(int)
            a, b = st.columns(2)
            a.metric("Applicants scored", f"{len(out):,}")
            b.metric("Flagged for review", f"{out['flagged'].sum():,} ({out['flagged'].mean():.0%})")
            st.dataframe(out.sort_values("risk_score", ascending=False))
            st.download_button("Download results", out.to_csv(index=False).encode(), "scored_loans.csv", "text/csv")

with tab3:
    m = meta["metrics"]
    st.subheader("Performance on unseen test data")
    k = st.columns(5)
    for col, (lab, key) in zip(k, [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Recall", "recall"),
                                   ("Precision", "precision"), ("F2", "f2")]):
        col.metric(lab, f"{m[key]:.2f}")
    st.caption(f"A model with no skill would score PR-AUC ≈ {meta['default_rate']:.2f} (the default rate). "
               f"The flag threshold ({THR:.2f}) favours catching defaulters, so many flags are false alarms.")
    st.subheader("Model comparison (5-fold cross-validation)")
    st.dataframe(pd.DataFrame(meta["cv_results"]).set_index("Model").round(3))
    st.subheader("What the model relies on")
    st.bar_chart(pd.Series(meta["importance"]).sort_values())
    st.info("Columns `rate_of_interest`, `Interest_rate_spread` and `Upfront_charges` were excluded: they are filled in "
            "only after a loan outcome is known and leaked the answer, which gave unrealistically perfect scores.")