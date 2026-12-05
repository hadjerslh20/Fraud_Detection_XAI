"""FraudGuard AI - prediction + explanation dashboard.  Run:  streamlit run dashboard/app.py
(Performance, global SHAP and XAI evaluation live in the report: python make_report.py)"""
import json, sys
from pathlib import Path
import joblib, pandas as pd
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_engineering import engineer_features
from src.shap_explainability import build_explainer, shap_values
from src.lime_explainability import build_lime, explain

st.set_page_config(page_title="FraudGuard AI", page_icon="🛡️", layout="wide")
MODELS = ROOT / "models"


@st.cache_resource
def load():
    meta = json.load(open(MODELS / "model_metadata.json"))
    model = XGBClassifier(); model.load_model(MODELS / "final_xgboost.json")
    prep = joblib.load(MODELS / "preprocessing_pipeline.joblib")
    bg = pd.read_csv(MODELS / "lime_background.csv")
    return meta, model, prep, bg, build_explainer(model), build_lime(bg)


meta, model, prep, BG, SHAP_EX, LIME_EX = load()
thr, names = meta["threshold"], meta["feature_names"]
ui, stats = meta["user_input_cols"], meta["num_stats"]


def bar(labels, values, title, xlab):
    pairs = list(zip(labels, values))[::-1]
    fig = go.Figure(go.Bar(x=[v for _, v in pairs], y=[l for l, _ in pairs], orientation="h",
                           marker_color=["#d62728" if v > 0 else "#2ca02c" for _, v in pairs]))
    fig.update_layout(title=title, xaxis_title=xlab, height=420, margin=dict(l=10, r=10, t=50, b=10))
    return fig


st.title("🛡️ FraudGuard AI")
st.caption("Enter a transaction to get a fraud-risk score and an explanation of *why*. "
           "This is decision support, not a confirmed fraud verdict.")

with st.form("tx"):
    c = st.columns(3)
    row = {}
    d = c[0].date_input("Date"); t = c[0].time_input("Time")
    for k, col in enumerate(ui["cat"]):
        row[col] = c[(k + 1) % 3].selectbox(col.replace("_", " "), meta["cat_options"][col])
    for k, col in enumerate(ui["num"]):
        row[col] = c[k % 3].number_input(col.replace("_", " "), value=float(round(stats[col]["median"], 2)))
    for k, col in enumerate(ui["bin"]):
        row[col] = int(c[k % 3].checkbox(col.replace("_", " ")))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    raw = engineer_features(pd.DataFrame([{**row, "Timestamp": pd.Timestamp.combine(d, t)}]))
    for col in ui["num"]:
        s = stats[col]
        if not (s["min"] <= row[col] <= s["max"]):
            st.warning(f"{col} = {row[col]} is outside the training range [{s['min']:.1f}, {s['max']:.1f}]")
    T = prep.transform(raw)[names]
    p = float(model.predict_proba(T)[:, 1][0])
    (st.error if p >= thr else st.success)(
        f"{'⚠️ Fraud suspected' if p >= thr else '✅ Looks legitimate'}  —  P(fraud) = {p:.1%}  (decision threshold {thr:.2f})")

    st.subheader("Why this prediction?")
    l, r = st.columns(2)
    sv = shap_values(SHAP_EX, T)[0]
    top = pd.Series(sv, index=names).sort_values(key=abs, ascending=False)[:10]
    l.plotly_chart(bar(top.index, top.values, "SHAP: contribution to the fraud score", "log-odds contribution"), width="stretch")
    with r:
        with st.spinner("Running LIME..."):
            e = explain(LIME_EX, model, T.iloc[0], num_features=10)
        lw = e.as_list(label=1)
        r.plotly_chart(bar([a for a, _ in lw], [b for _, b in lw], f"LIME: local explanation (R² = {e.score:.2f})", "local weight"), width="stretch")
    st.caption("Red pushes toward fraud, green toward legitimate. SHAP values are exact for the model (log-odds); "
               "LIME weights come from a local surrogate and can vary between runs, so treat low R² with caution.")
    with st.expander("Transformed model input"):
        st.dataframe(T.T.rename(columns={0: "value"}))