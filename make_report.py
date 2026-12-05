"""Builds the full project report (overview, performance, global SHAP, local explanations, XAI evaluation).
Output: reports/report.html (self-contained) + PNG figures in reports/model_evaluation and reports/explainability.
Usage: python make_report.py [--dir models] [--n-local 3]"""
import argparse, base64, io, json
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from src.lime_explainability import build_lime, explain

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="models"); ap.add_argument("--n-local", type=int, default=3)
a = ap.parse_args()
MD = Path(a.dir); REP = Path("reports"); EV = REP / "model_evaluation"; EX = REP / "explainability"
for d in (EV, EX): d.mkdir(parents=True, exist_ok=True)
meta = json.load(open(MD / "model_metadata.json")); xai = json.load(open(MD / "xai_evaluation.json"))
model = XGBClassifier(); model.load_model(MD / "final_xgboost.json")
Xs = pd.read_csv(MD / "test_sample.csv"); ys = np.load(MD / "test_sample_y.npy"); SV = np.load(MD / "shap_values_sample.npy")
bg = pd.read_csv(MD / "lime_background.csv"); names = meta["feature_names"]; M = meta["metrics"]; T = M["test"]; thr = meta["threshold"]
keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
html = []


def fig_html(fig, folder, fname, caption=""):
    fig.tight_layout(); fig.savefig(folder / fname, dpi=140)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110); plt.close(fig)
    html.append(f'<figure><img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"><figcaption>{caption}</figcaption></figure>')


def table(df, fmt="{:.3f}"):
    html.append(df.to_html(float_format=lambda v: fmt.format(v), border=0, classes="t"))


def hbar(ax, labels, vals, title):
    ax.barh(labels[::-1], vals[::-1], color=["#d62728" if v > 0 else "#2ca02c" for v in vals[::-1]]); ax.set_title(title, fontsize=10)


# 1 Overview ------------------------------------------------------------------
a_ = meta["audit"]; sp = meta["split_sizes"]
html.append("<h1>FraudGuard AI - Project report</h1><h2>1. Overview</h2>")
table(pd.DataFrame({"value": {"Transactions": a_["n_rows"], "Fraud ratio": a_["fraud_ratio"], "Missing cells": a_["n_missing_total"],
                              "Duplicate rows": a_["n_duplicates"], "Risk_Score used": meta["use_risk_score"],
                              "Train / Val / Test": " / ".join(map(str, sp)), "Train ends": meta["time_range"]["train_end"],
                              "Test starts": meta["time_range"]["test_start"], "Decision threshold (validation, F2)": round(thr, 3),
                              "Final n_estimators": meta["final_n_estimators"], "CV average precision": round(meta["cv_average_precision"], 4)}}), "{}")
html.append("<p><b>Best hyper-parameters</b></p>"); table(pd.DataFrame({"value": meta["best_params"]}), "{}")

# 2 Performance ---------------------------------------------------------------
html.append("<h2>2. Model performance (held-out test set)</h2>")
tbl = pd.DataFrame({k: {m: v[m] for m in keys} for k, v in M.items()}).T; tbl.round(4).to_csv(EV / "metrics_table.csv"); table(tbl, "{:.4f}")
cm = T["confusion_matrix"]; z = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
f, ax = plt.subplots(figsize=(4.2, 3.8)); ax.imshow(z, cmap="Blues")
for (i, j), v in np.ndenumerate(z): ax.text(j, i, v, ha="center", va="center", fontsize=13, color="white" if v > z.max() / 2 else "black")
ax.set_xticks([0, 1], ["Pred legit", "Pred fraud"]); ax.set_yticks([0, 1], ["Actual legit", "Actual fraud"]); ax.set_title(f"Confusion matrix (thr={thr:.2f})")
fig_html(f, EV, "confusion_matrix.png")
f, ax = plt.subplots(1, 2, figsize=(9, 3.8))
ax[0].plot(T["roc"]["fpr"], T["roc"]["tpr"]); ax[0].plot([0, 1], [0, 1], "--", c="grey"); ax[0].set(title=f"ROC (AUC={T['roc_auc']:.3f})", xlabel="FPR", ylabel="TPR")
ax[1].plot(T["pr"]["recall"], T["pr"]["precision"]); ax[1].set(title=f"PR (AP={T['pr_auc']:.3f})", xlabel="Recall", ylabel="Precision")
fig_html(f, EV, "roc_pr_curves.png")
sub = tbl.loc[[k for k in ("train", "test", "test_at_0.5") if k in tbl.index]]
ax = sub.T.plot.bar(figsize=(8, 3.6), title="Train vs test"); ax.set_ylim(0, 1.05); fig_html(ax.figure, EV, "train_vs_test.png",
    "'train' is in-sample (train+val refit). Metrics near 1.0 on every split deserve a leakage check.")

# 3 Global SHAP ---------------------------------------------------------------
html.append("<h2>3. Global SHAP</h2><p>Computed on a random sample of the test set; values are in log-odds.</p>")
imp = pd.Series(np.abs(SV).mean(0), index=names).sort_values(ascending=False)
f, ax = plt.subplots(figsize=(7, 4.5)); imp[:15][::-1].plot.barh(ax=ax, color="#1f77b4"); ax.set_title("Mean |SHAP| (top 15)"); fig_html(f, EX, "shap_importance.png")
import shap
shap.summary_plot(SV, Xs, show=False, max_display=15); fig_html(plt.gcf(), EX, "shap_beeswarm.png", "Colour = feature value; x = effect on fraud log-odds.")
top3 = list(imp.index[:3]); f, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, c in zip(axs, top3): ax.scatter(Xs[c], SV[:, names.index(c)], s=6, alpha=.5); ax.set(xlabel=c, ylabel=f"SHAP({c})", title="Dependence")
fig_html(f, EX, "shap_dependence_top3.png")

# 4 Local explanations --------------------------------------------------------
html.append("<h2>4. Local explanations: SHAP vs LIME</h2>")
proba = model.predict_proba(Xs)[:, 1]; lime_ex = build_lime(bg)
idx = list(np.argsort(-proba)[:a.n_local]) + [int(np.argsort(proba)[len(proba) // 2])]
for i in idx:
    e = explain(lime_ex, model, Xs.iloc[i], num_features=10); lw = e.as_list(label=1)
    s = pd.Series(SV[i], index=names).sort_values(key=abs, ascending=False)[:10]
    f, axs = plt.subplots(1, 2, figsize=(12, 3.8)); hbar(axs[0], list(s.index), list(s.values), "SHAP (log-odds)")
    hbar(axs[1], [x for x, _ in lw], [w for _, w in lw], f"LIME (local R²={e.score:.2f})")
    fig_html(f, EX, f"local_sample_{i}.png", f"Sample {i}: P(fraud)={proba[i]:.1%}, decision={'FLAG' if proba[i] >= thr else 'ALLOW'}, actual={'fraud' if ys[i] else 'legit'}")

# 5 XAI evaluation ------------------------------------------------------------
html.append("<h2>5. Explainability evaluation</h2><h3>Consistency</h3>")
cons = pd.DataFrame({"SHAP across seeds": xai["shap_seed_stability"], "SHAP input perturbation": xai["shap_perturbation_stability"],
                     "LIME across seeds": xai["lime_seed_stability"]}).T[["spearman_mean", "topk_overlap_mean"]]; table(cons)
b = meta["best_params"]
if b.get("subsample", 1) == 1 and b.get("colsample_bytree", 1) == 1:
    html.append("<p><i>Note: subsample = colsample = 1.0, so different seeds yield identical models; SHAP seed stability is trivially 1.</i></p>")
html.append("<h3>Faithfulness (mean |ΔP(fraud)| after ablation)</h3>")
rows = {}
for k in ("k=1", "k=3"):
    for m, d in (("SHAP", xai["shap_ablation_faithfulness"][k]), ("LIME", xai["lime_fidelity_and_deletion"][k])):
        rows[f"{m} {k}"] = {s: d[s] for s in ("top", "random", "least")}
fa = pd.DataFrame(rows).T; table(fa, "{:.4f}"); fa.T.plot.bar(figsize=(8, 3.6), title="Ablation effect"); fig_html(plt.gcf(), EX, "faithfulness.png",
    "Faithful explanations: top > random > least.")
table(pd.DataFrame({"value": {"LIME mean local R²": xai["lime_fidelity_and_deletion"]["local_r2_mean"],
                              "LIME weight variance across seeds": xai["lime_seed_stability"]["mean_weight_variance"],
                              "SHAP additivity max abs error": xai["shap_additivity"]["max_abs_error"]}}), "{:.4g}")
cons.to_csv(EX / "consistency.csv"); fa.to_csv(EX / "faithfulness.csv")

css = "body{font-family:Segoe UI,Arial;max-width:1000px;margin:2rem auto;padding:0 1rem}img{max-width:100%}figure{margin:1rem 0}figcaption{color:#555;font-size:.9em}.t{border-collapse:collapse}.t td,.t th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:left}"
(REP / "report.html").write_text(f"<html><head><meta charset='utf-8'><title>FraudGuard AI report</title><style>{css}</style></head><body>{''.join(html)}</body></html>", encoding="utf-8")
print("report written:", (REP / "report.html").resolve())