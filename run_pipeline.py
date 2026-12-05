"""End-to-end pipeline: raw CSV -> trained model -> evaluation -> SHAP/LIME -> XAI metrics.
Usage:  python run_pipeline.py --n-iter 40            (random search, fast)
        python run_pipeline.py --full-grid            (exhaustive GridSearchCV, slow)
        python run_pipeline.py --no-risk-score        (Risk_Score ablation -> writes to models_no_risk/)
"""
import argparse, json, time
import joblib, numpy as np, pandas as pd

from src import config as C
from src.preprocessing import load_data, data_report, chronological_split, build_preprocessor, split_xy
from src.training import make_xgb, pos_weight, BASELINE, train_with_early_stopping, tune
from src.evaluation import evaluate, choose_threshold
from src.shap_explainability import build_explainer, shap_values, global_importance, save_summary_plots
from src import xai_metrics as XM

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(C.RAW_CSV))
ap.add_argument("--n-iter", type=int, default=40)
ap.add_argument("--full-grid", action="store_true")
ap.add_argument("--no-risk-score", action="store_true")
ap.add_argument("--shap-sample", type=int, default=2000)
ap.add_argument("--lime-n", type=int, default=15)
args = ap.parse_args()
use_risk = not args.no_risk_score
MODELS = C.MODELS if use_risk else C.ROOT / "models_no_risk"
REP = C.REPORTS / ("explainability" if use_risk else "explainability_no_risk")
for d in (MODELS, REP, C.PROCESSED):
    d.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

# 1) data -----------------------------------------------------------------
df = load_data(args.data)
audit = data_report(df); log(f"audit: {audit}")
tr, va, te = chronological_split(df)
Xtr, ytr = split_xy(tr, use_risk); Xva, yva = split_xy(va, use_risk); Xte, yte = split_xy(te, use_risk)
log(f"split train/val/test = {len(tr)}/{len(va)}/{len(te)}; fraud ratios "
    f"{ytr.mean():.3f}/{yva.mean():.3f}/{yte.mean():.3f}")

# 2) baseline + early stopping (preprocessor fit on TRAIN only) -------------
prep = build_preprocessor(use_risk).fit(Xtr)
Ttr, Tva = prep.transform(Xtr), prep.transform(Xva)
base, base_iter = train_with_early_stopping({**BASELINE, "scale_pos_weight": pos_weight(ytr)}, Ttr, ytr, Tva, yva)
base_val = evaluate(yva, base.predict_proba(Tva)[:, 1], 0.5)
log(f"baseline best_iter={base_iter}  val PR-AUC={base_val['pr_auc']:.4f}")

# 3) hyper-parameter tuning on TRAIN (CV, average precision) ----------------
best, cv_ap = tune(Xtr, ytr, use_risk, n_iter=args.n_iter, full_grid=args.full_grid)
log(f"best params {best}  CV AP={cv_ap:.4f}")

# 4) early stopping with best params on validation -> #trees, threshold ------
es_model, best_iter = train_with_early_stopping(best, Ttr, ytr, Tva, yva)
val_proba = es_model.predict_proba(Tva)[:, 1]
threshold = choose_threshold(yva, val_proba, beta=2.0)       # chosen on VALIDATION only
log(f"tuned best_iter={best_iter}  val PR-AUC={evaluate(yva, val_proba)['pr_auc']:.4f}  threshold={threshold:.3f}")

# 5) final refit on TRAIN+VAL (Option B), evaluate ONCE on TEST --------------
Xfull, yfull = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])
final_prep = build_preprocessor(use_risk).fit(Xfull)
Tfull, Tte = final_prep.transform(Xfull), final_prep.transform(Xte)
fparams = {k: v for k, v in best.items() if k not in ("n_estimators", "scale_pos_weight")}
final_n = int((best_iter + 1) * 1.10)                         # ~10% more trees for ~18% more data
model = make_xgb(n_estimators=final_n, scale_pos_weight=pos_weight(yfull) if best.get("scale_pos_weight", 1) != 1 else 1.0, **fparams)
model.fit(Tfull, yfull)
metrics = {"test": evaluate(yte, model.predict_proba(Tte)[:, 1], threshold, curves=True),
           "test_at_0.5": evaluate(yte, model.predict_proba(Tte)[:, 1], 0.5),
           "train": evaluate(yfull, model.predict_proba(Tfull)[:, 1], threshold),
           "validation_from_train_only_model": evaluate(yva, val_proba, threshold),
           "baseline_validation": base_val}
log("TEST metrics: " + str({k: round(v, 4) for k, v in metrics["test"].items() if isinstance(v, float)}))

# 6) persist artifacts -----------------------------------------------------
model.save_model(MODELS / "final_xgboost.json")
joblib.dump(final_prep, MODELS / "preprocessing_pipeline.joblib")
names = list(Tte.columns)
rng = np.random.default_rng(C.RANDOM_STATE)
bg = Tfull.sample(min(5000, len(Tfull)), random_state=C.RANDOM_STATE)
bg.to_csv(MODELS / "lime_background.csv", index=False)
samp_idx = rng.choice(len(Tte), min(args.shap_sample, len(Tte)), replace=False)
Xs = Tte.iloc[samp_idx].reset_index(drop=True)
Xs.to_csv(MODELS / "test_sample.csv", index=False)
np.save(MODELS / "test_sample_y.npy", yte.values[samp_idx])

num, binary, cat, cont = C.columns(use_risk)
meta = {"use_risk_score": use_risk, "threshold": threshold, "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()},
        "final_n_estimators": final_n, "cv_average_precision": cv_ap, "feature_names": names, "audit": audit,
        "split_sizes": [len(tr), len(va), len(te)], "fraud_ratios": [float(ytr.mean()), float(yva.mean()), float(yte.mean())],
        "time_range": {"train_end": str(tr[C.TIME_COL].max()), "test_start": str(te[C.TIME_COL].min())},
        "user_input_cols": {"num": [c for c in cont] + ["Daily_Transaction_Count", "Failed_Transaction_Count_7d"], "bin": ["IP_Address_Flag", "Previous_Fraudulent_Activity"], "cat": cat},
        "cat_options": {c: sorted(map(str, Xfull[c].dropna().unique())) for c in cat},
        "num_stats": {c: {"min": float(Xfull[c].min()), "median": float(Xfull[c].median()), "max": float(Xfull[c].max())}
                      for c in cont + ["Daily_Transaction_Count", "Failed_Transaction_Count_7d"]},
        "metrics": metrics}
json.dump(meta, open(MODELS / "model_metadata.json", "w"), indent=2)

# 7) SHAP (global) ---------------------------------------------------------
explainer = build_explainer(model)
sv = shap_values(explainer, Xs)
np.save(MODELS / "shap_values_sample.npy", sv)
joblib.dump(explainer, MODELS / "shap_explainer.joblib")
save_summary_plots(sv, Xs, REP)
json.dump(global_importance(sv, names), open(REP / "global_shap_importance.json", "w"), indent=2)
log("SHAP done")

# 8) XAI evaluation (consistency + faithfulness) ---------------------------
Xref = Tfull
xai = {"shap_additivity": XM.shap_additivity(model, Xs.iloc[:500])}
xai["shap_seed_stability"] = XM.shap_seed_stability({**fparams}, final_n, Tfull, yfull, Xs.iloc[:500])
xai["shap_perturbation_stability"] = XM.shap_perturbation_stability(model, Xs, cont)
xai["shap_ablation_faithfulness"] = XM.shap_ablation_faithfulness(model, Xs, Xref)
log("SHAP evaluation done")
xai["lime_seed_stability"] = XM.lime_seed_stability(model, bg, Xs, n=args.lime_n)
xai["lime_fidelity_and_deletion"] = XM.lime_fidelity_and_deletion(model, bg, Xs, n=args.lime_n)
json.dump(xai, open(REP / "xai_evaluation.json", "w"), indent=2)
json.dump(xai, open(MODELS / "xai_evaluation.json", "w"), indent=2)
log("LIME evaluation done. Pipeline complete.")
