# FraudGuard AI — Explainable Fraud Detection (XGBoost + SHAP + LIME)

## Quick start
```bash
pip install -r requirements.txt
# 1. put your CSV at data/raw/transactions.csv  (columns as in your dataset incl. Timestamp, Fraud_Label)
python run_pipeline.py --n-iter 40        # train, tune, evaluate, SHAP, LIME, XAI metrics (~10-40 min)
streamlit run dashboard/app.py            # dashboard
```
Smoke-test without your data: `python -m src.make_synthetic_data` (synthetic, schema-only; delete afterwards).

## Pipeline (run_pipeline.py)
1. Audit + feature engineering (Timestamp -> hour/day/month/weekday/night/business hours); drop Transaction_ID, User_ID.
2. **Chronological 70/15/15 split** (sorted by Timestamp).
3. Baseline XGBoost, early stopping (50 rounds) on validation. Preprocessor fit on **train only**.
4. **RandomizedSearchCV** (default, 40 iters) or `--full-grid` GridSearchCV; StratifiedKFold(5), scoring = average precision.
   Encoder sits inside the sklearn Pipeline -> re-fit per fold (no leakage). No eval_set inside CV.
5. Re-run early stopping with the best params on validation -> number of trees, and the **decision threshold (F2 on validation)**.
6. **Final refit on train+val** (trees x1.10), evaluated **once** on the untouched test set.
7. SHAP (global + local), LIME (local), then XAI evaluation (below). Everything is saved to `models/` and `reports/`.

## XAI evaluation
| Property | SHAP | LIME |
|---|---|---|
| Consistency | seeds (retrained models), 2% input perturbation, top-k overlap, Spearman | 3 seeds on same instance, Spearman, top-k, weight variance |
| Faithfulness | ablate top / random / least-important features -> change in P(fraud); additivity check | local weighted R², same ablation test |

Caveats: seeds only change the model if `subsample`/`colsample_bytree` < 1. Ablating to the training median can create
unrealistic transactions, so compare *relative* drops (top vs random vs least), not absolute ones.

## Risk_Score ablation (leakage check)
```bash
python run_pipeline.py --no-risk-score     # writes models_no_risk/ and reports/explainability_no_risk/
```
Compare test PR-AUC and SHAP rankings. A big drop means the model leans on a pre-computed score: find out how it was generated.

## Things to verify on your real data
- Provenance of `Risk_Score` (computed with the label or post-transaction info = leakage).
- Whether Timestamp spans a meaningful period; if not, switch `chronological_split` to a stratified random split.
- Users appearing in several partitions (realistic for "future transactions"; run a GroupShuffleSplit on User_ID if you want to generalise to new users).
- Rolling features (Avg_Transaction_Amount_7d, ...) must only use past information.
