"""Consistency and faithfulness experiments for SHAP and LIME."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import RANDOM_STATE
from .lime_explainability import build_lime, explain
from .shap_explainability import build_explainer, shap_values
from .training import make_xgb


# ---------- small utilities ----------
def _rho(a, b):
    r = spearmanr(a, b).correlation
    return float(0.0 if np.isnan(r) else r)


def _topk(a, k):
    return set(np.argsort(-np.asarray(a))[:k])


def _overlap(a, b, k):
    return len(_topk(a, k) & _topk(b, k)) / k


def _pairs(vectors, k):
    rho, ov = [], []
    for a, b in itertools.combinations(vectors, 2):
        rho.append(_rho(a, b)); ov.append(_overlap(a, b, k))
    return float(np.mean(rho)), float(np.mean(ov))


# ---------- SHAP consistency ----------
def shap_seed_stability(params, n_estimators, Xtr, ytr, Xs, seeds=(1, 2, 3, 4, 5), k=10):
    """Exp 1 + 3: retrain with different seeds (same data/hyper-params), compare global rankings.
    NB: seeds only change the model if subsample/colsample < 1."""
    imps = []
    for s in seeds:
        m = make_xgb(random_state=s, n_estimators=n_estimators, **{p: v for p, v in params.items() if p != "n_estimators"})
        m.fit(Xtr, ytr)
        imps.append(np.abs(shap_values(build_explainer(m), Xs)).mean(0))
    rho, ov = _pairs(imps, k)
    return {"spearman_mean": rho, "topk_overlap_mean": ov, "k": k, "n_models": len(seeds),
            "importance_std_per_feature": np.std(imps, axis=0).tolist()}


def shap_perturbation_stability(model, Xs, continuous, noise=0.02, k=10, n=200, seed=RANDOM_STATE):
    """Exp 2: add small Gaussian noise (2% of std) to continuous features, re-explain."""
    rng = np.random.default_rng(seed)
    Xs = Xs.iloc[:n].copy()
    Xp = Xs.copy()
    for c in continuous:
        Xp[c] = Xp[c] + rng.normal(0, noise * Xs[c].std(ddof=0) + 1e-12, len(Xp))
    ex = build_explainer(model)
    a, b = shap_values(ex, Xs), shap_values(ex, Xp)
    rhos = [_rho(np.abs(a[i]), np.abs(b[i])) for i in range(len(Xs))]
    ovs = [_overlap(np.abs(a[i]), np.abs(b[i]), k) for i in range(len(Xs))]
    dp = np.abs(model.predict_proba(Xs)[:, 1] - model.predict_proba(Xp)[:, 1])
    return {"spearman_mean": float(np.mean(rhos)), "topk_overlap_mean": float(np.mean(ovs)),
            "mean_abs_prob_change": float(dp.mean()), "noise_level": noise, "n": len(Xs)}


# ---------- LIME consistency ----------
def lime_seed_stability(model, Xbg, Xs, seeds=(42, 100, 202), n=15, k=5, num_samples=3000):
    names = list(Xbg.columns)
    explainers = [build_lime(Xbg, seed=s) for s in seeds]
    rhos, ovs, wvar = [], [], []
    for i in range(min(n, len(Xs))):
        vecs = []
        for s, ex in zip(seeds, explainers):
            ex.random_state = np.random.RandomState(s)
            e = explain(ex, model, Xs.iloc[i], num_features=len(names), num_samples=num_samples)
            w = np.zeros(len(names))
            for j, v in e.as_map()[1]:
                w[j] = v
            vecs.append(w)
        r, o = _pairs([np.abs(v) for v in vecs], k)
        rhos.append(r); ovs.append(o); wvar.append(float(np.var(vecs, axis=0).mean()))
    return {"spearman_mean": float(np.mean(rhos)), "topk_overlap_mean": float(np.mean(ovs)),
            "mean_weight_variance": float(np.mean(wvar)), "seeds": list(seeds), "k": k, "n": len(rhos)}


# ---------- faithfulness ----------
def _ablate(X, cols_per_row, ref):
    Xa = X.copy()
    for i, cols in enumerate(cols_per_row):
        for c in cols:
            Xa.iat[i, c] = ref.iloc[c]
    return Xa


def shap_ablation_faithfulness(model, Xs, Xref, ks=(1, 3), n=300, seed=RANDOM_STATE):
    """Replace top-k SHAP features by a reference value (training median) and compare the drop
    in P(fraud) against ablating the least-important / random features."""
    rng = np.random.default_rng(seed)
    Xs = Xs.iloc[:n]
    ref = Xref.median()
    sv = shap_values(build_explainer(model), Xs)
    p0 = model.predict_proba(Xs)[:, 1]
    res = {}
    for k in ks:
        order = np.argsort(-np.abs(sv), axis=1)
        sets = {"top": [r[:k] for r in order], "least": [r[-k:] for r in order],
                "random": [rng.choice(Xs.shape[1], k, replace=False) for _ in range(len(Xs))]}
        res[f"k={k}"] = {name: float(np.abs(p0 - model.predict_proba(_ablate(Xs, s, ref))[:, 1]).mean())
                         for name, s in sets.items()}
    return res


def shap_additivity(model, Xs):
    ex = build_explainer(model)
    sv = shap_values(ex, Xs)
    base = float(np.ravel(ex.expected_value)[0])
    margin = model.predict(Xs, output_margin=True)
    return {"max_abs_error": float(np.abs(base + sv.sum(1) - margin).max()), "base_value_logodds": base}


def lime_fidelity_and_deletion(model, Xbg, Xs, ks=(1, 3), n=15, num_samples=3000, seed=RANDOM_STATE):
    names = list(Xbg.columns)
    ex = build_lime(Xbg, seed=seed)
    ref = Xbg.median()
    rng = np.random.default_rng(seed)
    scores, rows = [], []
    for i in range(min(n, len(Xs))):
        e = explain(ex, model, Xs.iloc[i], num_features=len(names), num_samples=num_samples)
        w = np.zeros(len(names))
        for j, v in e.as_map()[1]:
            w[j] = v
        scores.append(float(e.score))
        rows.append(w)
    Xn, W = Xs.iloc[:len(rows)], np.array(rows)
    p0 = model.predict_proba(Xn)[:, 1]
    res = {"local_r2_mean": float(np.mean(scores)), "local_r2_min": float(np.min(scores)), "n": len(rows)}
    for k in ks:
        order = np.argsort(-np.abs(W), axis=1)
        sets = {"top": [r[:k] for r in order], "least": [r[-k:] for r in order],
                "random": [rng.choice(len(names), k, replace=False) for _ in range(len(Xn))]}
        res[f"k={k}"] = {nm: float(np.abs(p0 - model.predict_proba(_ablate(Xn, s, ref))[:, 1]).mean())
                         for nm, s in sets.items()}
    return res
