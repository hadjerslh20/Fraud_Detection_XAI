"""SHAP helpers (TreeExplainer, explains the raw log-odds margin of XGBoost)."""
import numpy as np
import shap


def build_explainer(model):
    return shap.TreeExplainer(model)


def shap_values(explainer, X) -> np.ndarray:
    sv = explainer.shap_values(X)
    if isinstance(sv, list):          # older shap versions for multiclass-style output
        sv = sv[-1]
    sv = np.asarray(sv)
    assert sv.ndim == 2, f"unexpected SHAP shape {sv.shape}"
    return sv


def global_importance(sv: np.ndarray, names) -> dict:
    imp = np.abs(sv).mean(0)
    order = np.argsort(-imp)
    return {names[i]: float(imp[i]) for i in order}


def save_summary_plots(sv, X, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for kind, fn in [("bar", "shap_bar.png"), ("dot", "shap_beeswarm.png")]:
        shap.summary_plot(sv, X, plot_type=kind, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(outdir / fn, dpi=150, bbox_inches="tight")
        plt.close()
