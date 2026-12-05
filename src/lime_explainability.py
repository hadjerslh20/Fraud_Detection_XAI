"""LIME helpers. LIME is model-agnostic: it only needs predict_proba."""
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer


def build_lime(X_bg: pd.DataFrame, seed: int = 42) -> LimeTabularExplainer:
    names = list(X_bg.columns)
    # one-hot / binary columns are treated as categorical so LIME resamples them as 0/1
    cat_idx = [i for i, c in enumerate(names) if set(np.unique(X_bg[c])) <= {0, 1, 0.0, 1.0}]
    return LimeTabularExplainer(X_bg.values, feature_names=names, class_names=["Legitimate", "Fraud"],
                                categorical_features=cat_idx, mode="classification",
                                discretize_continuous=True, random_state=seed)


def predict_fn_for(model, names):
    return lambda a: model.predict_proba(pd.DataFrame(a, columns=names))


def explain(lime_exp, model, x_row: pd.Series, num_features=10, num_samples=5000):
    """Return the lime Explanation for one transformed row."""
    return lime_exp.explain_instance(x_row.values.astype(float), predict_fn_for(model, list(x_row.index)),
                                     num_features=num_features, num_samples=num_samples, labels=(1,))
