"""Loading, chronological splitting and the leakage-safe preprocessing pipeline."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import TARGET, TIME_COL, DROP_COLS, columns
from .feature_engineering import engineer_features


def load_data(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = engineer_features(df, TIME_COL)
    return df


def data_report(df: pd.DataFrame) -> dict:
    """Quick audit: missing values, duplicates, class balance."""
    return {
        "n_rows": int(len(df)),
        "n_missing_total": int(df.isna().sum().sum()),
        "missing_by_col": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "n_duplicates": int(df.duplicated().sum()),
        "fraud_ratio": float(df[TARGET].mean()),
    }


def chronological_split(df: pd.DataFrame, train=0.70, val=0.15):
    """Oldest 70% -> train, next 15% -> validation, latest 15% -> test."""
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    n = len(df)
    i1, i2 = int(n * train), int(n * (train + val))
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def build_preprocessor(use_risk_score: bool = True) -> ColumnTransformer:
    """Imputation + one-hot encoding. Fit on TRAIN ONLY (or inside CV folds via Pipeline).
    No scaling: tree models are scale-invariant."""
    num, binary, cat, _ = columns(use_risk_score)
    pre = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), num),
         ("bin", SimpleImputer(strategy="most_frequent"), binary),
         ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                           ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)],
        verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre


def split_xy(df: pd.DataFrame, use_risk_score: bool = True):
    num, binary, cat, _ = columns(use_risk_score)
    return df[num + binary + cat], df[TARGET].astype(int)
