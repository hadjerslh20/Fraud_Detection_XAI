"""Timestamp-derived features. Works for a full DataFrame or a single row."""
import pandas as pd


def engineer_features(df: pd.DataFrame, time_col: str = "Timestamp") -> pd.DataFrame:
    df = df.copy()
    ts = pd.to_datetime(df[time_col])
    df["Transaction_Hour"] = ts.dt.hour
    df["Transaction_Day"] = ts.dt.day
    df["Transaction_Month"] = ts.dt.month
    df["Transaction_Weekday"] = ts.dt.weekday
    df["Is_Night"] = ((ts.dt.hour >= 22) | (ts.dt.hour < 6)).astype(int)
    df["Is_Business_Hours"] = ((ts.dt.hour.between(9, 17)) & (ts.dt.weekday < 5)).astype(int)
    if "Is_Weekend" not in df.columns:           # derive if absent (e.g. dashboard form)
        df["Is_Weekend"] = (ts.dt.weekday >= 5).astype(int)
    return df
