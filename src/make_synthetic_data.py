"""Generate a synthetic dataset with the same schema, ONLY to smoke-test the pipeline."""
import numpy as np, pandas as pd
from .config import RAW_CSV

def make(n=50001, seed=0):
    r = np.random.default_rng(seed)
    ts = pd.date_range("2023-01-01", periods=n, freq="10min") + pd.to_timedelta(r.integers(0, 600, n), unit="s")
    df = pd.DataFrame({
        "Transaction_ID": [f"T{i}" for i in range(n)], "User_ID": r.integers(1000, 9000, n),
        "Transaction_Amount": r.gamma(2, 50, n), "Transaction_Type": r.choice(["POS", "Online", "ATM", "Bank Transfer"], n),
        "Timestamp": ts, "Account_Balance": r.normal(50000, 20000, n).clip(0),
        "Device_Type": r.choice(["Mobile", "Laptop", "Tablet", "Unknown"], n),
        "Location": r.choice(["New York", "London", "Mumbai", "Tokyo", "Sydney"], n),
        "Merchant_Category": r.choice(["Travel", "Clothing", "Electronics", "Groceries", "Restaurants"], n),
        "IP_Address_Flag": r.binomial(1, .05, n), "Previous_Fraudulent_Activity": r.binomial(1, .08, n),
        "Daily_Transaction_Count": r.poisson(5, n), "Avg_Transaction_Amount_7d": r.gamma(2, 50, n),
        "Failed_Transaction_Count_7d": r.poisson(1, n), "Card_Type": r.choice(["Visa", "Mastercard", "Amex"], n),
        "Card_Age": r.integers(1, 300, n), "Transaction_Distance": r.gamma(2, 400, n),
        "Authentication_Method": r.choice(["PIN", "Password", "Biometric", "OTP"], n),
        "Risk_Score": r.beta(2, 5, n), "Is_Weekend": (ts.weekday >= 5).astype(int)})
    z = (-4.2 + 1.8 * df.Previous_Fraudulent_Activity + 1.2 * df.IP_Address_Flag + 0.6 * df.Failed_Transaction_Count_7d
         + 0.004 * df.Transaction_Amount + 2.5 * df.Risk_Score + 0.0008 * df.Transaction_Distance
         + 0.5 * (df.Authentication_Method == "Password"))
    df["Fraud_Label"] = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df

if __name__ == "__main__":
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    d = make(); d.to_csv(RAW_CSV, index=False); print("saved", RAW_CSV, d.Fraud_Label.mean())
