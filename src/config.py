"""Central configuration: paths, column groups, constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "transactions.csv"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

TARGET = "Fraud_Label"
TIME_COL = "Timestamp"
DROP_COLS = ["Transaction_ID", "User_ID"]
RANDOM_STATE = 42

CAT = ["Transaction_Type", "Device_Type", "Location", "Merchant_Category",
       "Card_Type", "Authentication_Method"]
BIN = ["IP_Address_Flag", "Previous_Fraudulent_Activity", "Is_Weekend"]
NUM = ["Transaction_Amount", "Account_Balance", "Daily_Transaction_Count",
       "Avg_Transaction_Amount_7d", "Failed_Transaction_Count_7d", "Card_Age",
       "Transaction_Distance", "Risk_Score",
       # engineered from Timestamp
       "Transaction_Hour", "Transaction_Day", "Transaction_Month",
       "Transaction_Weekday", "Is_Night", "Is_Business_Hours"]
# continuous features used for the perturbation-stability experiment
CONTINUOUS = ["Transaction_Amount", "Account_Balance", "Avg_Transaction_Amount_7d",
              "Card_Age", "Transaction_Distance", "Risk_Score"]


def columns(use_risk_score: bool = True):
    """Return (num, bin, cat, continuous) lists, optionally without Risk_Score (ablation)."""
    num = [c for c in NUM if use_risk_score or c != "Risk_Score"]
    cont = [c for c in CONTINUOUS if use_risk_score or c != "Risk_Score"]
    return num, BIN, CAT, cont
