"""Part A: feature engineering. No scaling here."""
import pandas as pd

BINS = [0, 2, 5, 8, float("inf")]
LABELS = ["near", "medium", "far", "very_far"]
MEMBERSHIP = {"Basic": 0, "Silver": 1, "Gold": 2}
CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}

def build_features(df):
    out = df.copy()
    date = pd.to_datetime(out["order_date"])
    out["order_month"] = date.dt.month
    out["order_dayofweek"] = date.dt.dayofweek
    out["is_weekend"] = (date.dt.dayofweek >= 5).astype(int)
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]
    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=BINS, labels=LABELS, include_lowest=True)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP)
    # fixed category lists, so a single order gets the same columns as the full table
    for col, values in CATEGORIES.items():
        for value in values:
            out[f"{col}_{value}"] = (out[col] == value).astype(int)
    return out
