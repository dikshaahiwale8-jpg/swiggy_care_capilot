"""Part B task 1: customer segments with K-Means.

Run from the project folder: python src/segments.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
# Change this after reading the K table, then run the file again.
BEST_K = 3


def customer_table(orders):
    """One row per customer."""
    return orders.groupby("customer_id", as_index=False)[COLS].mean()


def main():
    orders = pd.read_csv("data/processed/orders_features.csv")
    customers = customer_table(orders)
    print("Customers:", len(customers))

    scaler = StandardScaler()
    X = scaler.fit_transform(customers[COLS])

    print("\n| K | inertia | silhouette |\n|---|---|---|")
    for k in range(2, 7):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(X)
        print(f"| {k} | {model.inertia_:.2f} | {silhouette_score(X, labels):.4f} |")

    kmeans = KMeans(n_clusters=BEST_K, n_init=10, random_state=42)
    customers["segment"] = kmeans.fit_predict(X)

    mapping = customers[["customer_id", "segment"]]
    joined = orders.merge(mapping, on="customer_id", how="left")

    profile = customers.groupby("segment")[COLS].mean()
    profile.insert(0, "customers", customers.groupby("segment").size())
    profile["refund_rate_pct"] = joined.groupby("segment")["refund_requested"].mean() * 100
    print(f"\nProfile for K={BEST_K}")
    print(profile.round(2).to_string())

    Path("models").mkdir(exist_ok=True)
    joined.to_csv("data/processed/orders_model.csv", index=False)
    mapping.to_csv("data/processed/customer_segments.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "columns": COLS},
                "models/segmenter.pkl")


if __name__ == "__main__":
    main()