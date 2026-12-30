"""Load saved models, score orders, and choose the risk threshold (Part B task 6).

Run from the project folder: python src/predict.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

try:
    from src.features import build_features
except ImportError:
    from features import build_features

# Cheapest threshold in the cost table in docs/modelling_report.md
RISK_THRESHOLD = 0.4

FP_COST = 15    # INR: proactive check on an order that is not refunded
FN_COST = 120   # INR: refund that was not prevented
REPORT = Path("docs/modelling_report.md")
HEADING = "## Decision threshold"
SEGMENTS = "data/processed/customer_segments.csv"


def load_model(version="v2"):
    return joblib.load(f"models/model_{version}.pkl")


def _probabilities(orders, model):
    """Turn cleaned orders into model features and return refund probabilities."""
    data = build_features(orders.drop(columns=["refund_requested"], errors="ignore"))
    lookup = pd.read_csv(SEGMENTS).set_index("customer_id")["segment"].to_dict()
    data["segment"] = data["customer_id"].map(lookup).fillna(-1).astype(int)
    data["distance_band"] = data["distance_band"].astype(str)
    X = pd.get_dummies(data, columns=["segment", "distance_band"], dtype=int)
    X = X.reindex(columns=model.feature_names_in_, fill_value=0).astype(float)
    return model.predict_proba(X)[:, 1]


def predict_one(order_dict, version="v2"):
    return float(_probabilities(pd.DataFrame([order_dict]), load_model(version))[0])


def predict_batch(input_csv, output_csv, version="v2"):
    orders = pd.read_csv(input_csv)
    result = pd.DataFrame({"order_id": orders["order_id"]})
    result["probability"] = _probabilities(orders, load_model(version))
    result["is_risky"] = result["probability"] >= RISK_THRESHOLD
    result.to_csv(output_csv, index=False)
    return result


def main():
    try:
        from src.train import load_data, split_data
    except ImportError:
        from train import load_data, split_data

    X, y = load_data()
    _, X_test, _, y_test = split_data(X, y)
    proba = load_model("v2").predict_proba(X_test)[:, 1]

    lines = [HEADING, "",
             f"Cost model: false positive INR {FP_COST}, false negative INR {FN_COST}.", "",
             "| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |",
             "|---|---|---|---|---|---|---|---|---|"]
    costs = {}
    for t in [0.2, 0.3, 0.4, 0.5]:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        costs[t] = fp * FP_COST + fn * FN_COST
        lines.append(
            f"| {t} | {tn} | {fp} | {fn} | {tp} "
            f"| {precision_score(y_test, pred, zero_division=0):.4f} "
            f"| {recall_score(y_test, pred):.4f} | {f1_score(y_test, pred):.4f} | {costs[t]} |")
    best = min(costs, key=costs.get)
    lines += ["", f"**Cheapest threshold: {best}** (total test cost INR {costs[best]}). "
              "Limitation: this choice was made on the test set, so the reported cost "
              "is likely to be optimistic."]

    section = "\n".join(lines) + "\n"
    print(section)
    text = REPORT.read_text(encoding="utf-8-sig")
    text = text.split(HEADING)[0].rstrip()
    REPORT.write_text(text + "\n\n" + section, encoding="utf-8")
    if best != RISK_THRESHOLD:
        print(f"ACTION: change the line to RISK_THRESHOLD = {best}, save, and run again.")


if __name__ == "__main__":
    main()
