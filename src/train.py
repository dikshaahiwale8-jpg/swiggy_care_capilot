"""Part B tasks 2 and 3: split, baseline and logistic regression.

Run from the project folder: python src/train.py
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "refund_requested"


def load_data(path="data/processed/orders_model.csv"):
    df = pd.read_csv(path)
    y = df[TARGET]
    X = df.drop(columns=[TARGET, "order_id", "customer_id", "order_date"])
    X = pd.get_dummies(X, columns=["segment", "distance_band"], dtype=int)
    # Text columns are already encoded by the Part A features, so drop them.
    X = X.select_dtypes(include=["number", "bool"]).astype(float)
    return X, y


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Number of features:", X.shape[1])
    print("\n| Part | No refund | Refund | Refund rate % |\n|---|---|---|---|")
    for name, part in [("Train", y_train), ("Test", y_test)]:
        print(f"| {name} | {(part == 0).sum()} | {(part == 1).sum()} | {part.mean() * 100:.3f} |")

    print(f"\nAlways 'no refund' accuracy: {accuracy_score(y_test, [0] * len(y_test)):.4f}")

    # The scaler is inside the pipeline, so it is fitted on training data only.
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=2000,
                                             random_state=42))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print("\nLogistic regression (class_weight='balanced')")
    print("| | Predicted no refund | Predicted refund |\n|---|---|---|")
    print(f"| Actual no refund | {tn} | {fp} |")
    print(f"| Actual refund | {fn} | {tp} |")
    print(f"\nPrecision: {precision_score(y_test, pred):.4f}")
    print(f"Recall:    {recall_score(y_test, pred):.4f}")
    print(f"F1:        {f1_score(y_test, pred):.4f}")
    print(f"ROC AUC:   {roc_auc_score(y_test, proba):.4f}")


if __name__ == "__main__":
    main()