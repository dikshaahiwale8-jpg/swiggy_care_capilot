"""Part B tasks 7, 8 and 9: interpretation, fairness check and model registry.

Run from the project folder: python src/finish_b.py
"""
import warnings
from datetime import date
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from predict import RISK_THRESHOLD, load_model
from train import load_data, split_data

warnings.filterwarnings("ignore")

REPORT = Path("docs/modelling_report.md")
HEADING = "## Regularization and interpretation"
MAX_GAP = 0.10


def regularization(X_train, y_train):
    Z = StandardScaler().fit_transform(X_train)
    lines = ["Both models use C=1.0, class_weight='balanced' and the liblinear solver.", "",
             "| Penalty | Coefficients exactly zero |", "|---|---|"]
    removed = []
    for penalty in ["l2", "l1"]:
        model = LogisticRegression(penalty=penalty, C=1.0, solver="liblinear",
                                   class_weight="balanced", random_state=42).fit(Z, y_train)
        zero = [c for c, w in zip(X_train.columns, model.coef_[0]) if w == 0]
        lines.append(f"| {penalty.upper()} | {len(zero)} |")
        if penalty == "l1":
            removed = zero
    return lines + ["", "Features removed by L1: " + (", ".join(removed) or "none") + "."]


def importance(X_train, X_test, y_train, y_test):
    forest = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=1,
                                    class_weight="balanced", oob_score=True, random_state=42)
    forest.fit(X_train, y_train)
    top = pd.Series(forest.feature_importances_, index=X_train.columns).nlargest(10)
    perm = permutation_importance(forest, X_test, y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=42)
    lines = ["", f"Random forest (tuned settings) out-of-bag score (accuracy): {forest.oob_score_:.4f}", "",
             "| Feature | Impurity importance | Permutation importance (ROC AUC drop) | Std |",
             "|---|---|---|---|"]
    weak = []
    for name, value in top.items():
        i = X_train.columns.get_loc(name)
        mean, std = perm.importances_mean[i], perm.importances_std[i]
        lines.append(f"| {name} | {value:.4f} | {mean:.4f} | {std:.4f} |")
        if mean <= max(0.001, 2 * std):
            weak.append(name)
    lines += ["", "Features with no clear signal (permutation drop not above 0.001 and "
              "twice its std): " + (", ".join(weak) or "none") + "."]
    return lines


def fairness(X_test, y_test):
    pred = pd.Series((load_model("v2").predict_proba(X_test)[:, 1] >= RISK_THRESHOLD).astype(int),
                     index=X_test.index)
    lines = ["", "## Fairness check", "", f"Champion model at threshold {RISK_THRESHOLD}, test set.", "",
             "| Group | Sample size | Positives | Predicted risky share | Recall | Precision |",
             "|---|---|---|---|---|---|"]
    results = []
    for group in ["Metro", "Tier-2"]:
        mask = X_test[f"city_tier_{group}"] == 1
        y, p = y_test[mask], pred[mask]
        values = (p.mean(), recall_score(y, p, zero_division=0),
                  precision_score(y, p, zero_division=0))
        results.append(values)
        lines.append(f"| {group} | {mask.sum()} | {y.sum()} | {values[0]:.4f} | "
                     f"{values[1]:.4f} | {values[2]:.4f} |")
    lines += ["", "| Measure | Absolute gap | Verdict |", "|---|---|---|"]
    names = ["Predicted risky share (demographic parity)", "Recall (equalized odds)",
             "Precision (equalized odds)"]
    for name, a, b in zip(names, *results):
        gap = abs(a - b)
        verdict = "acceptable" if gap <= MAX_GAP else "not acceptable"
        lines.append(f"| {name} | {gap:.4f} | {verdict} |")
    lines += ["", f"Rule used: a gap of up to {MAX_GAP:.2f} is acceptable. The Tier-2 group has few "
              "positive orders, so these gaps are indicative only.",
              "Mitigation to try if a gap is not acceptable: choose a separate threshold for each "
              "city tier using training-set cross-validation, then check the gaps again."]
    return lines


def registry(X_test, y_test):
    lines = ["# Model registry", "",
             "| File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 (0.5) | Date |",
             "|---|---|---|---|---|---|---|"]
    for version in ["v1", "v2"]:
        model = load_model(version)
        final = model.steps[-1][1] if hasattr(model, "steps") else model
        keys = ["C", "class_weight", "n_estimators", "max_depth", "learning_rate",
                "subsample", "colsample_bytree", "min_samples_leaf", "scale_pos_weight"]
        params = final.get_params()
        shown = ", ".join(f"{k}={round(params[k], 3) if isinstance(params[k], float) else params[k]}"
                          for k in keys if params.get(k) is not None)
        proba = model.predict_proba(X_test)[:, 1]
        lines.append(f"| model_{version}.pkl | data/processed/orders_model.csv | {type(final).__name__} "
                     f"| {shown} | {roc_auc_score(y_test, proba):.4f} "
                     f"| {f1_score(y_test, model.predict(X_test)):.4f} | {date.today()} |")
    Path("models/model_registry.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    lines = [HEADING, ""] + regularization(X_train, y_train)
    lines += importance(X_train, X_test, y_train, y_test)
    lines += fairness(X_test, y_test)
    section = "\n".join(lines) + "\n"
    print(section)
    text = REPORT.read_text(encoding="utf-8-sig").split(HEADING)[0].rstrip()
    REPORT.write_text(text + "\n\n" + section, encoding="utf-8")
    print("\n".join(registry(X_test, y_test)))


if __name__ == "__main__":
    main()