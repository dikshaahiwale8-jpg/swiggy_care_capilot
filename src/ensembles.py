"""Part B task 4: random forest, XGBoost and cross-validation.

Run from the project folder: python src/ensembles.py
It prints the results and writes them into docs/modelling_report.md.
"""
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from train import load_data, split_data

REPORT = Path("docs/modelling_report.md")
HEADING = "## Ensembles and cross-validation"


def build_models(y_train):
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
        "Random forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", oob_score=True, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200, scale_pos_weight=ratio, eval_metric="logloss", random_state=42),
    }


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lines = [HEADING, "",
             "| Model | Precision | Recall | F1 | Test ROC AUC | CV ROC AUC mean | CV std |",
             "|---|---|---|---|---|---|---|"]
    gaps = ["", "| Model | Train ROC AUC | CV ROC AUC | Gap |", "|---|---|---|---|"]
    notes = [""]

    for name, model in build_models(y_train).items():
        cv = cross_validate(model, X_train, y_train, cv=folds, scoring="roc_auc")
        cv_mean, cv_std = cv["test_score"].mean(), cv["test_score"].std()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        gap = train_auc - cv_mean

        lines.append(
            f"| {name} | {precision_score(y_test, pred, zero_division=0):.4f} "
            f"| {recall_score(y_test, pred):.4f} | {f1_score(y_test, pred):.4f} "
            f"| {test_auc:.4f} | {cv_mean:.4f} | {cv_std:.4f} |")
        gaps.append(f"| {name} | {train_auc:.4f} | {cv_mean:.4f} | {gap:.4f} |")
        verdict = "suggests overfitting" if gap > 0.05 else "does not suggest serious overfitting"
        notes.append(f"- {name}: the train-to-CV gap of {gap:.4f} {verdict} "
                     "(rule used: gap above 0.05).")

    section = "\n".join(lines + gaps + notes) + "\n"
    print(section)

    # Replace this section if the script is run again.
    text = REPORT.read_text(encoding="utf-8-sig")
    text = text.split(HEADING)[0].rstrip()
    REPORT.write_text(text + "\n\n" + section, encoding="utf-8")
    print("Saved to", REPORT)


if __name__ == "__main__":
    main()