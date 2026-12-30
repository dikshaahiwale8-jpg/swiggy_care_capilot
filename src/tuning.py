"""Part B task 5: hyperparameter tuning and champion selection.

Run from the project folder: python src/tuning.py
It writes the results into docs/modelling_report.md and saves the models.
"""
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, ParameterGrid,
                                     RandomizedSearchCV, StratifiedKFold)
from xgboost import XGBClassifier

from ensembles import build_models
from train import load_data, split_data

REPORT = Path("docs/modelling_report.md")
HEADING = "## Hyperparameter tuning"
N_ITER = 20


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ratio = (y_train == 0).sum() / (y_train == 1).sum()

    rf_grid = {"n_estimators": [300], "max_depth": [4, 6, 10],
               "min_samples_leaf": [1, 5, 20]}
    xgb_space = {"n_estimators": [50, 100, 200, 400],
                 "max_depth": [2, 3, 4, 6],
                 "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                 "subsample": [0.7, 0.85, 1.0],
                 "colsample_bytree": [0.7, 0.85, 1.0]}

    searches = {
        "Random forest (GridSearchCV)": GridSearchCV(
            RandomForestClassifier(class_weight="balanced", random_state=42),
            rf_grid, scoring="roc_auc", cv=folds, n_jobs=-1),
        "XGBoost (RandomizedSearchCV)": RandomizedSearchCV(
            XGBClassifier(scale_pos_weight=ratio, eval_metric="logloss", random_state=42),
            xgb_space, n_iter=N_ITER, scoring="roc_auc", cv=folds,
            random_state=42, n_jobs=-1),
    }

    lines = [HEADING, "",
             "Scoring metric: ROC AUC. It measures how well refunds are ranked above "
             "non-refunds at every threshold, so it is not inflated by the large "
             "no-refund class. The threshold is chosen separately using cost.", "",
             f"Combinations evaluated: grid search {len(ParameterGrid(rf_grid))}, "
             f"randomized search {N_ITER}.", "",
             "| Model | Best parameters | CV ROC AUC | Precision | Recall | F1 | Test ROC AUC |",
             "|---|---|---|---|---|---|---|"]

    for name, search in searches.items():
        print("Tuning", name, "...")
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        auc = roc_auc_score(y_test, best.predict_proba(X_test)[:, 1])
        lines.append(
            f"| {name} | {search.best_params_} | {search.best_score_:.4f} "
            f"| {precision_score(y_test, pred, zero_division=0):.4f} "
            f"| {recall_score(y_test, pred):.4f} | {f1_score(y_test, pred):.4f} "
            f"| {auc:.4f} |")

    champion = max(searches, key=lambda n: searches[n].best_score_)
    lines += ["", f"**Champion: {champion}**, the tuned model with the higher "
              f"cross-validated ROC AUC ({searches[champion].best_score_:.4f}). "
              "Test scores were not used to choose it."]

    Path("models").mkdir(exist_ok=True)
    baseline = build_models(y_train)["Logistic regression"].fit(X_train, y_train)
    joblib.dump(baseline, "models/model_v1.pkl")
    joblib.dump(searches[champion].best_estimator_, "models/model_v2.pkl")

    section = "\n".join(lines) + "\n"
    print(section)
    text = REPORT.read_text(encoding="utf-8-sig")
    text = text.split(HEADING)[0].rstrip()
    REPORT.write_text(text + "\n\n" + section, encoding="utf-8")
    print("Saved to", REPORT)


if __name__ == "__main__":
    main()