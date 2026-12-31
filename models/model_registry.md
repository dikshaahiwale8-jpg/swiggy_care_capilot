# Model registry

| File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 (0.5) | Date |
|---|---|---|---|---|---|---|
| model_v1.pkl | data/processed/orders_model.csv | LogisticRegression | C=1.0, class_weight=balanced | 0.7976 | 0.3692 | 2026-12-31 |
| model_v2.pkl | data/processed/orders_model.csv | XGBClassifier | n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=0.7, scale_pos_weight=8.357 | 0.7857 | 0.3430 | 2026-12-31 |
