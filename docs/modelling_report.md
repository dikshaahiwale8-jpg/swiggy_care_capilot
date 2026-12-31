# Modelling report

## Customer segments

K-Means on standardised orders_last_90d, avg_order_value_inr and customer_tenure_days (1,048 customers, random_state=42).

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

**Chosen K = 3.** Inertia falls sharply from K=2 to K=3 and only slowly afterwards. The silhouette score is also highest at K=3 (0.7000).

## Segment profiles

| Segment | Name | Customers | Orders (90 days) | Avg value (INR) | Tenure (days) | Refund rate (%) |
|---|---|---|---|---|---|---|
| 0 | New occasional users | 366 | 2.22 | 325.95 | 60.99 | 11.41 |
| 1 | Loyal frequent users | 412 | 14.00 | 278.58 | 704.57 | 9.90 |
| 2 | High-value spenders | 270 | 5.12 | 740.00 | 510.99 | 12.78 |

## Train/test split

80/20 split, stratified on refund_requested, random_state=42. 40 features.

| Part | No refund | Refund | Refund rate (%) |
|---|---|---|---|
| Train | 2858 | 342 | 10.688 |
| Test | 715 | 85 | 10.625 |

## Baselines

Always predicting "no refund" gives 0.8938 test accuracy. Accuracy is a poor measure here because only about 11% of orders are refunded. This baseline scores high while catching no refunds at all.

### Logistic regression (standardised features, class_weight="balanced")

| | Predicted no refund | Predicted refund |
|---|---|---|
| Actual no refund | 535 | 180 |
| Actual refund | 25 | 60 |

| Precision | Recall | F1 | ROC AUC |
|---|---|---|---|
| 0.2500 | 0.7059 | 0.3692 | 0.7976 |

## Ensembles and cross-validation

| Model | Precision | Recall | F1 | Test ROC AUC | CV ROC AUC mean | CV std |
|---|---|---|---|---|---|---|
| Logistic regression | 0.2500 | 0.7059 | 0.3692 | 0.7976 | 0.7634 | 0.0294 |
| Random forest | 0.5676 | 0.2471 | 0.3443 | 0.7501 | 0.7443 | 0.0181 |
| XGBoost | 0.4651 | 0.2353 | 0.3125 | 0.7149 | 0.7032 | 0.0184 |

| Model | Train ROC AUC | CV ROC AUC | Gap |
|---|---|---|---|
| Logistic regression | 0.7928 | 0.7634 | 0.0294 |
| Random forest | 1.0000 | 0.7443 | 0.2557 |
| XGBoost | 1.0000 | 0.7032 | 0.2968 |

- Logistic regression: the train-to-CV gap of 0.0294 does not suggest serious overfitting (rule used: gap above 0.05).
- Random forest: the train-to-CV gap of 0.2557 suggests overfitting (rule used: gap above 0.05).
- XGBoost: the train-to-CV gap of 0.2968 suggests overfitting (rule used: gap above 0.05).

## Hyperparameter tuning

Scoring metric: ROC AUC. It measures how well refunds are ranked above non-refunds at every threshold, so it is not inflated by the large no-refund class. The threshold is chosen separately using cost.

Combinations evaluated: grid search 9, randomized search 20.

| Model | Best parameters | CV ROC AUC | Precision | Recall | F1 | Test ROC AUC |
|---|---|---|---|---|---|---|
| Random forest (GridSearchCV) | {'max_depth': 4, 'min_samples_leaf': 1, 'n_estimators': 300} | 0.7721 | 0.2431 | 0.6235 | 0.3498 | 0.7879 |
| XGBoost (RandomizedSearchCV) | {'subsample': 0.7, 'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.7} | 0.7728 | 0.2366 | 0.6235 | 0.3430 | 0.7857 |

**Champion: XGBoost (RandomizedSearchCV)**, the tuned model with the higher cross-validated ROC AUC (0.7728). Test scores were not used to choose it.

## Decision threshold

Cost model: false positive INR 15, false negative INR 120.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 156 | 559 | 2 | 83 | 0.1293 | 0.9765 | 0.2283 | 8625 |
| 0.3 | 344 | 371 | 11 | 74 | 0.1663 | 0.8706 | 0.2792 | 6885 |
| 0.4 | 443 | 272 | 19 | 66 | 0.1953 | 0.7765 | 0.3121 | 6360 |
| 0.5 | 544 | 171 | 32 | 53 | 0.2366 | 0.6235 | 0.3430 | 6405 |

**Cheapest threshold: 0.4** (total test cost INR 6360). Limitation: this choice was made on the test set, so the reported cost is likely to be optimistic.

## Regularization and interpretation

Both models use C=1.0, class_weight='balanced' and the liblinear solver.

| Penalty | Coefficients exactly zero |
|---|---|
| L2 | 0 |
| L1 | 6 |

Features removed by L1: promised_eta_min, membership_level_code, cuisine_category_North Indian, payment_mode_Wallet, segment_1, distance_band_medium.

Random forest (tuned settings) out-of-bag score (accuracy): 0.7419

| Feature | Impurity importance | Permutation importance (ROC AUC drop) | Std |
|---|---|---|---|
| delay_min | 0.2594 | 0.0266 | 0.0119 |
| delay_ratio | 0.2526 | 0.0474 | 0.0157 |
| actual_delivery_min | 0.1802 | 0.0128 | 0.0069 |
| restaurant_rating | 0.0693 | 0.0248 | 0.0084 |
| order_hour | 0.0379 | -0.0016 | 0.0022 |
| promised_eta_min | 0.0280 | -0.0015 | 0.0014 |
| delivery_distance_km | 0.0250 | -0.0017 | 0.0008 |
| value_per_item | 0.0199 | -0.0003 | 0.0009 |
| order_value_inr | 0.0156 | -0.0004 | 0.0008 |
| avg_order_value_inr | 0.0156 | -0.0000 | 0.0013 |

Features with no clear signal (permutation drop not above 0.001 and twice its std): actual_delivery_min, order_hour, promised_eta_min, delivery_distance_km, value_per_item, order_value_inr, avg_order_value_inr.

## Fairness check

Champion model at threshold 0.4, test set.

| Group | Sample size | Positives | Predicted risky share | Recall | Precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.3943 | 0.7612 | 0.2040 |
| Tier-2 | 166 | 18 | 0.5301 | 0.8333 | 0.1705 |

| Measure | Absolute gap | Verdict |
|---|---|---|
| Predicted risky share (demographic parity) | 0.1358 | not acceptable |
| Recall (equalized odds) | 0.0721 | acceptable |
| Precision (equalized odds) | 0.0335 | acceptable |

Rule used: a gap of up to 0.10 is acceptable. The Tier-2 group has few positive orders, so these gaps are indicative only.
Mitigation to try if a gap is not acceptable: choose a separate threshold for each city tier using training-set cross-validation, then check the gaps again.

### What the importances mean

The top features make business sense: longer delays (delay_min, delay_ratio, actual_delivery_min) and restaurant rating are plausible reasons for a customer to ask for a refund. order_hour, promised_eta_min, delivery_distance_km, value_per_item, order_value_inr and avg_order_value_inr show no real signal, because shuffling them does not reduce test ROC AUC beyond noise.
