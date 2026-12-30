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
