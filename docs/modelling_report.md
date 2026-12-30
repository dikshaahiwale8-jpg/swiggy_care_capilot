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
