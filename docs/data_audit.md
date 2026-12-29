# Data audit

Raw shape: 4080 rows x 21 columns. Fully duplicated rows: 80.

## Columns
|                      | dtype   |   missing |
|:---------------------|:--------|----------:|
| order_id             | str     |         0 |
| customer_id          | str     |         0 |
| order_date           | str     |         0 |
| order_hour           | int64   |         0 |
| city                 | str     |         0 |
| city_tier            | str     |         0 |
| cuisine_category     | str     |         0 |
| membership_level     | str     |         0 |
| payment_mode         | str     |         0 |
| weather              | str     |         0 |
| items_count          | int64   |         0 |
| order_value_inr      | int64   |         0 |
| delivery_distance_km | float64 |         0 |
| promised_eta_min     | int64   |         0 |
| actual_delivery_min  | int64   |         0 |
| restaurant_rating    | float64 |       169 |
| customer_age         | float64 |       195 |
| customer_tenure_days | int64   |         0 |
| orders_last_90d      | int64   |         0 |
| avg_order_value_inr  | int64   |         0 |
| refund_requested     | int64   |         0 |

## Numeric summary
|                      |   count |   mean |    std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|-------:|-------:|------:|-------:|------:|------:|------:|
| order_hour           |    4080 |  17.28 |   3.78 |  10   |  14    |  18   |  20   |    23 |
| items_count          |    4080 |   3.59 |   1.58 |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 | 397.34 | 370.4  |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.13 |   2.37 |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.51 |   9.92 |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.96 |  18.84 |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.08 |   0.49 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.8  |  13.89 |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.57 | 293.42 |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.91 |   5.78 |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72 | 184.17 | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.11 |   0.31 |   0   |   0    |   0   |   0   |     1 |

## Cleaning choices
- Duplicates: exact copies are removed, keeping the first, because they would count an order twice.
- order_date: parsed with the explicit format %d-%m-%Y (day first).
- restaurant_rating: filled with the median (4.1), which extreme ratings do not pull.
- customer_age: filled with the median (41.0), a typical age that is not sensitive to the ends of the range.
- High-value orders: 410 rows flagged by the IQR rule. They are kept, because large orders are real customer behaviour and deleting them would remove about 10% of the data.

## Features
- distance_band edges (km): [0, 2, 5, 8, inf], labels ['near', 'medium', 'far', 'very_far'].
- membership_level_code mapping: {'Basic': 0, 'Silver': 1, 'Gold': 2}. An alphabetical encoding would give Basic=0, Gold=1, Silver=2. That puts Silver above Gold and misstates the order of the levels.
- No scaling is done here: the modelling scaler is fitted on the training split only, so test rows do not influence it. Known simplification: cleaning and segmentation statistics use all rows.
