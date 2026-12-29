# EDA findings

Computed on 4000 de-duplicated orders, before filling missing values.

## (a) Five-number summary
|                      |   min |    Q1 |   median |    Q3 |   max |
|:---------------------|------:|------:|---------:|------:|------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |
| restaurant_rating    |   2.5 |   3.7 |      4.1 |   4.4 |     5 |

Most skewed: order_value_inr (skewness 12.59), the largest absolute skewness of the four, meaning its tail is much longer on one side.

## (b) IQR outliers
- order_value_inr: 410
- delivery_distance_km: 105
- actual_delivery_min: 105
- restaurant_rating: 12

## (c) Correlation with refund_requested
|                      |   correlation |
|:---------------------|--------------:|
| actual_delivery_min  |        0.3323 |
| restaurant_rating    |       -0.1226 |
| order_hour           |        0.0784 |
| items_count          |        0.0503 |
| avg_order_value_inr  |        0.0366 |
| orders_last_90d      |       -0.0364 |
| customer_tenure_days |       -0.0175 |
| delivery_distance_km |        0.0161 |
| promised_eta_min     |        0.0143 |
| customer_age         |       -0.0074 |
| order_value_inr      |        0.0032 |

## (d) Refund rate
| city_tier   |   refund rate % |
|:------------|----------------:|
| Metro       |           10.05 |
| Tier-2      |           13.1  |

| payment_mode     |   refund rate % |
|:-----------------|----------------:|
| Card             |           10.77 |
| Cash on Delivery |           12.1  |
| UPI              |           10.06 |
| Wallet           |           11.33 |

| weather   |   refund rate % |
|:----------|----------------:|
| Clear     |            9.72 |
| Rain      |           14.68 |
