"""Writes processed data and both Part A reports. Run: python -m src.run_part_a"""
import os
from src.data import read_orders, audit_orders, clean_orders, iqr_fences
from src.features import build_features, BINS, LABELS, MEMBERSHIP

COLS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]

def main():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    raw = read_orders("data/raw/orders.csv")
    clean = clean_orders(raw)
    assert len(clean) == 4000 and clean.order_id.is_unique and clean.isna().sum().sum() == 0
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    feats = build_features(clean)
    assert feats.distance_band.notna().all()
    feats.to_csv("data/processed/orders_features.csv", index=False)

    a = audit_orders(raw)
    types = a["dtypes"].to_frame("dtype").join(a["missing"].rename("missing"))
    flagged = int(clean.is_high_value_order.sum())
    audit = f"""# Data audit

Raw shape: {a['shape'][0]} rows x {a['shape'][1]} columns. Fully duplicated rows: {a['duplicates']}.

## Columns
{types.to_markdown()}

## Numeric summary
{a['describe'].T.round(2).to_markdown()}

## Cleaning choices
- Duplicates: exact copies are removed, keeping the first, because they would count an order twice.
- order_date: parsed with the explicit format %d-%m-%Y (day first).
- restaurant_rating: filled with the median ({clean.restaurant_rating.median()}), which extreme ratings do not pull.
- customer_age: filled with the median ({clean.customer_age.median()}), a typical age that is not sensitive to the ends of the range.
- High-value orders: {flagged} rows flagged by the IQR rule. They are kept, because large orders are real customer behaviour and deleting them would remove about {flagged / len(clean):.0%} of the data.

## Features
- distance_band edges (km): {BINS}, labels {LABELS}.
- membership_level_code mapping: {MEMBERSHIP}. An alphabetical encoding would give Basic=0, Gold=1, Silver=2. That puts Silver above Gold and misstates the order of the levels.
- No scaling is done here: the modelling scaler is fitted on the training split only, so test rows do not influence it. Known simplification: cleaning and segmentation statistics use all rows.
"""
    open("docs/data_audit.md", "w", encoding="utf-8").write(audit)

    # EDA runs on de-duplicated rows, before any filling
    d = raw.drop_duplicates()
    five = d[COLS].quantile([0, 0.25, 0.5, 0.75, 1]).T
    five.columns = ["min", "Q1", "median", "Q3", "max"]
    outliers = {}
    for c in COLS:
        low, high = iqr_fences(d[c].dropna())
        outliers[c] = int(((d[c] < low) | (d[c] > high)).sum())
    skew = d[COLS].skew()
    top = skew.abs().idxmax()
    corr = d.select_dtypes("number").corr()["refund_requested"].drop("refund_requested")
    corr = corr.sort_values(key=abs, ascending=False)
    rates = "\n\n".join(
        (d.groupby(c)["refund_requested"].mean() * 100).round(2).rename("refund rate %").to_frame().to_markdown()
        for c in ["city_tier", "payment_mode", "weather"])
    eda = f"""# EDA findings

Computed on {len(d)} de-duplicated orders, before filling missing values.

## (a) Five-number summary
{five.round(2).to_markdown()}

Most skewed: {top} (skewness {skew[top]:.2f}), the largest absolute skewness of the four, meaning its tail is much longer on one side.

## (b) IQR outliers
{chr(10).join(f"- {c}: {n}" for c, n in outliers.items())}

## (c) Correlation with refund_requested
{corr.round(4).rename("correlation").to_frame().to_markdown()}

## (d) Refund rate
{rates}
"""
    open("docs/eda_findings.md", "w", encoding="utf-8").write(eda)
    print("Part A done:", clean.shape, feats.shape, "flagged", flagged)

if __name__ == "__main__":
    main()
