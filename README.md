# Swiggy Care Copilot

## Overview
Care system on synthetic food-delivery data: refund risk, ticket routing, policy answers and an agent. Part A is complete.

## Setup
Python 3.12, then `python -m pip install -r requirements.txt`

## How to reproduce
    python src/generate_data.py
    python -m src.run_part_a

## Repository layout
- src/ reusable code
- data/raw/ generator output
- data/processed/ cleaned data and features
- docs/ reports

## Versions used
Python 3.12; package versions are pinned in requirements.txt.
