# Cohort Retention Analysis

A self-service cohort retention pipeline and dashboard.

## Motivation

A/B tests measure short-term conversion, but retention curves reveal whether a product change actually sticks weeks later. A feature can win in the short term and quietly erode long-term retention — something A/B tests often miss entirely.

This tool makes cohort retention analysis self-service: any team can upload their event log and immediately see retention curves, without waiting on a data analyst.

## Features

- **Cohort pipeline** — assigns users to cohorts, computes retention matrices from raw event logs
- **Anomaly detection** — flags cohorts where week-1 retention drops significantly vs. rolling average, catching silent retention regressions
- **Interactive dashboard** — heatmap + retention curves, configurable frequency (weekly/monthly)
- **CSV upload** — bring your own data or use the built-in synthetic dataset

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data Format

Upload a CSV with these columns:

| Column | Type | Description |
|---|---|---|
| `user_id` | int/str | Unique user identifier |
| `event_date` | date | Date of activity event |
| `acquisition_date` | date | Date user first acquired |

## Project Structure

```
cohort-retention/
├── app.py                  # Streamlit dashboard
├── src/
│   ├── pipeline.py         # Core cohort retention logic
│   └── generate_data.py    # Synthetic data generator
├── requirements.txt
└── README.md
```

## How Anomaly Detection Works

For each cohort, week-1 retention is compared against a 4-cohort rolling average. If the drop exceeds the threshold (default 15%), the cohort is flagged. This is useful for catching cases where a product change ships, short-term metrics look fine, but retention quietly degrades in the weeks after.
