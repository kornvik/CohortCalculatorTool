"""
Cohort Retention Pipeline
-------------------------
Transforms raw user event logs into a cohort retention matrix.

Key insight: A/B tests measure short-term conversion, but retention curves
reveal whether a product change actually sticks weeks later. A feature can
win in the short term and quietly erode long-term retention.
"""

import pandas as pd
import numpy as np


def assign_cohorts(df: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """
    Assign each user to a cohort based on their acquisition date.

    Args:
        df: DataFrame with columns [user_id, event_date, acquisition_date]
        freq: Cohort frequency - 'W' for weekly, 'M' for monthly

    Returns:
        DataFrame with cohort and period_number columns added
    """
    df = df.copy()
    df["cohort"] = df["acquisition_date"].dt.to_period(freq)
    df["event_period"] = df["event_date"].dt.to_period(freq)
    df["period_number"] = (df["event_period"] - df["cohort"]).apply(lambda x: x.n)
    return df


def compute_retention_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cohort retention matrix.

    Returns:
        DataFrame where rows = cohorts, columns = period numbers (0, 1, 2, ...),
        values = retention rate relative to cohort size at period 0.
    """
    df = assign_cohorts(df)

    # Count unique active users per cohort per period
    cohort_data = (
        df.groupby(["cohort", "period_number"])["user_id"]
        .nunique()
        .reset_index()
        .rename(columns={"user_id": "active_users"})
    )

    # Pivot to matrix form
    matrix = cohort_data.pivot_table(
        index="cohort", columns="period_number", values="active_users"
    )

    # Compute cohort sizes (period 0 = acquisition week)
    cohort_sizes = matrix[0]

    # Convert to retention rates
    retention = matrix.divide(cohort_sizes, axis=0)

    return retention, cohort_sizes


def detect_retention_anomalies(
    retention: pd.DataFrame, threshold: float = 0.15
) -> pd.DataFrame:
    """
    Flag cohorts where week-1 retention drops significantly vs. the rolling average.
    This catches cases where a product change wins short-term (week 0) but
    quietly erodes long-term retention — something A/B tests often miss.

    Args:
        retention: Retention matrix from compute_retention_matrix
        threshold: Drop threshold to flag as anomaly (default 15%)

    Returns:
        DataFrame of flagged cohorts with their retention drop
    """
    if 1 not in retention.columns:
        return pd.DataFrame()

    week1 = retention[1].dropna()
    rolling_avg = week1.rolling(window=4, min_periods=2).mean().shift(1)
    drop = rolling_avg - week1
    anomalies = drop[drop > threshold].reset_index()
    anomalies.columns = ["cohort", "retention_drop"]
    anomalies["cohort"] = anomalies["cohort"].astype(str)
    anomalies["retention_drop"] = anomalies["retention_drop"].round(3)
    return anomalies


if __name__ == "__main__":
    from generate_data import generate_events

    df = generate_events()
    retention, sizes = compute_retention_matrix(df)

    print("Cohort sizes:")
    print(sizes.head())
    print("\nRetention matrix (first 5 cohorts, first 6 periods):")
    print(retention.iloc[:5, :6].round(2))

    anomalies = detect_retention_anomalies(retention)
    print(f"\nFlagged cohorts with retention drops: {len(anomalies)}")
    print(anomalies)
