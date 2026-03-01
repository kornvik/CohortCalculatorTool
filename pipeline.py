import pandas as pd
import numpy as np


def assign_cohorts(
    df: pd.DataFrame,
    freq: str = "W",
    acquisition_event: str = None,
    retention_event: str = None,
) -> pd.DataFrame:

    df = df.copy()

    if acquisition_event and retention_event and "event_type" in df.columns:
        period0 = df[df["event_type"] == acquisition_event].copy()
        period0["_is_acquisition"] = True
        subsequent = df[df["event_type"] == retention_event].copy()
        subsequent["_is_acquisition"] = False
        df = pd.concat([period0, subsequent], ignore_index=True)

    df["cohort"] = df["acquisition_date"].dt.to_period(freq)
    df["event_period"] = df["event_date"].dt.to_period(freq)
    df["period_number"] = (df["event_period"] - df["cohort"]).apply(lambda x: x.n)

    df = df[df["period_number"] >= 0]
    return df


def compute_retention_matrix(
    df: pd.DataFrame,
    freq: str = "W",
    acquisition_event: str = None,
    retention_event: str = None,
):
    df = assign_cohorts(
        df,
        freq=freq,
        acquisition_event=acquisition_event,
        retention_event=retention_event,
    )

    cohort_data = (
        df.groupby(["cohort", "period_number"])["user_id"]
        .nunique()
        .reset_index()
        .rename(columns={"user_id": "active_users"})
    )

    counts = cohort_data.pivot_table(
        index="cohort", columns="period_number", values="active_users"
    )

    cohort_sizes = counts[0]
    retention = counts.divide(cohort_sizes, axis=0)

    return retention, counts, cohort_sizes


def jackknife_ci(retention: pd.DataFrame, period: int, alpha: float = 0.05):
    if period not in retention.columns:
        return None, None, None

    values = retention[period].dropna().values
    n = len(values)
    if n < 3:
        return np.mean(values), None, None

    overall_mean = np.mean(values)

    # Leave-one-out estimates
    loo_means = np.array([np.mean(np.delete(values, i)) for i in range(n)])

    # Jackknife variance
    jk_variance = ((n - 1) / n) * np.sum((loo_means - np.mean(loo_means)) ** 2)
    jk_se = np.sqrt(jk_variance)

    from scipy import stats

    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)

    lower = overall_mean - t_crit * jk_se
    upper = overall_mean + t_crit * jk_se

    return overall_mean, max(0, lower), min(1, upper)


def compute_jackknife_table(
    retention: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    results = []
    for period in sorted(retention.columns):
        mean, lower, upper = jackknife_ci(retention, period, alpha)
        if mean is not None:
            results.append(
                {
                    "period": period,
                    "mean_retention": round(mean, 4),
                    "lower_ci": round(lower, 4) if lower is not None else None,
                    "upper_ci": round(upper, 4) if upper is not None else None,
                    "ci_width": round(upper - lower, 4) if lower is not None else None,
                }
            )
    return pd.DataFrame(results)


def detect_retention_anomalies(
    retention: pd.DataFrame, threshold: float = 0.15
) -> pd.DataFrame:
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

    df = generate_events(acquisition_event="signup", retention_event="purchase")
    retention, counts, sizes = compute_retention_matrix(
        df, acquisition_event="signup", retention_event="purchase"
    )

    print("Cohort sizes:")
    print(sizes.head())
    print("\nRetention matrix (first 5 cohorts, first 6 periods):")
    print(retention.iloc[:5, :6].round(2))

    jk = compute_jackknife_table(retention)
    print("\nJackknife CI table:")
    print(jk)

    anomalies = detect_retention_anomalies(retention)
    print(f"\nFlagged cohorts: {len(anomalies)}")
