import pandas as pd
import numpy as np
from datetime import datetime, timedelta

ACQUISITION_EVENTS = ["signup", "first_purchase", "app_install"]
RETENTION_EVENTS = ["purchase", "login", "page_view", "add_to_cart"]

_RETENTION_PROFILES = {
    "purchase": {"alpha": 2, "beta": 5, "decay": 0.75},
    "login": {"alpha": 3, "beta": 3, "decay": 0.85},
    "page_view": {"alpha": 4, "beta": 3, "decay": 0.88},
    "add_to_cart": {"alpha": 2, "beta": 4, "decay": 0.78},
}

_ACQUISITION_QUALITY = {
    "signup": 1.0,
    "first_purchase": 1.3,
    "app_install": 0.85,
}


def generate_events(
    n_users=2000,
    start_date="2023-01-01",
    months=12,
    acquisition_event="signup",
    retention_event="purchase",
    seed=42,
):
    np.random.seed(seed)

    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = start + timedelta(days=months * 30)
    records = []

    n_weeks = (months * 30) // 7 + 1
    cohort_multipliers = {}
    for w in range(n_weeks):
        week_of_year = w % 52
        seasonal = 1.0 + 0.15 * np.cos(2 * np.pi * (week_of_year - 4) / 52)
        trend = 1.0 + 0.008 * w
        noise = np.random.normal(1.0, 0.12)
        cohort_multipliers[w] = np.clip(seasonal * trend * noise, 0.4, 2.0)

    for user_id in range(1, n_users + 1):
        acquisition_day = np.random.randint(0, months * 30)
        acquisition_date = start + timedelta(days=int(acquisition_day))
        cohort_week = acquisition_day // 7

        records.append(
            {
                "user_id": user_id,
                "event_date": acquisition_date,
                "event_type": acquisition_event,
                "acquisition_date": acquisition_date,
            }
        )

        profile = _RETENTION_PROFILES.get(
            retention_event, {"alpha": 2, "beta": 5, "decay": 0.75}
        )
        acq_quality = _ACQUISITION_QUALITY.get(acquisition_event, 1.0)
        base_retention = np.random.beta(profile["alpha"], profile["beta"]) * acq_quality
        decay = profile["decay"]

        cohort_factor = cohort_multipliers.get(cohort_week, 1.0)

        for week in range(1, 13):
            event_date = acquisition_date + timedelta(weeks=week)
            if event_date > end:
                break

            retention_prob = base_retention * cohort_factor * (decay**week)
            retention_prob = min(retention_prob, 1.0)
            if np.random.random() < retention_prob:
                records.append(
                    {
                        "user_id": user_id,
                        "event_date": event_date,
                        "event_type": retention_event,
                        "acquisition_date": acquisition_date,
                    }
                )

    df = pd.DataFrame(records)
    df["event_date"] = pd.to_datetime(df["event_date"])
    df["acquisition_date"] = pd.to_datetime(df["acquisition_date"])
    return df


if __name__ == "__main__":
    df = generate_events()
    df.to_csv("data/events.csv", index=False)
    print(f"Generated {len(df)} events for {df['user_id'].nunique()} users")
    print(df["event_type"].value_counts())
