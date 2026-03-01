"""
Generate synthetic e-commerce event data for cohort retention analysis.
Mimics real-world user behavior patterns including long-term retention decay.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_events(n_users=2000, start_date="2023-01-01", months=12, seed=42):
    np.random.seed(seed)
    random.seed(seed)

    start = datetime.strptime(start_date, "%Y-%m-%d")
    records = []

    for user_id in range(1, n_users + 1):
        # Each user acquires in a random week within the date range
        acquisition_day = np.random.randint(0, months * 30)
        acquisition_date = start + timedelta(days=int(acquisition_day))

        # Base retention probability (varies by user segment)
        base_retention = np.random.beta(2, 5)  # most users churn fast

        # Simulate weekly activity for up to 12 weeks post-acquisition
        for week in range(13):
            event_date = acquisition_date + timedelta(weeks=week)
            if event_date > start + timedelta(days=months * 30):
                break

            # Retention decays exponentially, with some users being "sticky"
            retention_prob = base_retention * (0.75 ** week)
            if week == 0:
                retention_prob = 1.0  # always active in week 0

            if np.random.random() < retention_prob:
                records.append({
                    "user_id": user_id,
                    "event_date": event_date.strftime("%Y-%m-%d"),
                    "acquisition_date": acquisition_date.strftime("%Y-%m-%d"),
                })

    df = pd.DataFrame(records)
    df["event_date"] = pd.to_datetime(df["event_date"])
    df["acquisition_date"] = pd.to_datetime(df["acquisition_date"])
    return df


if __name__ == "__main__":
    df = generate_events()
    df.to_csv("data/events.csv", index=False)
    print(f"Generated {len(df)} events for {df['user_id'].nunique()} users")
