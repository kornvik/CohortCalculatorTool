import pandas as pd
import numpy as np
from datetime import datetime, timedelta

ACQUISITION_EVENTS = ["signup", "first_purchase", "app_install"]
RETENTION_EVENTS = ["purchase", "login", "page_view", "add_to_cart"]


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
    records = []

    for user_id in range(1, n_users + 1):
        acquisition_day = np.random.randint(0, months * 30)
        acquisition_date = start + timedelta(days=int(acquisition_day))

        # Log acquisition event
        records.append(
            {
                "user_id": user_id,
                "event_date": acquisition_date,
                "event_type": acquisition_event,
                "acquisition_date": acquisition_date,
            }
        )

        # Base retention probability — varies by user
        base_retention = np.random.beta(2, 5)

        # Simulate weekly retention events post-acquisition
        for week in range(1, 13):
            event_date = acquisition_date + timedelta(weeks=week)
            if event_date > start + timedelta(days=months * 30):
                break

            retention_prob = base_retention * (0.75**week)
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
