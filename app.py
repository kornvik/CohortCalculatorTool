"""
Cohort Retention Dashboard
Self-service retention analysis — upload your event log and explore retention curves.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import sys
import os

sys.path.append(os.path.dirname(__file__))
from pipeline import compute_retention_matrix, detect_retention_anomalies
from generate_data import generate_events

st.set_page_config(page_title="Cohort Retention", layout="wide")
st.title("Cohort Retention Analysis")
st.markdown(
    """
    > **Why cohort retention?** A/B tests measure short-term conversion, but retention curves
    > reveal whether a product change actually sticks weeks later. A feature can win in the
    > short term and quietly erode long-term retention — this tool helps catch that.
    """
)

# --- Sidebar ---
st.sidebar.header("Data Source")
mode = st.sidebar.radio("Choose data", ["Use sample data", "Upload CSV"])

freq = st.sidebar.selectbox("Cohort frequency", ["W", "M"], format_func=lambda x: {"W": "Weekly", "M": "Monthly"}[x])
anomaly_threshold = st.sidebar.slider("Anomaly detection threshold", 0.05, 0.40, 0.15, 0.01)

# --- Load Data ---
if mode == "Use sample data":
    df = generate_events(n_users=2000)
    st.info("Using synthetic sample data (2,000 users, 12 months).")
else:
    uploaded = st.file_uploader(
        "Upload CSV with columns: user_id, event_date, acquisition_date",
        type="csv"
    )
    if uploaded:
        df = pd.read_csv(uploaded, parse_dates=["event_date", "acquisition_date"])
    else:
        st.warning("Upload a CSV or switch to sample data.")
        st.stop()

# --- Compute ---
retention, cohort_sizes = compute_retention_matrix(df)
anomalies = detect_retention_anomalies(retention, threshold=anomaly_threshold)

# --- Summary Metrics ---
col1, col2, col3 = st.columns(3)
col1.metric("Total Users", f"{df['user_id'].nunique():,}")
col2.metric("Cohorts", len(retention))
col3.metric("Flagged Cohorts", len(anomalies))

st.divider()

# --- Heatmap ---
st.subheader("Retention Heatmap")
max_periods = st.slider("Max periods to show", 3, min(13, retention.shape[1]), 8)
plot_data = retention.iloc[:, :max_periods].copy()
plot_data.index = plot_data.index.astype(str)

fig, ax = plt.subplots(figsize=(12, max(4, len(plot_data) * 0.4)))
sns.heatmap(
    plot_data,
    annot=True,
    fmt=".0%",
    cmap="YlGn",
    vmin=0,
    vmax=1,
    linewidths=0.5,
    ax=ax,
    cbar_kws={"label": "Retention Rate"},
)
ax.set_xlabel("Weeks Since Acquisition")
ax.set_ylabel("Cohort (Acquisition Week)")
ax.set_title("User Retention by Cohort")
st.pyplot(fig)

st.divider()

# --- Retention Curves ---
st.subheader("Retention Curves by Cohort")
fig2, ax2 = plt.subplots(figsize=(10, 5))
for cohort in plot_data.index:
    ax2.plot(plot_data.columns, plot_data.loc[cohort], alpha=0.4, linewidth=1)

avg_retention = plot_data.mean()
ax2.plot(avg_retention.index, avg_retention.values, color="black", linewidth=2.5, label="Average")
ax2.set_xlabel("Weeks Since Acquisition")
ax2.set_ylabel("Retention Rate")
ax2.set_title("Retention Curves (each line = one cohort)")
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax2.legend()
st.pyplot(fig2)

st.divider()

# --- Anomaly Detection ---
st.subheader("Anomaly Detection")
st.markdown(
    f"Cohorts where week-1 retention dropped **>{anomaly_threshold:.0%}** vs. rolling average — "
    "a signal that a recent product change may be eroding long-term retention."
)
if anomalies.empty:
    st.success("No anomalies detected.")
else:
    st.warning(f"{len(anomalies)} cohort(s) flagged.")
    st.dataframe(anomalies, use_container_width=True)
