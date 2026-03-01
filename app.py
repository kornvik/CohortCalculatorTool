import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from pipeline import (
    compute_retention_matrix,
    detect_retention_anomalies,
    compute_jackknife_table,
)
from generate_data import generate_events, ACQUISITION_EVENTS, RETENTION_EVENTS

st.set_page_config(page_title="Cohort Retention", layout="wide")
st.title("Cohort Retention Analysis")

st.sidebar.header("Data Source")
mode = st.sidebar.radio("Choose data", ["Use sample data", "Upload CSV"])

st.sidebar.header("Event Configuration")
acquisition_event = st.sidebar.selectbox(
    "Acquisition event (cohort entry)",
    ACQUISITION_EVENTS,
    help="The event that defines when a user enters a cohort (e.g. signup, first_purchase)",
)
retention_event = st.sidebar.selectbox(
    "Retention event (revisit action)",
    RETENTION_EVENTS,
    help="The event tracked as 'active' in subsequent periods (e.g. purchase, login)",
)

st.sidebar.header("Settings")
freq = st.sidebar.selectbox(
    "Cohort frequency",
    ["W", "M"],
    format_func=lambda x: {"W": "Weekly", "M": "Monthly"}[x],
)
anomaly_threshold = st.sidebar.slider(
    "Anomaly detection threshold", 0.05, 0.40, 0.15, 0.01
)
ci_alpha = st.sidebar.selectbox(
    "Confidence level", [0.05, 0.10], format_func=lambda x: f"{int((1-x)*100)}%"
)

if mode == "Use sample data":
    df = generate_events(
        acquisition_event=acquisition_event, retention_event=retention_event
    )
    st.info(
        f"Using synthetic sample data (2,000 users, 12 months). Acquisition: **{acquisition_event}** → Retention: **{retention_event}**"
    )
else:
    uploaded = st.file_uploader(
        "Upload CSV with columns: user_id, event_date, event_type, acquisition_date",
        type="csv",
    )
    if uploaded:
        df = pd.read_csv(uploaded, parse_dates=["event_date", "acquisition_date"])
        available_events = (
            df["event_type"].unique().tolist() if "event_type" in df.columns else []
        )
        if available_events:
            st.info(f"Available event types: {', '.join(available_events)}")
    else:
        st.warning("Upload a CSV or switch to sample data.")
        st.stop()

retention, counts, cohort_sizes = compute_retention_matrix(
    df, freq=freq, acquisition_event=acquisition_event, retention_event=retention_event
)
anomalies = detect_retention_anomalies(retention, threshold=anomaly_threshold)
jk_table = compute_jackknife_table(retention, alpha=ci_alpha)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Users", f"{df['user_id'].nunique():,}")
col2.metric("Cohorts", len(retention))
col3.metric(
    "Avg Week-1 Retention",
    f"{retention[1].mean():.1%}" if 1 in retention.columns else "N/A",
)
col4.metric("Flagged Cohorts", len(anomalies))

st.divider()

st.subheader("Retention Heatmap")
max_periods = st.slider("Max periods to show", 3, min(13, retention.shape[1]), 8)

view_mode = st.radio("View mode", ["Retention %", "User Count"], horizontal=True)

plot_retention = retention.iloc[:, :max_periods].copy()
plot_counts = counts.iloc[:, :max_periods].copy()
plot_retention.index = plot_retention.index.astype(str)
plot_counts.index = plot_counts.index.astype(str)

if view_mode == "Retention %":
    plot_data = plot_retention
    fmt = ".0%"
    vmax = 1.0
    cbar_label = "Retention Rate"
else:
    plot_data = plot_counts
    fmt = ".0f"
    vmax = plot_counts.max().max()
    cbar_label = "Active Users"

fig, ax = plt.subplots(figsize=(12, max(4, len(plot_data) * 0.4)))
sns.heatmap(
    plot_data,
    annot=True,
    fmt=fmt,
    cmap="YlGn",
    vmin=0,
    vmax=vmax,
    linewidths=0.5,
    ax=ax,
    cbar_kws={"label": cbar_label},
)
ax.set_xlabel("Periods Since Acquisition")
ax.set_ylabel("Cohort (Acquisition Period)")
ax.set_title(
    f"{'Retention Rate' if view_mode == 'Retention %' else 'Active Users'} by Cohort"
)
st.pyplot(fig)

st.divider()


st.subheader("Average Retention Curve with Jackknife Confidence Intervals")
st.markdown(
    f"Shaded region shows **{int((1-ci_alpha)*100)}% confidence interval** "
    "estimated via jackknife resampling across cohorts."
)

fig2, ax2 = plt.subplots(figsize=(10, 5))

for cohort in plot_retention.index:
    ax2.plot(
        plot_retention.columns,
        plot_retention.loc[cohort],
        alpha=0.2,
        linewidth=1,
        color="steelblue",
    )

jk_plot = jk_table[jk_table["period"] < max_periods]
ax2.plot(
    jk_plot["period"],
    jk_plot["mean_retention"],
    color="black",
    linewidth=2.5,
    label="Average",
)
lower = jk_plot["lower_ci"].fillna(jk_plot["mean_retention"])
upper = jk_plot["upper_ci"].fillna(jk_plot["mean_retention"])
ax2.fill_between(
    jk_plot["period"],
    lower,
    upper,
    alpha=0.35,
    color="orange",
    label=f"{int((1-ci_alpha)*100)}% CI (jackknife)",
)
ax2.plot(jk_plot["period"], lower, color="orange", linewidth=1, linestyle="--", alpha=0.7)
ax2.plot(jk_plot["period"], upper, color="orange", linewidth=1, linestyle="--", alpha=0.7)

ax2.set_xlabel("Periods Since Acquisition")
ax2.set_ylabel("Retention Rate")
ax2.set_title("Retention Curves (faded = individual cohorts, bold = average)")
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax2.legend()
st.pyplot(fig2)

st.divider()

# Jackknife for cohort
st.subheader("Jackknife Confidence Interval Table")
st.markdown(
    "Each row shows the average retention and confidence interval for that period across all cohorts."
)
display_jk = jk_table.copy()
display_jk["mean_retention"] = display_jk["mean_retention"].map("{:.1%}".format)
display_jk["lower_ci"] = display_jk["lower_ci"].map(
    lambda x: f"{x:.1%}" if pd.notna(x) else "—"
)
display_jk["upper_ci"] = display_jk["upper_ci"].map(
    lambda x: f"{x:.1%}" if pd.notna(x) else "—"
)
display_jk["ci_width"] = display_jk["ci_width"].map(
    lambda x: f"{x:.1%}" if pd.notna(x) else "—"
)
display_jk.columns = ["Period", "Mean Retention", "Lower CI", "Upper CI", "CI Width"]
st.dataframe(display_jk, use_container_width=True, hide_index=True)

st.divider()


st.subheader("Anomaly Detection")
st.markdown(
    f"Cohorts where period-1 retention dropped **>{anomaly_threshold:.0%}** vs. rolling average — "
    "a signal that a recent product change may be eroding long-term retention."
)
if anomalies.empty:
    st.success("No anomalies detected.")
else:
    st.warning(f"{len(anomalies)} cohort(s) flagged.")
    st.dataframe(anomalies, use_container_width=True, hide_index=True)
