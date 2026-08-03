"""
Step 5: Streamlit dashboard - the optional-but-recommended UI from the brief.

Run with: streamlit run src/dashboard.py

This is a thin presentation layer: it reads the already-processed Parquet
data (written by build_features.py) via pandas, since dashboard rendering
is a small, non-distributed step - a good example of "Pandas preferred for
final visualisation" per the brief's tool guidance.
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

st.set_page_config(page_title="Bus Delay Predictor", layout="wide")
st.title("🚌 Real-Time Bus Delay Prediction")


@st.cache_data
def load_data():
    return pd.read_parquet(PROCESSED_DIR / "delay_dataset")


try:
    df = load_data()
except FileNotFoundError:
    st.warning("No processed data found yet. Run the pipeline scripts first:\n\n"
               "1. `python src/ingest_gtfs_static.py`\n"
               "2. `python src/ingest_gtfs_rt.py`\n"
               "3. `python src/build_features.py`")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Total trips analysed", f"{df['trip_id'].nunique():,}")
col2.metric("Avg delay (min)", f"{df['delay_minutes'].mean():.1f}")
col3.metric("On-time rate (±2 min)", f"{(df['delay_minutes'].abs() <= 2).mean() * 100:.1f}%")

st.subheader("Delay distribution by route")
route_options = sorted(df["route_id"].dropna().unique().tolist())
selected_routes = st.multiselect("Filter routes", route_options, default=route_options[:10])

filtered = df[df["route_id"].isin(selected_routes)] if selected_routes else df

fig = px.box(filtered, x="route_id", y="delay_minutes", title="Delay spread by route")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Delay over scheduled time of day")
fig2 = px.scatter(
    filtered.sample(min(5000, len(filtered))),
    x="scheduled_seconds", y="delay_minutes", color="route_id",
    title="Delay vs. scheduled departure time (sampled for readability)",
)
st.plotly_chart(fig2, use_container_width=True)

st.caption("Data source: UK Bus Open Data Service (BODS). "
           "Delay = actual arrival time - scheduled arrival time.")
