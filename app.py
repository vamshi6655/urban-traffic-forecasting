"""Streamlit dashboard for the NYC DOT link forecaster."""
import os
import pickle
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from traffic.data import (DEFAULT_LINK, NYC, STEP, FeedError, aggregate, clean,
                          freshness, history, latest_feed_time, valid_link)
from traffic.model import HORIZON, forecast, load


@st.cache_data(ttl=90, show_spinner=False)
def feed_timestamp():
    return latest_feed_time()


@st.cache_data(ttl=90, show_spinner=False)
def link_history(link):
    return history(link, days=1)


def local(stamp):
    return stamp.tz_convert(NYC).strftime("%b %d, %Y · %I:%M %p %Z")


def main():
    st.set_page_config(page_title="NYC Traffic Forecast", page_icon="🚦")
    st.title("NYC Traffic Forecast")
    st.caption("15-minute travel time forecast for a NYC DOT road segment")
    with st.sidebar:
        link = st.text_input("NYC DOT link ID", DEFAULT_LINK).strip()
        stale_minutes = st.number_input("Stale after (minutes)", 5, 180, 20, step=5)
        if st.button("Refresh feed"):
            feed_timestamp.clear()
            link_history.clear()

    try:
        valid_link(link)
    except ValueError as exc:
        st.error(str(exc))
        return

    with st.spinner("Loading NYC DOT observations…"):
        try:
            feed_stamp = feed_timestamp()
        except FeedError as exc:
            feed_stamp = None
            st.warning(str(exc))
        try:
            rows = link_history(link)
        except FeedError as exc:
            st.error(str(exc))
            rows = []

    now = datetime.now(UTC)
    feed_warning = freshness(feed_stamp, now, stale_minutes)
    if feed_warning:
        st.warning(f"NYC DOT feed · {feed_warning}")
    if feed_stamp is not None:
        st.caption(f"Latest feed timestamp · {local(feed_stamp)}")

    raw = clean(rows, link, now)
    bins = aggregate(raw)
    bins = bins[bins.index <= now]
    if not bins.notna().any():
        st.warning("This link has no valid observations in completed intervals.")
        return

    bins = bins.loc[:bins.last_valid_index()]
    name = next((row["link_name"] for row in reversed(rows) if row.get("link_name")), link)
    st.subheader(name)
    st.caption(f"Link {link} · Latest valid reading {local(raw.index[-1])}")
    origin = bins.index[-1]
    completed_stamp = raw.index[raw.index <= origin][-1]
    link_warning = freshness(completed_stamp, now, stale_minutes)
    if link_warning:
        st.warning(f"Selected link · {link_warning} Forecast paused.")

    checkpoint = Path(os.environ.get("TRAFFIC_ARTIFACT_DIR", "artifacts")) / f"{link}.pt"
    model = bundle = None
    if checkpoint.is_file():
        try:
            model, bundle = load(checkpoint, link)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError,
                AttributeError, pickle.UnpicklingError) as exc:
            st.warning(f"Could not load model weights. {exc}")

    latest, baseline, prediction = st.columns(3)
    latest.metric("Latest completed interval", f"{bins.iloc[-1]:.1f} s")
    target = origin + HORIZON * STEP
    if not feed_warning and not link_warning and target > now:
        st.caption(f"Forecast target · {local(target)}")
        baseline.metric("Persistence forecast", f"{bins.iloc[-1]:.1f} s")
        result = forecast(bins, model, bundle) if model is not None else None
        if result:
            prediction.metric("PyTorch forecast", f"{result[1]:.1f} s")
        elif model is not None:
            st.info("The PyTorch model needs a recent hour of usable observations.")
        else:
            st.info("Train a model for this link to add a PyTorch forecast.")
    elif feed_warning or link_warning:
        st.info("Forecasts are paused until the feed and link observations pass the freshness check.")
    else:
        st.info("The forecast target has passed. Waiting for a newer completed interval.")

    st.subheader("Observed travel time")
    chart = bins.rename("Travel time (seconds)").rename_axis("Time (UTC)")
    st.line_chart(chart)
    if bundle is not None:
        report = bundle["report"]
        with st.expander("Measured holdout errors"):
            st.caption(f"{report['test_windows']} matched forecasts · "
                       f"UTC targets {report['first_test_target_utc']} to "
                       f"{report['last_test_target_utc']}")
            metrics = pd.DataFrame({"PyTorch": report["pytorch"],
                                    "Persistence": report["persistence"]}).T
            st.dataframe(metrics.rename(columns={"mae_seconds": "MAE (s)",
                                                 "rmse_seconds": "RMSE (s)"}))


if __name__ == "__main__":
    main()
