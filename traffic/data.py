"""NYC DOT ingestion and causal five-minute aggregation."""
import csv
import json
import math
import os
import re
from datetime import UTC, datetime, timedelta
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

URL = "https://data.cityofnewyork.us/resource/i4gi-tjb9.json"
NYC = ZoneInfo("America/New_York")
STEP = pd.Timedelta(minutes=5)
FIELDS = "link_id,link_name,data_as_of,travel_time"
DEFAULT_LINK = "4616197"


class FeedError(RuntimeError):
    pass


def fetch(**query):
    headers = {"Accept": "application/json"}
    if token := os.environ.get("NYC_APP_TOKEN"):
        headers["X-App-Token"] = token
    request = Request(f"{URL}?{urlencode(query)}", headers=headers)
    try:
        with urlopen(request, timeout=25) as response:
            rows = json.load(response)
    except (URLError, OSError, ValueError) as exc:
        raise FeedError(f"NYC DOT request failed: {exc}") from exc
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise FeedError("NYC DOT returned an unexpected response.")
    return rows


def valid_link(link):
    if not re.fullmatch(r"[0-9]{1,24}", link):
        raise ValueError("Enter a numeric NYC DOT link ID.")
    return link


def latest_feed_time():
    rows = fetch(**{"$select": "data_as_of", "$where": "data_as_of IS NOT NULL",
                    "$order": "data_as_of DESC", "$limit": 1})
    return timestamp(rows[0].get("data_as_of")) if rows else None


def timestamp(value):
    try:
        parsed = pd.Timestamp(value) if isinstance(value, str) else pd.NaT
        if pd.isna(parsed):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.tz_localize(NYC, ambiguous="NaT", nonexistent="NaT")
        return None if pd.isna(parsed) else parsed.tz_convert("UTC")
    except (ValueError, OverflowError):
        return None


def history(link, days=14):
    valid_link(link)
    if not 1 <= days <= 30:
        raise ValueError("History must span 1 to 30 days.")
    where = f"link_id = '{link}' AND data_as_of IS NOT NULL"
    newest = fetch(**{"$select": "data_as_of", "$where": where,
                      "$order": "data_as_of DESC", "$limit": 1})
    if not newest:
        return []
    try:
        end = datetime.fromisoformat(newest[0]["data_as_of"])
    except (KeyError, ValueError, TypeError) as exc:
        raise FeedError("The latest link row has an invalid timestamp.") from exc
    start = end - timedelta(days=days)
    where += f" AND data_as_of between '{start.isoformat()}' and '{end.isoformat()}'"
    rows = []
    page_size = 5000
    for offset in range(0, 100_000, page_size):
        page = fetch(**{"$select": FIELDS, "$where": where,
                        "$order": "data_as_of ASC, :id ASC",
                        "$limit": page_size, "$offset": offset})
        rows.extend(page)
        if len(page) < page_size:
            return rows
    raise FeedError("History exceeded 100,000 rows. Choose a shorter interval.")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"link_id", "data_as_of", "travel_time"} <= set(reader.fieldnames or []):
            raise ValueError("CSV requires link_id, data_as_of and travel_time headers.")
        return list(reader)


def clean(rows, link, now=None):
    """Return raw valid timestamps and seconds, with duplicate instants collapsed."""
    now = pd.Timestamp(now if now is not None else datetime.now(UTC))
    readings = []
    for row in rows:
        if str(row.get("link_id", "")).strip() != link:
            continue
        stamp = timestamp(row.get("data_as_of"))
        try:
            raw = row.get("travel_time")
            seconds = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if (stamp is not None and stamp <= now and not isinstance(raw, bool)
                and math.isfinite(seconds) and 0 < seconds <= 86400):
            readings.append((stamp, seconds))
    if not readings:
        return pd.Series(index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    stamps, times = zip(*readings)
    return pd.Series(times, index=pd.DatetimeIndex(stamps)).groupby(level=0).median()


def aggregate(series):
    if series.empty:
        return series
    return series.resample(STEP, label="right", closed="right").median()


def freshness(stamp, now, minutes=20):
    if stamp is None:
        return "Freshness is unknown. No timestamp is available."
    age = (pd.Timestamp(now) - stamp).total_seconds() / 60
    if age < 0:
        return "The latest timestamp is in the future."
    if age > minutes:
        return f"Stale observations. The latest timestamp is {age:,.0f} minutes old."
    return None
