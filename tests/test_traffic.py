import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import pandas as pd
import torch
from streamlit.testing.v1 import AppTest

from traffic import data, model

NOW = pd.Timestamp("2025-01-02T12:00:00Z")
LINK = "4616197"


def row(stamp, seconds, link=LINK):
    return dict(data_as_of=stamp, travel_time=seconds, link_id=link)


def series_fixture():
    stamps = pd.date_range("2025-01-01", periods=300, freq="5min", tz="UTC")
    return pd.Series([60.0 + (i % 36) for i in range(len(stamps))], index=stamps)


class DataTests(unittest.TestCase):
    def test_invalid_duplicate_future_and_other_links(self):
        stamp = "2025-01-02T06:50:00"
        raw = [row(stamp, 50), row(stamp, 70), row("bad", 9),
               row("2025-01-02T12:01:00Z", 10), row(stamp, 100, "2")]
        raw.extend(row(stamp, x) for x in [None, "-101", "", "nan", "inf", 0, 999999, True])
        cleaned = data.clean(raw, LINK, NOW)
        self.assertEqual(cleaned.to_list(), [60])
        self.assertEqual(cleaned.index[0], pd.Timestamp("2025-01-02T11:50Z"))

    def test_dst_and_empty_data(self):
        self.assertIsNone(data.timestamp("2025-11-02T01:30:00"))
        self.assertIsNone(data.timestamp("2025-03-09T02:30:00"))
        self.assertIsNotNone(data.timestamp("2025-11-02T01:30:00-04:00"))
        self.assertTrue(data.aggregate(data.clean([], LINK)).empty)

    def test_bins_label_close_and_preserve_gaps(self):
        raw = [row("2025-01-02T11:41Z", 60), row("2025-01-02T11:45Z", 80),
               row("2025-01-02T11:54Z", 90)]
        bins = data.aggregate(data.clean(raw, LINK, NOW))
        self.assertEqual(bins.index[0], pd.Timestamp("2025-01-02T11:45Z"))
        self.assertEqual(bins.iloc[0], 70)
        self.assertTrue(pd.isna(bins.iloc[1]))

    def test_freshness(self):
        self.assertIsNone(data.freshness(NOW - pd.Timedelta(minutes=20), NOW))
        self.assertIn("Stale", data.freshness(NOW - pd.Timedelta(minutes=21), NOW))
        self.assertIn("future", data.freshness(NOW + data.STEP, NOW))
        self.assertIn("unknown", data.freshness(None, NOW))

    @patch("traffic.data.urlopen")
    def test_query_contract(self, urlopen):
        response = urlopen.return_value.__enter__.return_value
        response.read.side_effect = [
            json.dumps([row("2025-01-02T07:00:00", 60)]),
            json.dumps([row("2025-01-02T07:00:00", 60)]),
        ]
        self.assertEqual(len(data.history(LINK, days=1)), 1)
        request = urlopen.call_args.args[0]
        query = parse_qs(urlparse(request.full_url).query)
        self.assertEqual(query["$where"], [
            f"link_id = '{LINK}' AND data_as_of IS NOT NULL AND data_as_of between "
            "'2025-01-01T07:00:00' and '2025-01-02T07:00:00'"
        ])
        self.assertEqual(query["$order"], ["data_as_of ASC, :id ASC"])
        with self.assertRaises(ValueError):
            data.history("1' OR 1=1")


class ModelTests(unittest.TestCase):
    def test_split_purges_train_targets_and_matches_horizon(self):
        boundary, train, test = model.split(series_fixture())
        self.assertLess(train[-1][1], boundary)
        self.assertEqual(test[0][0], boundary)
        self.assertTrue(all(y - x == 3 * data.STEP for x, y, *_ in train + test))

    def test_missing_targets_and_long_gaps(self):
        series = series_fixture()
        series.iloc[20:24] = float("nan")
        series.iloc[45] = float("nan")
        by_origin = {origin: mask for origin, _, _, mask, _ in model.examples(series)}
        self.assertNotIn(series.index[24], by_origin)
        self.assertNotIn(series.index[42], by_origin)
        self.assertIn(0.0, by_origin[46 * data.STEP + series.index[0]])

    def test_small_data_explains_failure(self):
        with self.assertRaisesRegex(ValueError, "Insufficient history"):
            model.split(series_fixture().head(20))

    def test_fit_baseline_checkpoint_and_forecast(self):
        series = series_fixture()
        bundle = model.fit(series, LINK, epochs=1)
        _, _, test = model.split(series)
        actual = torch.tensor([item[-1] for item in test])
        baseline = torch.tensor([item[2][-1] for item in test])
        expected = (baseline - actual).abs().mean().item()
        self.assertAlmostEqual(expected, bundle["report"]["persistence"]["mae_seconds"])
        self.assertEqual(len(test), bundle["report"]["test_windows"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            model.save(bundle, path)
            with self.assertRaises(ValueError):
                model.load(path, "123")
            network, loaded = model.load(path, LINK)
            target, seconds = model.forecast(series, network, loaded)
            self.assertEqual(target, series.index[-1] + 3 * data.STEP)
            self.assertGreater(seconds, 0)


class DashboardTests(unittest.TestCase):
    def test_stale_feed_pauses_forecasts(self):
        with (patch("traffic.data.latest_feed_time", return_value=NOW),
              patch("traffic.data.history", return_value=[row(NOW.isoformat(), 65)])):
            app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any("Stale observations" in w.value for w in app.warning))
        self.assertEqual(len(app.metric), 1)
