# NYC traffic forecasting

Forecast the travel time for one NYC DOT road segment 15 minutes after the latest completed five-minute observation interval. The Streamlit dashboard shows recent observations, a persistence forecast, the PyTorch forecast when trained weights are available, and measured holdout errors. Each model is specific to one road segment. The default example is link `4616197` (SIE E South Avenue to Richmond Avenue).

## Setup

Use Python 3.12. Run these commands from the project directory in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, substitute `.venv/bin/python`. CPU inference and training are supported. Public API access does not require an account. If you already have a Socrata app token, the client reads it from the optional `NYC_APP_TOKEN` environment variable.

## Train and evaluate

```powershell
.\.venv\Scripts\python.exe -m traffic.train --link 4616197 --days 14
```

The command fetches up to 14 days of history ending at the latest source record for this link. It prints the measured MAE and RMSE in seconds, both sample counts, the UTC split and holdout dates, and the data source. It saves weights and the same metrics in `artifacts/4616197.pt`. Restart or refresh the dashboard to use the checkpoint. The dashboard resolves `artifacts` from its working directory. Set `TRAFFIC_ARTIFACT_DIR` if you use a different training output directory. Load checkpoints you created or trust.

If the API has insufficient history, training exits with the usable window counts. You can also use a historical CSV export containing this link.

```powershell
.\.venv\Scripts\python.exe -m traffic.train --link 4616197 --csv data/nyc-dot-history.csv
```

CSV fields are `link_id`, `data_as_of`, and `travel_time` in seconds. An optional `link_name` can be present. The CSV path supports offline training and evaluation. The dashboard uses the public feed for observations.

## How the forecast works

- Interpret floating API timestamps as New York local time, then convert to UTC. Drop ambiguous or nonexistent DST times unless the timestamp includes an offset. Discard malformed or future timestamps, missing or non-finite travel times, and values outside (0, 86,400] seconds.
- Collapse duplicate instants by median, then take the median in each completed five-minute interval `(t−5 min, t]`. Preserve empty intervals. Carry forward up to two consecutive missing historical bins and include an observed/imputed indicator. Require a measured value at both the forecast origin and target when scoring.
- Feed the last 12 bins and their indicators to a two-layer PyTorch regressor. Predict the target three bins ahead. Persistence predicts that target using the measured travel time at the same origin.
- Split the grid chronologically at 80%. Fit normalization and model weights on training windows with targets strictly before the split. Evaluate only origins at or after the split. Holdout windows can use earlier observed history because those readings would already be available at prediction time. Both methods are scored on exactly the same eligible targets. The fixed training seed is 42.
- Warn when the latest feed or link reading exceeds the freshness threshold (20 minutes by default), when timestamps are unavailable, or when the issued forecast would refer to a time that has already passed. API results are cached for 90 seconds. Use **Refresh feed** to recheck immediately.

Missing intervals and uneven detector coverage reduce the number of eligible forecasts. Holdout errors apply to the selected link, dates, and usable windows. They do not establish performance on other links or during outages.

## Measured NYC example

The 14-day API run for link 4616197 used 3,205 training windows and 776 matched holdout forecasts. Holdout targets ran from December 8, 2026 at 23:20 UTC through December 11, 2026 at 18:15 UTC.

| Method | MAE (seconds) | RMSE (seconds) |
| --- | ---: | ---: |
| PyTorch | 7.4345 | 12.6504 |
| Persistence | 7.4394 | 13.4230 |

MAE was effectively tied on this holdout. PyTorch reduced RMSE by about 0.77 seconds. The latest timestamp the feed returned during the run was December 11, 2026 at 18:13:17 UTC.

## Data source

City of New York Department of Transportation. [NYC Open Data dataset](https://data.cityofnewyork.us/d/i4gi-tjb9) · [JSON endpoint](https://data.cityofnewyork.us/resource/i4gi-tjb9.json) · [Detector metadata](https://www.nyc.gov/html/dot/downloads/pdf/metadata-trafficspeeds.pdf).
