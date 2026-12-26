"""Chronological holdout and per-link PyTorch regression."""
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import torch
from torch import nn

from .data import STEP

LOOKBACK = 12
HORIZON = 3


def make_model():
    return nn.Sequential(nn.Linear(LOOKBACK * 2, 32), nn.ReLU(), nn.Linear(32, 1))


def window_features(series):
    observed = series.notna()
    filled = series.ffill(limit=2)
    for i in range(LOOKBACK - 1, len(series)):
        if not observed.iloc[i]:
            continue
        start = i + 1 - LOOKBACK
        window = filled.iloc[start:i + 1]
        if window.notna().all():
            yield i, window.to_list(), observed.iloc[start:i + 1].astype(float).to_list()


def examples(series):
    for i, values, observed in window_features(series):
        target = i + HORIZON
        if target < len(series) and pd.notna(series.iloc[target]):
            yield (series.index[i], series.index[target], values, observed, float(series.iloc[target]))


def split(series):
    boundary = series.index[int(len(series) * 0.8)] if len(series) else None
    train, test = [], []
    for row in examples(series):
        if row[1] < boundary:
            train.append(row)
        elif row[0] >= boundary:
            test.append(row)
    if len(train) < 40 or len(test) < 10:
        raise ValueError(
            f"Insufficient history: {len(train)} train and {len(test)} test windows; "
            "need at least 40 and 10. Use a longer link history or a historical CSV."
        )
    return boundary, train, test


def features(values, observed, mean, scale):
    return torch.cat(((torch.tensor(values, dtype=torch.float32) - mean) / scale,
                      torch.tensor(observed, dtype=torch.float32)), dim=-1)


def errors(predicted, actual):
    residual = predicted - actual
    return {"mae_seconds": residual.abs().mean().item(),
            "rmse_seconds": math.sqrt(residual.square().mean().item())}


def fit(series, link, epochs=30):
    if epochs < 1:
        raise ValueError("Epochs must be positive.")
    boundary, train, test = split(series)
    torch.manual_seed(42)
    _, _, values, masks, targets = zip(*train)
    values_tensor = torch.tensor(values, dtype=torch.float32)
    mean = values_tensor.mean().item()
    scale = max(1.0, values_tensor.std(unbiased=False).item())
    x = features(values, masks, mean, scale)
    y = (torch.tensor(targets, dtype=torch.float32) - mean) / scale
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.SmoothL1Loss()
    for _ in range(epochs):
        for batch in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            loss = loss_fn(model(x[batch]).squeeze(-1), y[batch])
            loss.backward()
            optimizer.step()

    _, _, values, masks, targets = zip(*test)
    actual = torch.tensor(targets, dtype=torch.float32)
    model.eval()
    with torch.inference_mode():
        prediction = (model(features(values, masks, mean, scale)).squeeze(-1)
                      * scale + mean).clamp(1, 86400)
    baseline = torch.tensor([row[-1] for row in values], dtype=torch.float32)
    report = {
        "link_id": link,
        "horizon_minutes": int(HORIZON * STEP.total_seconds() / 60),
        "history_bins": len(series),
        "observed_bins": int(series.notna().sum()),
        "split_utc": boundary.isoformat(),
        "train_windows": len(train),
        "test_windows": len(test),
        "first_test_target_utc": test[0][1].isoformat(),
        "last_test_target_utc": test[-1][1].isoformat(),
        "pytorch": errors(prediction, actual),
        "persistence": errors(baseline, actual),
    }
    return {"version": 1, "link_id": link, "mean": mean, "scale": scale,
            "state_dict": model.state_dict(), "report": report}


def save(bundle, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(bundle, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path, link):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("version") != 1 or bundle.get("link_id") != link:
        raise ValueError("Checkpoint version or link does not match.")
    model = make_model()
    model.load_state_dict(bundle["state_dict"])
    return model.eval(), bundle


def forecast(series, model, bundle):
    recent = series.tail(LOOKBACK + 2)
    candidate = next((row for row in window_features(recent) if row[0] == len(recent) - 1), None)
    if candidate is None:
        return None
    i, values, masks = candidate
    mean, scale = bundle["mean"], bundle["scale"]
    with torch.inference_mode():
        estimate = (model(features(values, masks, mean, scale)).item() * scale + mean)
    return recent.index[i] + HORIZON * STEP, min(86400, max(1, estimate))
