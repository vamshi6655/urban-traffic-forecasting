"""Train from NYC DOT history or a local export."""
import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from .data import DEFAULT_LINK, STEP, FeedError, aggregate, clean, history, read_csv, valid_link
from .model import fit, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--link", default=DEFAULT_LINK)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    try:
        link = valid_link(args.link)
        now = datetime.now(UTC)
        rows = read_csv(args.csv) if args.csv else history(link, args.days)
        series = aggregate(clean(rows, link, now))
        series = series[series.index <= now]
        bundle = fit(series, link, args.epochs)
        report = bundle["report"]
        report.update(source=str(args.csv) if args.csv else "NYC DOT i4gi-tjb9",
                      first_bin_utc=series.index[0].isoformat(),
                      last_bin_utc=series.index[-1].isoformat(),
                      epochs=args.epochs, seed=42, bin_minutes=int(STEP.total_seconds() / 60))
        path = args.output_dir / f"{link}.pt"
        save(bundle, path)
        print(json.dumps(report, indent=2))
    except (FeedError, OSError, ValueError) as exc:
        parser.exit(1, f"Training stopped: {exc}\n")


if __name__ == "__main__":
    main()
