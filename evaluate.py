"""Reproducible one-step evaluation from a local CSV. No model downloads."""
from argparse import ArgumentParser
from datetime import date
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import csv
import json
import math


def read_series(path, column):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            day = date.fromisoformat(row["Date"])
            close = float(row[column])
            if not math.isfinite(close) or close <= 0:
                raise ValueError("Close must be positive and finite")
            if rows and day <= rows[-1][0]:
                raise ValueError("Dates must be unique and strictly increasing")
            rows.append((day, close))
    return rows


def walk(rows, warmup=100):
    """Expand the training prefix, fitting next change on previous change."""
    if not 3 <= warmup < len(rows):
        raise ValueError("Need at least three observations and one test target")
    changes = [b[1] - a[1] for a, b in zip(rows, rows[1:])]
    # Online centered sums for a regression with intercept.
    mean_x = mean_y = sxx = sxy = 0.0
    for i in range(2, len(rows) - 1):
        # By the close at i we have observed the move from i-1 to i.
        x, y = changes[i-2], changes[i-1]
        dx = x - mean_x
        mean_x += dx / (i-1)
        mean_y += (y - mean_y) / (i-1)
        sxx += dx * (x - mean_x)
        sxy += dx * (y - mean_y)
        if i + 1 < warmup:
            continue
        slope = sxy / sxx if sxx > 0 else 0.0
        estimate = rows[i][1] + mean_y + slope * (y - mean_x)
        yield dict(origin=rows[i][0].isoformat(), target=rows[i+1][0].isoformat(),
                   persistence=rows[i][1], linear=estimate, observed=rows[i+1][1])


def summarize(records):
    stats = dict(first_target=records[0]["target"], last_target=records[-1]["target"],
                 forecasts=len(records))
    for model in ("persistence", "linear"):
        errors = [r[model] - r["observed"] for r in records]
        stats[model] = dict(mae=round(fmean(map(abs, errors)), 6),
                            rmse=round(math.sqrt(fmean(e*e for e in errors)), 6))
    return stats


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--column", default="Close")
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()
    rows = read_series(args.csv, args.column)
    print(json.dumps(dict(sha256=sha256(args.csv.read_bytes()).hexdigest(),
                          column=args.column, observations=len(rows), warmup=args.warmup,
                          **summarize(list(walk(rows, args.warmup)))), indent=2))
