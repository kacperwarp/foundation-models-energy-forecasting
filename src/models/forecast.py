"""Forecast any time series from a CSV file with one of the foundation models in fm_models.py.

The CSV needs a time column and a target column. Optional covariates:
  --past-cov    columns known only up to now (e.g. measured temperature),
  --future-cov  columns also known for the forecast period (e.g. a weather forecast, holiday flag). For these, the CSV
                must contain `horizon` extra rows after the last target value, with the target empty and the covariates filled.
Covariates work with chronos2, timesfm3 and timestral.

Usage:
    python src/models/forecast.py --csv data/pse_load.csv --target value --model chronos2 --horizon 24
    python src/models/forecast.py --csv my.csv --target load --future-cov temp_fcst,holiday --model timestral
Output: CSV with the forecast timestamps and one column per quantile (default q0.1, q0.5, q0.9).
"""
import argparse

import numpy as np
import pandas as pd

from fm_models import MODELS, load

COVARIATE_MODELS = {"chronos2", "chronos2small", "timesfm3", "timestral"}


def split_list(text):
    return [c.strip() for c in text.split(",") if c.strip()] if text else []


def main():
    ap = argparse.ArgumentParser(description="Forecast a series from a CSV file with a foundation model.")
    ap.add_argument("--csv", required=True, help="input CSV file")
    ap.add_argument("--target", required=True, help="column to forecast")
    ap.add_argument("--time-col", default=None, help="time column (default: the first column)")
    ap.add_argument("--model", default="chronos2", choices=sorted(MODELS), help="model key")
    ap.add_argument("--horizon", type=int, default=24, help="number of steps to forecast")
    ap.add_argument("--context", type=int, default=2048, help="number of past steps given to the model")
    ap.add_argument("--past-cov", default="", help="comma-separated covariates known only in the past")
    ap.add_argument("--future-cov", default="", help="comma-separated covariates also known for the forecast period")
    ap.add_argument("--quantiles", default="0.1,0.5,0.9", help="comma-separated quantile levels")
    ap.add_argument("--out", default="forecast.csv", help="output CSV file")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    time_col = args.time_col or df.columns[0]
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)
    past_cov, future_cov = split_list(args.past_cov), split_list(args.future_cov)
    if (past_cov or future_cov) and args.model not in COVARIATE_MODELS:
        raise SystemExit(f"{args.model} does not accept covariates; use one of: {', '.join(sorted(COVARIATE_MODELS))}")

    # history = everything up to the last known target value; rows after it are the forecast period
    last = df[args.target].last_valid_index()
    hist = df.loc[:last].tail(args.context)
    future = df.loc[last + 1:last + args.horizon]
    y = hist[args.target].interpolate(limit_direction="both").to_numpy(np.float32)    # fill gaps inside the history

    if future_cov and len(future) < args.horizon:
        raise SystemExit(f"--future-cov needs {args.horizon} rows after the last target value, the file has {len(future)}")
    if len(future) >= args.horizon:
        times = future[time_col].to_numpy()
    else:                                                    # no future rows: continue the time grid of the history
        freq = pd.infer_freq(hist[time_col].tail(50)) or (hist[time_col].iloc[-1] - hist[time_col].iloc[-2])
        times = pd.date_range(hist[time_col].iloc[-1], periods=args.horizon + 1, freq=freq)[1:]

    if past_cov or future_cov:
        fill = lambda s: s.interpolate(limit_direction="both").to_numpy(np.float32)
        context = {"target": y,
                   "past_covariates": {c: fill(hist[c]) for c in past_cov + future_cov},
                   "future_covariates": {c: fill(future[c]) for c in future_cov}}
    else:
        context = y

    levels = tuple(float(q) for q in split_list(args.quantiles))
    model = load(args.model, horizon=args.horizon, context=args.context, quantiles=levels)
    q = model.predict([context])[0]                          # (horizon, number of quantiles)
    out = pd.DataFrame(q.astype(float), columns=[f"q{l:g}" for l in levels])
    out.insert(0, time_col, times)
    out.to_csv(args.out, index=False)
    print(f"{model.title}: forecast of '{args.target}' for {args.horizon} steps from {pd.Timestamp(times[0])} -> {args.out}")
    print(out.head(min(6, args.horizon)).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
