"""Download hourly national solar (pv) and wind (wi) generation in Poland from the PSE API (his-wlk-cal).

Usage:   python src/data/fetch_pse_renewables.py [--append]
Output:  data/pse_renewables.csv  (timestamp UTC, pv, wi [MW])
"""
import argparse
import datetime as dt
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.raporty.pse.pl/api/his-wlk-cal"
FIELDS = ["pv", "wi"]


def get_json(url, params=None, retries=5):
    """GET request with retries on network errors and rate limits."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}, retrying ({attempt + 1}/{retries})")
        except requests.RequestException as e:
            print(f"  network error: {e}, retrying ({attempt + 1}/{retries})")
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url} {params}")


def fetch_range(start, end):
    """Fetches records for business_date in [start, end], following nextLink."""
    flt = f"business_date ge '{start}' and business_date le '{end}'"
    data = get_json(URL, params={"$filter": flt})
    rows = list(data.get("value", []))
    while data.get("nextLink"):
        data = get_json(data["nextLink"])
        rows.extend(data.get("value", []))
    return rows


def to_hourly(rows):
    """15-minute records -> hourly means of pv and wi (UTC)."""
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("the API returned 0 records for this range")
    df["start_utc"] = pd.to_datetime(df["dtime_utc"]) - pd.Timedelta(minutes=15)   # dtime_utc is the END of the period
    df = df.drop_duplicates("start_utc").sort_values("start_utc")
    df["hour"] = df["start_utc"].dt.floor("h")
    g = df.groupby("hour")
    out = pd.DataFrame({f: g[f].mean() for f in FIELDS})
    out.loc[g[FIELDS[0]].count() < 4, FIELDS] = float("nan")   # incomplete hour
    out.index.name = "timestamp"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-06-14")                  # PSE API v2 covers data from 2024-06-14
    ap.add_argument("--end", default=str(dt.date.today() - dt.timedelta(days=1)))
    ap.add_argument("--out", default="data/pse_renewables.csv")
    ap.add_argument("--chunk-days", type=int, default=31, help="request chunk size (days)")
    ap.add_argument("--append", action="store_true", help="add only the missing days to the existing file")
    args = ap.parse_args()

    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    old = None
    if args.append and Path(args.out).exists():
        old = pd.read_csv(args.out, parse_dates=["timestamp"], index_col="timestamp")
        last_ok = old.dropna().index[-1]
        start = max(start, (last_ok - pd.Timedelta(days=3)).date())      # 3-day margin for possible PSE corrections
        print(f"--append mode: last complete hour in the file is {last_ok} UTC, downloading from {start}")

    all_rows, d = [], start
    while d <= end:
        d2 = min(d + dt.timedelta(days=args.chunk_days - 1), end)
        print(f"Downloading {d} -> {d2} ...")
        rows = fetch_range(d, d2)
        print(f"  records: {len(rows)}")
        all_rows.extend(rows)
        d = d2 + dt.timedelta(days=1)

    hourly = to_hourly(all_rows)
    if old is not None:
        hourly = hourly.combine_first(old)                               # freshly downloaded data take precedence
    hourly = hourly.asfreq("h")                                          # explicit gaps as NaN
    print(f"\nHours: {len(hourly)} ({hourly.index[0]} -> {hourly.index[-1]} UTC), missing: {int(hourly.isna().any(axis=1).sum())}")
    print(hourly.describe().round(1).to_string())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(args.out)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
