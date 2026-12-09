"""Download hourly Polish power demand and the PSE day-ahead forecast from the PSE API (kse-load).

Usage:   python src/data/fetch_pse_demand.py [--start 2024-06-14] [--end YYYY-MM-DD] [--append]
Output:  data/pse_load.csv  (timestamp UTC, value = actual demand [MW], load_fcst_pse = PSE forecast [MW])
"""
import argparse
import datetime as dt
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.raporty.pse.pl/api/kse-load"


def get_json(url, params=None, retries=5):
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


def fetch_range(start: dt.date, end: dt.date) -> list:
    """Fetches records for business_date in [start, end], following nextLink."""
    flt = f"business_date ge '{start}' and business_date le '{end}'"
    data = get_json(URL, params={"$filter": flt})
    rows = list(data.get("value", []))
    while data.get("nextLink"):
        data = get_json(data["nextLink"])
        rows.extend(data.get("value", []))
    return rows


def to_hourly(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("the API returned 0 records for this range")
    end_utc = pd.to_datetime(df["dtime_utc"])         # dtime_utc is the END of the 15-minute period
    df["start_utc"] = end_utc - pd.Timedelta(minutes=15)
    df = df.drop_duplicates("start_utc").sort_values("start_utc")
    df["hour"] = df["start_utc"].dt.floor("h")
    g = df.groupby("hour")
    out = pd.DataFrame({
        "value": g["load_actual"].mean(),
        "load_fcst_pse": g["load_fcst"].mean(),
        "n": g["load_actual"].count(),
    })
    out.loc[out["n"] < 4, ["value", "load_fcst_pse"]] = float("nan")  # incomplete hour
    out.index.name = "timestamp"
    return out.drop(columns="n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-06-14")
    ap.add_argument("--end", default=str(dt.date.today() - dt.timedelta(days=1)))
    ap.add_argument("--out", default="data/pse_load.csv")
    ap.add_argument("--chunk-days", type=int, default=31, help="request chunk size (days)")
    ap.add_argument("--append", action="store_true",
                    help="add only the missing days to the existing --out file (instead of downloading the whole history)")
    args = ap.parse_args()

    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    old = None
    if args.append and Path(args.out).exists():
        # Append mode: read the existing file and download only the missing days (with a 3-day margin for possible PSE corrections).
        old = pd.read_csv(args.out, parse_dates=["timestamp"], index_col="timestamp")
        last_ok = old["value"].dropna().index[-1]
        start = max(start, (last_ok - pd.Timedelta(days=3)).date())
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
        hourly = hourly.combine_first(old)   # freshly downloaded data take precedence, old values stay where new ones are missing
    hourly = hourly.asfreq("h")  # explicit gaps as NaN
    n_nan = int(hourly["value"].isna().sum())
    print(f"\nHours: {len(hourly)} ({hourly.index[0]} -> {hourly.index[-1]} UTC), missing: {n_nan}")
    print(hourly["value"].describe().round(1).to_string())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(args.out)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
