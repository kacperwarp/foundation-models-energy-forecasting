"""Download hourly weather for 6 Polish cities from Open-Meteo: reanalysis and ECMWF IFS forecasts issued 24 h / 48 h earlier.

The forecasts come from the Previous Runs API, i.e. what was actually known in advance, so using them as
covariates does not leak future information.

Usage:   python src/data/fetch_weather.py [--start 2024-06-13] [--append]
Output:  data/weather_observed.csv, data/weather_forecast_d1.csv, data/weather_forecast_d2.csv
         (columns <city>_<variable> and mean_<variable>)
Weather data by Open-Meteo.com (CC BY 4.0).
"""
import argparse
import datetime as dt
import time
from pathlib import Path

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

# Cities spread across the country (latitude, longitude). Names without Polish characters because they become column names.
CITIES = {
    "warszawa": (52.23, 21.01),
    "gdansk": (54.35, 18.65),
    "wroclaw": (51.11, 17.04),
    "krakow": (50.06, 19.94),
    "poznan": (52.41, 16.93),
    "lodz": (51.76, 19.46),
}
VARIABLES = ["temperature_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m", "precipitation"]
FORECAST_MODEL = "ecmwf_ifs025"     # explicit model; "best_match" mixes models and was biased (+0.8 °C for Warsaw)
LEADS = (1, 2)                       # forecast lead in days: 1 = 24 h before, 2 = 48 h before
COMMON = dict(timezone="UTC", wind_speed_unit="ms")


def get_json(url, params, retries=6):
    """GET request with retries; on rate limiting (HTTP 429) it waits longer each time."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}: {r.text[:150]}, retrying ({attempt + 1}/{retries})")
        except requests.RequestException as e:
            print(f"  network error: {e}, retrying ({attempt + 1}/{retries})")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url} {params}")


def to_frame(payload):
    """Converts the API response (the 'hourly' dict) into a table with a UTC time index."""
    df = pd.DataFrame(payload["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"))
    return df.set_index("timestamp")


def fetch_city(url, lat, lon, start, end, hourly, extra, chunk_days):
    """Downloads one location in chunks of chunk_days days (shorter requests count less towards the rate limit)."""
    parts, d = [], start
    while d <= end:
        d2 = min(d + dt.timedelta(days=chunk_days - 1), end)
        params = dict(latitude=lat, longitude=lon, start_date=str(d), end_date=str(d2), hourly=",".join(hourly), **COMMON, **extra)
        parts.append(to_frame(get_json(url, params)))
        time.sleep(0.4)                                  # short pause to stay below the per-minute limit
        d = d2 + dt.timedelta(days=1)
    return pd.concat(parts)


def with_mean(per_city):
    """Joins the cities into one table <city>_<variable> and adds mean_<variable> columns (mean over cities)."""
    cols = {f"{city}_{v}": df[v] for city, df in per_city.items() for v in VARIABLES}
    out = pd.DataFrame(cols)
    for v in VARIABLES:
        out[f"mean_{v}"] = out[[f"{c}_{v}" for c in per_city]].mean(axis=1)
    return out


def append_start(path, default_start, overlap_days=7):
    """--append mode: from which date to download to complete the existing file. The overlap refreshes the latest
    observed values (the reanalysis is sometimes corrected later). Returns (start date, existing table)."""
    old = pd.read_csv(path, index_col=0, parse_dates=True)
    last_ok = old.dropna().index[-1]                     # last hour without missing values
    return max(default_start, (last_ok - pd.Timedelta(days=overlap_days)).date()), old


def save(df, path, old=None):
    if old is not None:
        df = df.combine_first(old)                       # freshly downloaded data take precedence, old values stay where new ones are missing
    df = df.asfreq("h")                                  # explicit gaps as NaN
    df.to_csv(path)
    n_nan = int(df.isna().any(axis=1).sum())
    print(f"Saved {path}: {len(df)} hours x {df.shape[1]} columns ({df.index[0]} -> {df.index[-1]} UTC), "
          f"hours with gaps: {n_nan}, size {Path(path).stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-06-13")      # PSE data start on 13.06 at 22:00 UTC
    ap.add_argument("--end", default=str(dt.date.today() - dt.timedelta(days=1)))
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--chunk-days", type=int, default=180, help="request chunk size (days)")
    ap.add_argument("--append", action="store_true",
                    help="add only the missing days to the existing files in --out-dir (instead of downloading the whole history)")
    args = ap.parse_args()
    start, end, out_dir = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end), Path(args.out_dir)

    def plan(path):
        """From when to download a file and which table is already saved (None when downloading from scratch)."""
        if args.append and path.exists():
            s, old = append_start(path, start)
            print(f"--append mode: {path.name}: downloading from {s}")
            return s, old
        return start, None

    # 1) observed weather
    path = out_dir / "weather_observed.csv"
    s, old = plan(path)
    observed = {}
    for city, (lat, lon) in CITIES.items():
        print(f"Observed weather: {city} {s} -> {end}")
        observed[city] = fetch_city(ARCHIVE_URL, lat, lon, s, end, VARIABLES, {}, args.chunk_days)
    save(with_mean(observed), path, old)

    # 2) forecasts issued 1 and 2 days earlier (Previous Runs); columns have the suffix _previous_dayN, which we strip
    for lead in LEADS:
        path = out_dir / f"weather_forecast_d{lead}.csv"
        s, old = plan(path)
        forecast = {}
        for city, (lat, lon) in CITIES.items():
            print(f"Forecast {FORECAST_MODEL}, day {lead}: {city}")
            names = [f"{v}_previous_day{lead}" for v in VARIABLES]
            df = fetch_city(PREVIOUS_RUNS_URL, lat, lon, s, end, names, {"models": FORECAST_MODEL}, args.chunk_days)
            forecast[city] = df.rename(columns=lambda c: c.replace(f"_previous_day{lead}", ""))
        save(with_mean(forecast), path, old)


if __name__ == "__main__":
    main()
