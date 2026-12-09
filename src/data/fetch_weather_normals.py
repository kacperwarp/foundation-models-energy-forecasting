"""Download daily mean temperature 1991-2020 for the same 6 cities (Open-Meteo reanalysis), used for the climate normal.

Usage:   python src/data/fetch_weather_normals.py
Output:  data/weather_daily_1991_2020.csv  (date, mean_temperature [°C])
Weather data by Open-Meteo.com (CC BY 4.0).
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CITIES = {"warszawa": (52.23, 21.01), "gdansk": (54.35, 18.65), "wroclaw": (51.11, 17.04),
          "krakow": (50.06, 19.94), "poznan": (52.41, 16.93), "lodz": (51.76, 19.46)}       # the same cities as in fetch_weather.py
CHUNKS = [("1991-01-01", "2000-12-31"), ("2001-01-01", "2010-12-31"), ("2011-01-01", "2020-12-31")]   # 10-year chunks


def get_json(params, retries=6):
    """GET request with retries; on rate limiting (HTTP 429) it waits longer each time."""
    for attempt in range(retries):
        try:
            r = requests.get(ARCHIVE_URL, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}: {r.text[:150]}, retrying ({attempt + 1}/{retries})")
        except requests.RequestException as e:
            print(f"  network error: {e}, retrying ({attempt + 1}/{retries})")
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"download failed: {params}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/weather_daily_1991_2020.csv")
    args = ap.parse_args()
    per_city = {}
    for city, (lat, lon) in CITIES.items():
        parts = []
        for a, b in CHUNKS:
            print(f"{city}: {a} -> {b}")
            d = get_json(dict(latitude=lat, longitude=lon, start_date=a, end_date=b, daily="temperature_2m_mean", timezone="Europe/Warsaw"))
            parts.append(pd.Series(d["daily"]["temperature_2m_mean"], index=pd.to_datetime(d["daily"]["time"])))
            time.sleep(1.0)                                   # pause to stay below the request limit
        per_city[city] = pd.concat(parts)
    df = pd.DataFrame(per_city)
    out = pd.DataFrame({"mean_temperature": df.mean(axis=1)})  # plain mean over the 6 cities
    out.index.name = "date"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out)
    print(f"Saved {args.out}: {len(out)} days ({out.index[0]:%Y-%m-%d} -> {out.index[-1]:%Y-%m-%d}), missing: {int(out.isna().sum().iloc[0])}")


if __name__ == "__main__":
    main()
