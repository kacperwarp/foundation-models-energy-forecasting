"""Download weather at the Danish farm locations (Kriegers Flak, Rødsand 2) from Open-Meteo:
reanalysis (obs_) and ECMWF IFS forecasts issued 24 h (d1_) and 48 h (d2_) earlier.

Usage:   python src/data/fetch_farm_weather.py [--start 2025-07-01]
Output:  data/dk_farms_weather.csv  (columns <farm>_<obs|d1|d2>_<variable>)
Weather data by Open-Meteo.com (CC BY 4.0).
"""
import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from fetch_weather import ARCHIVE_URL, PREVIOUS_RUNS_URL, FORECAST_MODEL, fetch_city
from fetch_baltic_power import WEATHER_VARS

# Farm centres (approximate; the ECMWF grid is about 25 km, so a few km of accuracy is enough)
FARMS = {
    "kriegers_flak": (55.03, 12.95),   # about 15-40 km east of Møn, on the border with German and Swedish waters
    # Rødsand 2 lies at about 54.56 N 11.55 E, but for that point Open-Meteo picks an ECMWF grid cell on land (Lolland, 54.75 N):
    # 10 m wind of about 4 m/s and heat up to 31°C. We take a point slightly to the south that falls into a sea cell (54.5 N 11.5 E).
    "rodsand2": (54.45, 11.50),
}


def fetch_point(lat, lon, start, end):
    """Reanalysis + forecasts issued 24 h and 48 h earlier at one point: columns <obs|d1|d2>_<variable>."""
    parts = {"obs": fetch_city(ARCHIVE_URL, lat, lon, start, end, WEATHER_VARS, {}, 180)}
    for lead in (1, 2):
        v = [f"{x}_previous_day{lead}" for x in WEATHER_VARS]
        df = fetch_city(PREVIOUS_RUNS_URL, lat, lon, start, end, v, {"models": FORECAST_MODEL}, 180)
        parts[f"d{lead}"] = df.rename(columns=dict(zip(v, WEATHER_VARS)))
    out = pd.concat({k: df[WEATHER_VARS] for k, df in parts.items()}, axis=1)
    out.columns = [f"{p}_{v}" for p, v in out.columns]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-07-01")
    ap.add_argument("--end", default=str(dt.date.today() - dt.timedelta(days=1)))
    ap.add_argument("--out", default="data/dk_farms_weather.csv")
    args = ap.parse_args()
    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    frames = []
    for name, (lat, lon) in FARMS.items():
        print(f"{name} ({lat}, {lon}): {start} -> {end}")
        frames.append(fetch_point(lat, lon, start, end).add_prefix(f"{name}_"))
    out = pd.concat(frames, axis=1).asfreq("h")
    out.index.name = "timestamp"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out)
    print(f"Saved {args.out}: {len(out)} hours x {out.shape[1]} columns, missing: {int(out.isna().sum().sum())}")


if __name__ == "__main__":
    main()
