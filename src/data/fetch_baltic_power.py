"""Download Baltic Power offshore wind farm data: 15-minute output (PSE gen-jw, unit BPR_4P01),
national wind curtailment (PSE poze-redoze) and weather at the farm (Open-Meteo, same format as fetch_farm_weather.py).

PSE publishes only the total farm output (no available capacity), and a missing record means missing data, not zero.

Usage:   python src/data/fetch_baltic_power.py [--start 2026-06-01] [--append]
Output:  data/baltic_power_15min.csv, data/baltic_power_weather.csv
"""
import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from fetch_pse_renewables import get_json                       # GET with retries (PSE API)
from fetch_weather import ARCHIVE_URL, PREVIOUS_RUNS_URL, FORECAST_MODEL, fetch_city

PSE = "https://api.raporty.pse.pl/api/"
RESOURCE = "BPR_4P01"                                          # Baltic Power unit code in PSE reports
LAT, LON = 55.04, 17.70                                        # centre of the farm area (about 23 km off Choczewo)
# Weather variables: wind near hub height (V236: about 140 m; ECMWF in Open-Meteo provides 10 m and 100 m),
# direction (wake losses), temperature and pressure (air density)
WEATHER_VARS = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "temperature_2m", "pressure_msl"]


def fetch_pse(report, start, end, extra_filter="", chunk_days=31):
    """PSE report records for business_date in [start, end], in chunks of chunk_days days, following nextLink."""
    rows, d = [], start
    while d <= end:
        d2 = min(d + dt.timedelta(days=chunk_days - 1), end)
        flt = f"business_date ge '{d}' and business_date le '{d2}'" + extra_filter
        data = get_json(PSE + report, params={"$filter": flt})
        part = list(data.get("value", []))
        while data.get("nextLink"):
            data = get_json(data["nextLink"])
            part.extend(data.get("value", []))
        print(f"  {report} {d} -> {d2}: {len(part)} records")
        rows.extend(part)
        d = d2 + dt.timedelta(days=1)
    return pd.DataFrame(rows)


def quarter_index(df):
    """Index: start of the quarter-hour in UTC (no time zone); duplicates (e.g. corrections) are dropped, keeping the latest publication."""
    df = df.copy()
    df["start_utc"] = pd.to_datetime(df["dtime_utc"]) - pd.Timedelta(minutes=15)
    if "publication_ts_utc" in df:
        df = df.sort_values("publication_ts_utc")
    return df.drop_duplicates("start_utc", keep="last").set_index("start_utc").sort_index()


def fetch_power(start, end):
    """Baltic Power output [MW] every 15 min + wind curtailment in the Polish system."""
    gen = fetch_pse("gen-jw", start, end, extra_filter=f" and resource_code eq '{RESOURCE}'")
    if gen.empty:
        raise RuntimeError("gen-jw returned no Baltic Power records in this range")
    print("  operating modes in the data:", gen["operating_mode"].value_counts().to_dict())
    power = quarter_index(gen)["value"].astype(float).rename("power")
    red = fetch_pse("poze-redoze", start, end)
    red = quarter_index(red)[["wi_red_balance", "wi_red_network"]].astype(float)
    out = pd.concat([power, red], axis=1)
    # full 15-minute grid from the first to the last day: missing quarter-hours become explicit NaN
    grid = pd.date_range(out.index.min().floor("D"), out.index.max().ceil("D") - pd.Timedelta(minutes=15), freq="15min")
    out = out.reindex(grid)
    out.index.name = "timestamp"
    return out


def fetch_weather_point(start, end):
    """Reanalysis (obs_) and ECMWF forecasts issued 24 h (d1_) and 48 h (d2_) earlier, at the farm location."""
    parts = {"obs": fetch_city(ARCHIVE_URL, LAT, LON, start, end, WEATHER_VARS, {}, 180)}
    for lead in (1, 2):
        v = [f"{x}_previous_day{lead}" for x in WEATHER_VARS]
        df = fetch_city(PREVIOUS_RUNS_URL, LAT, LON, start, end, v, {"models": FORECAST_MODEL}, 180)
        parts[f"d{lead}"] = df.rename(columns=dict(zip(v, WEATHER_VARS)))
    out = pd.concat({k: df[WEATHER_VARS] for k, df in parts.items()}, axis=1)
    out.columns = [f"{p}_{v}" for p, v in out.columns]
    out.index.name = "timestamp"
    return out


def save(df, path, old, freq):
    if old is not None:
        df = df.combine_first(old)                               # freshly downloaded data take precedence
    df = df.sort_index().asfreq(freq)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"Saved {path}: {len(df)} rows ({df.index[0]} -> {df.index[-1]} UTC), missing: {df.isna().sum().to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-06-01")              # first power from the farm: July 2026
    ap.add_argument("--end", default=str(dt.date.today() - dt.timedelta(days=1)))
    ap.add_argument("--out-power", default="data/baltic_power_15min.csv")
    ap.add_argument("--out-weather", default="data/baltic_power_weather.csv")
    ap.add_argument("--append", action="store_true", help="add only the missing days (with a 3-day margin for corrections)")
    args = ap.parse_args()
    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)

    old_p = old_w = None
    s_p = s_w = start
    if args.append and Path(args.out_power).exists():
        old_p = pd.read_csv(args.out_power, index_col=0, parse_dates=True)
        s_p = max(start, (old_p["power"].dropna().index[-1] - pd.Timedelta(days=3)).date())
    if args.append and Path(args.out_weather).exists():
        old_w = pd.read_csv(args.out_weather, index_col=0, parse_dates=True)
        s_w = max(start, (old_w.dropna().index[-1] - pd.Timedelta(days=7)).date())

    print(f"Baltic Power output and curtailment: {s_p} -> {end}")
    save(fetch_power(s_p, end), args.out_power, old_p, "15min")
    print(f"Weather at the farm location ({LAT}, {LON}): {s_w} -> {end}")
    save(fetch_weather_point(s_w, end), args.out_weather, old_w, "h")


if __name__ == "__main__":
    main()
