"""Download hourly output of the Danish offshore wind farms from the ENTSO-E Transparency Platform (report 16.1.A).

Needs an API token in .env (ENTSOE_API_TOKEN=...). The API serves one day per request (~15 s), so days are fetched
in parallel and finished months are cached in data/raw/entsoe_api/.

Usage:   python src/data/fetch_entsoe_units.py [--start 2025-07-01] [--units all] [--append]
Output:  data/dk_farms_generation_entsoe.csv  (timestamp UTC, one column per unit, e.g. DK_KF_AB_GU = Kriegers Flak)
"""
import argparse
import datetime as dt
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

URL = "https://web-api.tp.entsoe.eu/api"
# Report 16.1.A is published per control area, not per bidding zone DK1/DK2:
# "DK" = the Energinet area (all of Denmark, incl. Kriegers Flak and Rødsand 2 in the Baltic, and Horns Rev, Anholt, Vesterhav)
AREAS = {"DK": "10Y1001A1001A796", "PL": "10YPL-AREA-----S"}
WIND_TYPES = {"B18": "offshore wind", "B19": "onshore wind"}
# curveType A03: a missing point means "same value as the previous one" (handled in parse)
RES = {"PT15M": 15, "PT30M": 30, "PT60M": 60}
CACHE = "data/raw/entsoe_api"                          # downloaded months (csv.gz), so they are not downloaded twice


def get_day(token, area, day, retries=8):
    """XML with unit output for the area for one day (UTC); None when there are no data."""
    d0 = dt.datetime.combine(day, dt.time())
    params = {"securityToken": token, "documentType": "A73", "processType": "A16", "in_Domain": AREAS[area],
              "periodStart": d0.strftime("%Y%m%d%H%M"), "periodEnd": (d0 + dt.timedelta(days=1)).strftime("%Y%m%d%H%M")}
    for attempt in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=120)
            if r.status_code == 200:
                return r.text
            if "<code>999</code>" in r.text or "No matching data" in r.text:
                return None
            if r.status_code == 401:
                raise SystemExit("HTTP 401: invalid token or API access not yet activated")
            print(f"  HTTP {r.status_code}, retrying ({attempt + 1}/{retries})")
        except requests.RequestException as e:
            print(f"  network error: {type(e).__name__}, retrying ({attempt + 1}/{retries})")
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"download failed: {area} {day}")


def parse(xml, area):
    """XML -> records (period start UTC, EIC code, name, type, MW); wind units only."""
    root = ET.fromstring(xml)
    ns = {"n": root.tag.split("}")[0].strip("{")}
    rows = []
    for ts in root.findall("n:TimeSeries", ns):
        psr = ts.find("n:MktPSRType", ns)
        ptype = psr.findtext("n:psrType", namespaces=ns)
        if ptype not in WIND_TYPES:
            continue
        res = psr.find("n:PowerSystemResources", ns)
        code, name = res.findtext("n:mRID", namespaces=ns), res.findtext("n:name", namespaces=ns)
        for per in ts.findall("n:Period", ns):
            start = pd.Timestamp(per.findtext("n:timeInterval/n:start", namespaces=ns)).tz_localize(None)
            end = pd.Timestamp(per.findtext("n:timeInterval/n:end", namespaces=ns)).tz_localize(None)
            step = RES[per.findtext("n:resolution", namespaces=ns)]
            pts = {int(p.findtext("n:position", namespaces=ns)): float(p.findtext("n:quantity", namespaces=ns))
                   for p in per.findall("n:Point", ns)}
            n = int((end - start) / pd.Timedelta(minutes=step))
            last = None
            for i in range(1, n + 1):                        # A03 compression: missing position = previous value
                last = pts.get(i, last)
                rows.append((start + pd.Timedelta(minutes=step * (i - 1)), code, name, area, ptype, last))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", default="DK", help="comma-separated areas: " + ",".join(AREAS))
    ap.add_argument("--units", default="DK_KF_AB_GU,Roedsand 2",
                    help="comma-separated unit names (DK_KF_AB_GU = Kriegers Flak) or all")
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--end", default=str(dt.date.today() - dt.timedelta(days=1)))
    ap.add_argument("--out", default="data/dk_farms_generation_entsoe.csv")
    ap.add_argument("--workers", type=int, default=8, help="number of days fetched in parallel (API limit: 400 requests/min)")
    ap.add_argument("--append", action="store_true", help="add the missing days (with a 3-day margin)")
    args = ap.parse_args()

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    token = os.environ.get("ENTSOE_API_TOKEN")
    if not token:
        raise SystemExit("ENTSOE_API_TOKEN missing: put ENTSOE_API_TOKEN=... in .env in the repository root")

    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    old = None
    if args.append and Path(args.out).exists():
        old = pd.read_csv(args.out, index_col=0, parse_dates=True)
        start = max(start, (old.dropna(how="all").index[-1] - pd.Timedelta(days=3)).date())
        print(f"--append mode: downloading from {start}")

    # Download month by month. Every complete, finished month is saved in CACHE; after an interruption (e.g. a server error)
    # a rerun skips the finished months. The current (incomplete) month is always downloaded again.
    cache_dir = Path(CACHE); cache_dir.mkdir(parents=True, exist_ok=True)
    cols = ["start", "code", "name", "area", "type", "mw"]
    parts, empty = [], []
    for area in args.areas.split(","):
        m = start.replace(day=1)
        while m <= end:
            m_end = (pd.Timestamp(m) + pd.offsets.MonthEnd(0)).date()
            f = cache_dir / f"{area}_{m:%Y-%m}.csv.gz"
            full = m_end < dt.date.today()                    # finished month: can be cached
            if f.exists() and full:
                part = pd.read_csv(f, parse_dates=["start"])
                print(f"  {area} {m:%Y-%m}: from cache ({len(part)} records)")
            else:
                # one request takes about 15 s on the ENTSO-E side, so the days of a month are fetched in parallel (--workers at once)
                days = [m + dt.timedelta(days=i) for i in range((min(m_end, end) - m).days + 1)]
                with ThreadPoolExecutor(args.workers) as ex:
                    xmls = list(ex.map(lambda day: get_day(token, area, day), days))
                rows = []
                for day, xml in zip(days, xmls):
                    if xml is None:
                        empty.append(f"{area} {day}")
                    else:
                        rows.extend(parse(xml, area))
                part = pd.DataFrame(rows, columns=cols)
                if full and days[-1] == m_end:                # whole month downloaded -> save to disk
                    part.to_csv(f, index=False)
                print(f"  {area} {m:%Y-%m}: downloaded {len(part)} records")
            parts.append(part[(part["start"] >= pd.Timestamp(start)) & (part["start"] < pd.Timestamp(end) + pd.Timedelta(days=1))])
            m = m_end + dt.timedelta(days=1)
    if empty:
        print(f"Days without data ({len(empty)}): {', '.join(empty[:10])}{' ...' if len(empty) > 10 else ''}")

    df = pd.concat(parts, ignore_index=True)
    if args.units != "all":                                  # the API returns the whole area at once; keep the selected units
        df = df[df["name"].isin(args.units.split(","))]

    # hourly mean of each unit
    df["hour"] = df["start"].dt.floor("h")
    g = df.groupby(["hour", "name"])["mw"]
    hourly = g.mean().unstack()
    hourly.index.name = "timestamp"
    if old is not None:
        hourly = hourly.combine_first(old)
    hourly = hourly.sort_index().asfreq("h")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(args.out)
    print(f"Saved {args.out}: {len(hourly)} hours x {hourly.shape[1]} units "
          f"({hourly.index[0]} -> {hourly.index[-1]} UTC); units: {', '.join(hourly.columns)}")


if __name__ == "__main__":
    main()
