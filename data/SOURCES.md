# Data sources

Only `dk_farms_generation_entsoe.csv` is stored in the repository, because downloading it requires an ENTSO-E API token.
All other files are created by the scripts in `src/data/` from free APIs without a key.

| File | Content | Source | Script |
|---|---|---|---|
| `dk_farms_generation_entsoe.csv` (included) | Hourly output [MW] of 9 Danish offshore wind farms (Kriegers Flak = `DK_KF_AB_GU`, Rødsand 2, Horns Rev, Anholt, ...), 07.2025–12.2026, UTC | ENTSO-E Transparency Platform, report 16.1.A "Actual Generation per Generation Unit"; hourly means of the published values | `fetch_entsoe_units.py` |
| `pse_load.csv` | Polish demand and PSE day-ahead forecast [MW], hourly, UTC | PSE API (`kse-load`) | `fetch_pse_demand.py` |
| `pse_renewables.csv` | National PV and wind generation [MW], hourly, UTC | PSE API (`his-wlk-cal`) | `fetch_pse_renewables.py` |
| `weather_observed.csv`, `weather_forecast_d1.csv`, `weather_forecast_d2.csv` | Weather in 6 Polish cities: reanalysis and ECMWF forecasts issued 24 h / 48 h earlier | Open-Meteo | `fetch_weather.py` |
| `weather_daily_1991_2020.csv` | Daily mean temperature 1991–2020 | Open-Meteo | `fetch_weather_normals.py` |
| `dk_farms_weather.csv` | Weather at the Danish farm locations | Open-Meteo | `fetch_farm_weather.py` |
| `baltic_power_15min.csv`, `baltic_power_weather.csv` | Baltic Power output [MW] every 15 min, wind curtailment, weather at the farm | PSE API (`gen-jw`, `poze-redoze`), Open-Meteo | `fetch_baltic_power.py` |

Attribution:
- Source: ENTSO-E Transparency Platform (https://transparency.entsoe.eu/).
- Source: Polskie Sieci Elektroenergetyczne S.A. (https://www.pse.pl/), PSE reports API.
- Weather data by Open-Meteo.com (https://open-meteo.com/), licensed under CC BY 4.0.
