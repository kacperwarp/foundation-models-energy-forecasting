# Time-series foundation models for energy forecasting

[Polska wersja](README.pl.md)

This repository holds the code and notebooks for my engineering thesis. The thesis tests whether pretrained **time-series foundation models** can match or beat classical and trained models in power system forecasting. The models are tested in three ways:
- **zero-shot**: only the history of the series;
- **with covariates**: the history plus extra inputs such as a weather forecast;
- **fine-tuned** on our own data (planned).

Two forecasting tasks:
- **Main task:** hourly power demand in the Polish power system (KSE), compared with the forecast published by the operator, PSE.
- **Extension:** day-ahead generation of Baltic offshore wind farms: Kriegers Flak and Rødsand 2 (Denmark), and Baltic Power, the first Polish offshore farm.

> **Work in progress.** The thesis is still being written. Next steps:
> - fine-tune the foundation models on our own data and check how much they improve over zero-shot (notebook 04);
> - extend the wind farm part.

The notebooks are in Polish because they are part of the thesis. The code, scripts and this README are in English.

## Contents

1. [Approach](#approach)
2. [Data](#data)
3. [Evaluation method](#evaluation-method)
4. [Repository structure](#repository-structure)
5. [Installation](#installation)
6. [Quick start](#quick-start)
7. [Results overview](#results-overview)
8. [Running the notebooks](#running-the-notebooks)

## Approach

**Foundation models** for time series are models pretrained by their authors on large collections of diverse time series. Most are transformer-based neural networks (TTM r3 uses a lighter MLP-Mixer architecture). They can work **zero-shot**: given only a window of recent history (the **context**), they forecast a series they have never seen, without any training on it.

Tested models:

| Model | Developer | Covariates |
|---|---|---|
| [Chronos-2](https://huggingface.co/amazon/chronos-2) (and Chronos-2 small) | Amazon | yes |
| [TimesFM 3.0](https://huggingface.co/google/timesfm-3.0-pytorch) | Google | yes |
| [Timestral](https://huggingface.co/mistralai/Timestral-209M) | Mistral AI | yes |
| [MOIRAI-2](https://huggingface.co/Salesforce/moirai-2.0-R-small) | Salesforce | no (the uni2ts library supports a single series only) |
| [TTM r3](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3) | IBM (Granite) | no (only after fine-tuning) |
| [WindFM](https://github.com/shiyu-coder/WindFM) (wind only) | research project ([arXiv:2509.06311](https://arxiv.org/abs/2509.06311)) | no (history only) |

**Covariates** are extra input series that help explain the target. Some are known in advance:
- for demand: the calendar (a day-off flag for Sundays and public holidays) and a weather forecast for 6 Polish cities;
- for wind farms: the ECMWF wind forecast at the farm location.

The weather forecast is always the one actually issued 24 h earlier, never the observed weather, so the models get no information from the future.

**Reference and trained models.**
- **Simple baselines:** the seasonal naive forecast (same hour a week ago) and persistence (last known value).
- **MSTL + ETS:** a classical statistical model that splits the series into daily and weekly patterns and a trend.
- **LightGBM:** gradient-boosted decision trees trained on our own data with the same inputs (lagged values, calendar, weather forecast). It is the standard strong trained model for this kind of tabular forecasting problem and is fast to train. It shows what a model fitted to the specific series achieves, compared with models that have never seen it.
- **Empirical power curve (wind):** a lookup of average farm output for a given forecast wind speed.
- **The PSE forecast:** the operator's own day-ahead demand forecast, the benchmark to beat.

All foundation models sit behind one interface in [src/models/fm_models.py](src/models/fm_models.py) and can be used without the notebooks (see [Quick start](#quick-start)).

## Data

| Source | What | Script |
|---|---|---|
| [PSE API](https://api.raporty.pse.pl/) | Polish demand and the PSE forecast (`kse-load`) | [fetch_pse_demand.py](src/data/fetch_pse_demand.py) |
| [PSE API](https://api.raporty.pse.pl/) | National PV and wind generation (`his-wlk-cal`) | [fetch_pse_renewables.py](src/data/fetch_pse_renewables.py) |
| [Open-Meteo](https://open-meteo.com/) | Weather in 6 Polish cities: reanalysis and archived ECMWF forecasts issued 24 h and 48 h earlier | [fetch_weather.py](src/data/fetch_weather.py) |
| [Open-Meteo](https://open-meteo.com/) | Daily temperature 1991–2020, used for the climate normal | [fetch_weather_normals.py](src/data/fetch_weather_normals.py) |
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) (report 16.1.A) | Hourly output of the Danish offshore farms | [fetch_entsoe_units.py](src/data/fetch_entsoe_units.py) |
| [Open-Meteo](https://open-meteo.com/) | Weather at the Danish farm locations | [fetch_farm_weather.py](src/data/fetch_farm_weather.py) |
| [PSE API](https://api.raporty.pse.pl/) and [Open-Meteo](https://open-meteo.com/) | Baltic Power output (`gen-jw`), curtailment (`poze-redoze`) and weather at the farm | [fetch_baltic_power.py](src/data/fetch_baltic_power.py) |

All data except the ENTSO-E file come from free APIs without a key and are downloaded with the scripts above. Sources and licences are listed in [data/SOURCES.md](data/SOURCES.md). Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).

**ENTSO-E data.** The hourly output of the Danish farms is included as a ready file, `data/dk_farms_generation_entsoe.csv`, so nobody needs an ENTSO-E API token to run this project.

- **How the file was made:** I requested an API token from ENTSO-E for research purposes (this thesis), stored it in a local `.env` file (`ENTSOE_API_TOKEN=...`) and downloaded the data with [fetch_entsoe_units.py](src/data/fetch_entsoe_units.py).
- **Getting the raw data without a token:** log in to the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) and download the monthly files of report 16.1.A "Actual Generation Output per Generation Unit" from its file library. Each file covers all of Europe (about 0.5 GB per month), so the Danish farms still have to be filtered out and cleaned (Kriegers Flak is listed as `DK_KF_AB_GU`).

## Evaluation method

- **Rolling day-ahead forecasts.** Each test day is forecast only from data available when the forecast starts.
- **Time-ordered splits.** For demand, a validation period chooses the context length (all models did best with the longest option tested, 2048 h, about 12 weeks) and a later period is the test. For the wind farms:
  - training: 07.2025–06.2026;
  - validation: 07–08.2026;
  - test: from 09.2026.

  LightGBM is refit on training + validation before the test.
- **Metrics.**
  - Demand: MAE, RMSE, MAPE, MASE.
  - Wind: nMAE, nRMSE and mean error in % of installed capacity.
  - Probabilistic forecasts: pinball loss, CRPS and 80% interval coverage.

## Repository structure

| Path | Contents |
|---|---|
| `notebooks/` | thesis notebooks 01–07 (Polish) |
| `src/data/` | data download scripts (PSE, ENTSO-E, Open-Meteo) |
| `src/models/` | `fm_models.py` (one interface for the foundation models), `forecast.py` (command line), `fm_windfm.py` |
| `data/` | input data (only the ENTSO-E file is included) |
| `docs/figures/` | figures used in this README |

| Notebook | Topic |
|---|---|
| 01 | Data and models: demand, calendar and weather effects |
| 02 | Foundation models on demand: context length, covariates, comparison with PSE, uncertainty |
| 03 | Foundation models vs. classical machine learning models |
| 04 | Fine-tuning foundation models (planned) |
| 05 | Long-term demand (7, 30, 90 days) |
| 06 | Danish offshore wind farms, data analysis and day-ahead models |
| 07 | Baltic Power, data analysis |

## Installation

Requires Python 3.12 (the pinned versions were tested on 3.12). There are two requirement files:

| File | For | Contents |
|---|---|---|
| [requirements.txt](requirements.txt) | running the notebooks and data scripts | everything (models, LightGBM, statsmodels, Jupyter, plotting) |
| [requirements-models.txt](requirements-models.txt) | using the foundation models on your own data | only the models and their dependencies |

```bash
git clone https://github.com/kacperwarp/foundation-models-energy-forecasting.git
cd foundation-models-energy-forecasting
python3.12 -m venv .venv                                  # any Python 3.12 interpreter
.venv/bin/pip install --no-deps -r requirements.txt      # or requirements-models.txt
```

On Windows use `.venv\Scripts\pip`. With [uv](https://docs.astral.sh/uv/) the equivalent is `uv venv --python 3.12` and `uv pip install --no-deps -r requirements.txt`.

Both files pin exact versions and must be installed with `--no-deps`: MOIRAI-2 (uni2ts) requires torch 2.4.1 and numpy 1.x, and a normal dependency resolution ends in conflicts. Model weights are downloaded from Hugging Face on first use.

**WindFM** (notebook 06 only) is not a pip package. Clone it into `external/`:

```bash
git clone https://github.com/shiyu-coder/WindFM external/WindFM
```

## Quick start

Forecast any series from a CSV file from the command line:

```bash
.venv/bin/python src/models/forecast.py --csv my_data.csv --target load --model chronos2 --horizon 24
```

- `--target` is the column to forecast. The first column is taken as time (or set `--time-col`).
- `--model` is one of `chronos2`, `chronos2small`, `timesfm3`, `timestral`, `moirai2`, `ttm3`.
- Covariates (Chronos-2, TimesFM 3.0, Timestral):
  - `--past-cov` for columns known only in the past;
  - `--future-cov` for columns also known in the forecast period. The CSV then needs `horizon` extra rows with an empty target and filled covariates.
- The result is a CSV with the 0.1 / 0.5 / 0.9 quantiles (`--quantiles` to change).

Or from Python:

```python
import sys; sys.path.insert(0, "src/models")
import pandas as pd
from fm_models import load

y = pd.read_csv("my_data.csv")["load"].dropna().to_numpy()
model = load("timestral", horizon=24, context=2048)
q = model.predict([y[-2048:]])          # shape (1, 24, 3): quantiles 0.1, 0.5, 0.9

# with covariates: past values for the context, future values for the horizon
x = {"target": y[-2048:],
     "past_covariates": {"temp": temp_past},          # length 2048
     "future_covariates": {"temp": temp_forecast}}    # length 24
q = model.predict([x])
```

## Results overview

### Polish power demand, 24 h ahead ([notebook 02](notebooks/02_foundation_models_comparison.ipynb))

The test covers 84 days (25.08–17.11.2026). Each forecast starts at midnight with 2048 h of context. "+ calendar + weather" means the model also received the calendar and the weather forecast as covariates.

| Model | MAE [MW] | MAPE [%] |
|---|---:|---:|
| Timestral + calendar + weather | 333 | 1.78 |
| Chronos-2 + calendar + weather | 342 | 1.83 |
| **PSE operator forecast** | **360** | **1.97** |
| Timestral (zero-shot, history only) | 389 | 2.06 |
| Chronos-2 / TimesFM 3.0 / MOIRAI-2 (history only) | 418–423 | 2.2–2.3 |
| MSTL + ETS (classical) | 425 | 2.25 |
| TTM r3 | 438 | 2.33 |
| Seasonal naive (168 h) | 636 | 3.40 |

**Covariates give the largest gain.** The calendar and the weather forecast lower MAE by 36–76 MW, depending on the model. With them, Chronos-2 and Timestral go below the PSE forecast.

![Effect of covariates](docs/figures/demand_covariates.png)

**Start time matters for the comparison with PSE.** In the results above the models start at midnight. PSE publishes its forecast at about 09:00 on the previous day (D-1), 15 h earlier, so it has less recent data. If the models also start at 09:00 D-1, their MAE rises to about 410 MW and **the PSE forecast remains the best**. Without fine-tuning, foundation models do not beat the operator when both have the same information.

![Forecast issue time](docs/figures/demand_issue_time.png)

**How much history is needed** ([notebook 03](notebooks/03_foundation_vs_trained.ipynb))
- Every model gets the same amount of history: the foundation models as context, LightGBM and MSTL + ETS as training data.
- Foundation models reach their best accuracy with only 4–8 weeks of history.
- With covariates, LightGBM needs about a year of data to catch up with Chronos-2. It has to see holidays in training to learn their effect.
- With history only, the classical MSTL + ETS is on par with Chronos-2 and TimesFM 3.0.

![Amount of history](docs/figures/demand_history_length.png)

**Long horizon** ([notebook 05](notebooks/05_long_term_forecast.ipynb))
- Daily mean demand 7, 30 and 90 days ahead.
- Timestral with the calendar and a temperature climate normal is the best model, with MAPE of 3.1–3.8%.
- The temperature normal is the most useful covariate at this horizon.

### Extension: offshore wind farms, 24 h ahead ([notebook 06](notebooks/06_entsoe_wind_farms.ipynb))

- Each day is forecast at midnight for the next 24 hours.
- The test runs from September to December 2026 (96 days) and uses hourly data from ENTSO-E.
- Errors are given in % of installed capacity.
- "+ weather" means the model also receives the ECMWF wind forecast issued 24 h earlier as a covariate.

| Model | Kriegers Flak nMAE [%] | Rødsand 2 nMAE [%] | 80% interval coverage |
|---|---:|---:|---:|
| **Timestral + weather** | **9.8** | **8.3** | 0.80 |
| TimesFM 3.0 + weather | 10.0 | 8.5 | 0.79 |
| Chronos-2 + weather | 11.5 | 9.4 | 0.80–0.81 |
| LightGBM (trained on 12 months) | 11.9 | 10.5 | – |
| Empirical power curve + wind forecast | 12.4 | 11.6 | – |
| Timestral / TimesFM 3.0 / Chronos-2 (history only) | 22.1–23.0 | 21.1–21.7 | 0.72–0.81 |
| WindFM (wind-specific, history only) | 22.4 | 23.2 | 0.69–0.70 |
| Persistence (last known value) | 23.7 | 22.3 | – |

**These results look promising.** With the wind forecast as a covariate, the foundation models, never trained on these farms, beat LightGBM trained on a full year of each farm's data, and their 80% intervals have the right coverage. Without a weather forecast, every model is only slightly better than persistence. The results are preliminary: the test covers one autumn and two farms.

![Wind farm forecast errors](docs/figures/wind_farms_errors.png)

**Baltic Power** ([notebook 07](notebooks/07_baltic_power.ipynb))
- The farm is still ramping up. Its available capacity grew in steps from about 126 MW to about 674 MW (59% of 1140 MW).
- About 13% of quarter-hours have zero output.
- The notebook is a data analysis. With the D-1 wind forecast, a simple power curve reaches an nMAE of about 14% of available capacity.

## Running the notebooks

1. Download the data with the scripts in [src/data/](src/data/) (see [Data](#data)), run from the repository root. Each script has `--help`, and most have `--append`, which adds only the missing days.
2. Create the cache folder: `mkdir results`.
3. Open the notebooks in Jupyter or VS Code with the `.venv` kernel and run them from the top.

The notebooks cache model forecasts in `results/*.pkl`. The first run of notebooks 02, 03, 05 and 06 computes them, which can take from several minutes to about an hour on a laptop CPU.
