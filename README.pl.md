# Modele fundamentalne szeregów czasowych w prognozowaniu energetycznym

[English version](README.md)

To repozytorium zawiera kod i notebooki do mojej pracy inżynierskiej. Praca sprawdza, czy wstępnie wytrenowane **modele fundamentalne dla szeregów czasowych** dorównują w prognozowaniu dla systemu elektroenergetycznego modelom klasycznym i uczonym na własnych danych albo je przewyższają. Modele sprawdzam na trzy sposoby:
- **bez douczania (zero-shot)**: tylko historia szeregu;
- **z kowariantami**: historia plus dodatkowe wejścia, np. prognoza pogody;
- **po douczeniu (fine-tuning)** na naszych danych (w planach).

Dwa zadania prognostyczne:
- **Główne zadanie:** godzinowe zapotrzebowanie na moc w Krajowym Systemie Elektroenergetycznym (KSE), porównane z prognozą operatora (PSE).
- **Rozszerzenie:** produkcja bałtyckich morskich farm wiatrowych na dobę naprzód: Kriegers Flak i Rødsand 2 (Dania) oraz Baltic Power, pierwsza polska farma morska.

> **Praca w toku.** Praca dyplomowa jest jeszcze tworzona. Kolejne kroki:
> - douczanie (fine-tuning) modeli fundamentalnych na naszych danych i sprawdzenie, ile zyskują względem wersji bez douczania (notebook 04);
> - rozbudowa części o farmach wiatrowych.

Notebooki są po polsku, bo są częścią pracy. Kod, skrypty i README po angielsku.

## Spis treści

1. [Podejście](#podejście)
2. [Dane](#dane)
3. [Metoda oceny](#metoda-oceny)
4. [Struktura repozytorium](#struktura-repozytorium)
5. [Instalacja](#instalacja)
6. [Szybki start](#szybki-start)
7. [Krótki przegląd wyników](#krótki-przegląd-wyników)
8. [Uruchomienie notebooków](#uruchomienie-notebooków)

## Podejście

**Modele fundamentalne** dla szeregów czasowych to modele wytrenowane przez autorów na dużych zbiorach różnorodnych szeregów. Większość to sieci neuronowe oparte na architekturze transformera (TTM r3 używa lżejszej architektury MLP-Mixer). Mogą działać **bez douczania (zero-shot)**: dostają tylko okno ostatniej historii (**kontekst**) i prognozują szereg, którego nigdy nie widziały, bez uczenia na nim.

Testowane modele:

| Model | Twórca | Kowarianty |
|---|---|---|
| [Chronos-2](https://huggingface.co/amazon/chronos-2) (i Chronos-2 small) | Amazon | tak |
| [TimesFM 3.0](https://huggingface.co/google/timesfm-3.0-pytorch) | Google | tak |
| [Timestral](https://huggingface.co/mistralai/Timestral-209M) | Mistral AI | tak |
| [MOIRAI-2](https://huggingface.co/Salesforce/moirai-2.0-R-small) | Salesforce | nie (biblioteka uni2ts obsługuje tylko jeden szereg) |
| [TTM r3](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3) | IBM (Granite) | nie (dopiero po douczeniu) |
| [WindFM](https://github.com/shiyu-coder/WindFM) (tylko wiatr) | projekt badawczy ([arXiv:2509.06311](https://arxiv.org/abs/2509.06311)) | nie (tylko historia) |

**Kowarianty** to dodatkowe szeregi wejściowe, które pomagają wyjaśnić prognozowaną wartość. Część z nich znamy z góry:
- dla zapotrzebowania: kalendarz (flaga dnia wolnego: niedziela lub święto) i prognoza pogody dla 6 miast Polski;
- dla farm wiatrowych: prognoza wiatru ECMWF w punkcie farmy.

Prognoza pogody to zawsze ta faktycznie wydana 24 h wcześniej, a nie pogoda zrealizowana, więc modele nie dostają informacji z przyszłości.

**Modele odniesienia i modele uczone.**
- **Proste punkty odniesienia:** prognoza sezonowa naiwna (ta sama godzina tydzień wcześniej) i ostatnia znana wartość.
- **MSTL + ETS:** klasyczny model statystyczny, który rozkłada szereg na rytm dobowy, tygodniowy i trend.
- **LightGBM:** gradientowo wzmacniane drzewa decyzyjne, uczone na naszych danych z tymi samymi wejściami (opóźnione wartości, kalendarz, prognoza pogody). To standardowy, mocny model uczony dla tego typu problemów i szybko się uczy. Pokazuje, co osiąga model dopasowany do konkretnego szeregu, w porównaniu z modelami, które go nigdy nie widziały.
- **Empiryczna krzywa mocy (wiatr):** średnia produkcja farmy dla danej prognozowanej prędkości wiatru.
- **Prognoza PSE:** własna prognoza zapotrzebowania operatora na dobę naprzód, punkt odniesienia do pobicia.

Wszystkie modele fundamentalne mają wspólny interfejs w [src/models/fm_models.py](src/models/fm_models.py) i można ich używać bez notebooków (zob. [Szybki start](#szybki-start)).

## Dane

| Źródło | Co | Skrypt |
|---|---|---|
| [API PSE](https://api.raporty.pse.pl/) | Zapotrzebowanie KSE i prognoza PSE (`kse-load`) | [fetch_pse_demand.py](src/data/fetch_pse_demand.py) |
| [API PSE](https://api.raporty.pse.pl/) | Krajowa produkcja PV i wiatru (`his-wlk-cal`) | [fetch_pse_renewables.py](src/data/fetch_pse_renewables.py) |
| [Open-Meteo](https://open-meteo.com/) | Pogoda w 6 miastach Polski: reanaliza i archiwalne prognozy ECMWF wydane 24 h i 48 h wcześniej | [fetch_weather.py](src/data/fetch_weather.py) |
| [Open-Meteo](https://open-meteo.com/) | Dobowa temperatura z lat 1991–2020 do normy wieloletniej | [fetch_weather_normals.py](src/data/fetch_weather_normals.py) |
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) (raport 16.1.A) | Produkcja godzinowa duńskich farm morskich | [fetch_entsoe_units.py](src/data/fetch_entsoe_units.py) |
| [Open-Meteo](https://open-meteo.com/) | Pogoda w punktach duńskich farm | [fetch_farm_weather.py](src/data/fetch_farm_weather.py) |
| [API PSE](https://api.raporty.pse.pl/) i [Open-Meteo](https://open-meteo.com/) | Produkcja Baltic Power (`gen-jw`), ograniczenia (`poze-redoze`) i pogoda w punkcie farmy | [fetch_baltic_power.py](src/data/fetch_baltic_power.py) |

Wszystkie dane poza plikiem ENTSO-E pochodzą z darmowych API bez klucza i pobiera się je skryptami z tabeli. Źródła i licencje opisuje [data/SOURCES.md](data/SOURCES.md). Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).

**Dane ENTSO-E.** Godzinowa produkcja duńskich farm jest w repozytorium jako gotowy plik `data/dk_farms_generation_entsoe.csv`, więc do uruchomienia projektu nikt nie potrzebuje tokenu API ENTSO-E.

- **Jak powstał plik:** o token API poprosiłem ENTSO-E w celach badawczych (ta praca), zapisałem go w lokalnym pliku `.env` (`ENTSOE_API_TOKEN=...`) i pobrałem dane skryptem [fetch_entsoe_units.py](src/data/fetch_entsoe_units.py).
- **Surowe dane bez tokenu:** po zalogowaniu na [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) można pobrać z biblioteki plików miesięczne pliki raportu 16.1.A „Actual Generation Output per Generation Unit”. Każdy plik obejmuje całą Europę (ok. 0,5 GB na miesiąc), więc duńskie farmy trzeba z niego jeszcze wyfiltrować i oczyścić (Kriegers Flak występuje jako `DK_KF_AB_GU`).

## Metoda oceny

- **Kroczące prognozy na dobę naprzód.** Każda doba testu jest prognozowana tylko z danych dostępnych w chwili startu prognozy.
- **Podział w czasie.** Dla zapotrzebowania okres walidacyjny wybiera długość kontekstu (wszystkie modele wypadły najlepiej z najdłuższą sprawdzaną opcją, 2048 h, ok. 12 tygodni), a późniejszy okres jest testem. Dla farm wiatrowych:
  - uczenie: 07.2025–06.2026;
  - walidacja: 07–08.2026;
  - test: od 09.2026.

  Przed testem LightGBM jest uczony od nowa na uczeniu i walidacji razem.
- **Miary.**
  - Zapotrzebowanie: MAE, RMSE, MAPE, MASE.
  - Wiatr: nMAE, nRMSE i błąd średni w % mocy zainstalowanej.
  - Prognozy probabilistyczne: strata pinball, CRPS i pokrycie przedziału 80%.

## Struktura repozytorium

| Ścieżka | Zawartość |
|---|---|
| `notebooks/` | notebooki pracy 01–07 (po polsku) |
| `src/data/` | skrypty pobierające dane (PSE, ENTSO-E, Open-Meteo) |
| `src/models/` | `fm_models.py` (wspólny interfejs modeli fundamentalnych), `forecast.py` (wiersz poleceń), `fm_windfm.py` |
| `data/` | dane wejściowe (w repozytorium tylko plik ENTSO-E) |
| `docs/figures/` | wykresy użyte w README |

| Notebook | Temat |
|---|---|
| 01 | Dane i modele: wpływ kalendarza i pogody na zapotrzebowanie |
| 02 | Modele fundamentalne dla zapotrzebowania: kontekst, kowarianty, porównanie z PSE, niepewność |
| 03 | Modele fundamentalne a klasyczne modele uczenia maszynowego |
| 04 | Douczanie modeli fundamentalnych (w planach) |
| 05 | Prognoza długoterminowa zapotrzebowania (7, 30, 90 dni) |
| 06 | Duńskie farmy morskie, analiza danych i modele na dobę naprzód |
| 07 | Baltic Power, analiza danych |

## Instalacja

Potrzebny jest Python 3.12 (na nim sprawdzone są przypięte wersje). Są dwa pliki z wymaganiami:

| Plik | Do czego | Zawartość |
|---|---|---|
| [requirements.txt](requirements.txt) | uruchamianie notebooków i skryptów pobierających dane | wszystko (modele, LightGBM, statsmodels, Jupyter, wykresy) |
| [requirements-models.txt](requirements-models.txt) | używanie modeli fundamentalnych na własnych danych | tylko modele i ich zależności |

```bash
git clone https://github.com/kacperwarp/foundation-models-energy-forecasting.git
cd foundation-models-energy-forecasting
python3.12 -m venv .venv                                  # dowolny interpreter Pythona 3.12
.venv/bin/pip install --no-deps -r requirements.txt      # albo requirements-models.txt
```

Na Windowsie zamiast `.venv/bin/pip` jest `.venv\Scripts\pip`. Z [uv](https://docs.astral.sh/uv/) to samo robią `uv venv --python 3.12` i `uv pip install --no-deps -r requirements.txt`.

Oba pliki przypinają dokładne wersje i trzeba je instalować z `--no-deps`: MOIRAI-2 (uni2ts) wymaga torch 2.4.1 i numpy 1.x, a zwykłe rozwiązywanie zależności kończy się konfliktami. Wagi modeli pobierają się z Hugging Face przy pierwszym użyciu.

**WindFM** (tylko notebook 06) nie jest pakietem pip. Trzeba go sklonować do `external/`:

```bash
git clone https://github.com/shiyu-coder/WindFM external/WindFM
```

## Szybki start

Prognoza dowolnego szeregu z pliku CSV z wiersza poleceń:

```bash
.venv/bin/python src/models/forecast.py --csv moje_dane.csv --target load --model chronos2 --horizon 24
```

- `--target` to kolumna do prognozy. Pierwsza kolumna jest traktowana jako czas (albo `--time-col`).
- `--model` to jeden z: `chronos2`, `chronos2small`, `timesfm3`, `timestral`, `moirai2`, `ttm3`.
- Kowarianty (Chronos-2, TimesFM 3.0, Timestral):
  - `--past-cov` dla kolumn znanych tylko w przeszłości;
  - `--future-cov` dla kolumn znanych też w okresie prognozy. CSV musi wtedy mieć `horizon` dodatkowych wierszy z pustym celem i wypełnionymi kowariantami.
- Wynik to CSV z kwantylami 0,1 / 0,5 / 0,9 (`--quantiles`, aby zmienić).

Albo z Pythona:

```python
import sys; sys.path.insert(0, "src/models")
import pandas as pd
from fm_models import load

y = pd.read_csv("moje_dane.csv")["load"].dropna().to_numpy()
model = load("timestral", horizon=24, context=2048)
q = model.predict([y[-2048:]])          # kształt (1, 24, 3): kwantyle 0,1, 0,5, 0,9

# z kowariantami: wartości z przeszłości dla kontekstu, z przyszłości dla horyzontu
x = {"target": y[-2048:],
     "past_covariates": {"temp": temp_past},          # długość 2048
     "future_covariates": {"temp": temp_forecast}}    # długość 24
q = model.predict([x])
```

## Krótki przegląd wyników

### Zapotrzebowanie KSE, 24 h naprzód ([notebook 02](notebooks/02_foundation_models_comparison.ipynb))

Test obejmuje 84 doby (25.08–17.11.2026). Każda prognoza startuje o północy z kontekstem 2048 h. „+ kalendarz + pogoda” oznacza, że model dostał też kalendarz i prognozę pogody jako kowarianty.

| Model | MAE [MW] | MAPE [%] |
|---|---:|---:|
| Timestral + kalendarz + pogoda | 333 | 1,78 |
| Chronos-2 + kalendarz + pogoda | 342 | 1,83 |
| **prognoza PSE** | **360** | **1,97** |
| Timestral (zero-shot, sama historia) | 389 | 2,06 |
| Chronos-2 / TimesFM 3.0 / MOIRAI-2 (sama historia) | 418–423 | 2,2–2,3 |
| MSTL + ETS (model klasyczny) | 425 | 2,25 |
| TTM r3 | 438 | 2,33 |
| sezonowa naiwna (168 h) | 636 | 3,40 |

**Najwięcej dają kowarianty.** Kalendarz z prognozą pogody obniża MAE o 36–76 MW, zależnie od modelu. Z nimi Chronos-2 i Timestral schodzą poniżej prognozy PSE.

![Wpływ kowariantów](docs/figures/demand_covariates.png)

**Porównanie z PSE zależy od godziny startu.** W wynikach powyżej modele startują o północy. PSE publikuje prognozę ok. 9:00 dnia poprzedniego (D-1), czyli 15 h wcześniej, więc ma mniej świeżych danych. Gdy modele też startują o 9:00 D-1, ich MAE rośnie do ok. 410 MW i **najlepsza zostaje prognoza PSE**. Bez douczania modele fundamentalne nie wygrywają z operatorem, gdy obie strony mają tę samą informację.

![Moment wydania prognozy](docs/figures/demand_issue_time.png)

**Ile historii potrzeba** ([notebook 03](notebooks/03_foundation_vs_trained.ipynb))
- Każdy model dostaje tę samą ilość historii: modele fundamentalne jako kontekst, LightGBM i MSTL + ETS jako dane uczące.
- Modele fundamentalne osiągają swój najlepszy poziom już przy 4–8 tygodniach historii.
- Z kowariantami LightGBM potrzebuje ok. roku danych, żeby dogonić Chronosa-2. Musi zobaczyć święta w treningu, żeby nauczyć się ich wpływu.
- Na samym szeregu klasyczny MSTL + ETS jest równorzędny z Chronosem-2 i TimesFM 3.0.

![Ilość historii](docs/figures/demand_history_length.png)

**Długi horyzont** ([notebook 05](notebooks/05_long_term_forecast.ipynb))
- Prognoza średniego dobowego zapotrzebowania na 7, 30 i 90 dni.
- Najlepszy jest Timestral z kalendarzem i normą wieloletnią temperatury (MAPE 3,1–3,8%).
- Norma temperatury to w tym horyzoncie najważniejszy kowariant.

### Rozszerzenie: morskie farmy wiatrowe, 24 h naprzód ([notebook 06](notebooks/06_entsoe_wind_farms.ipynb))

- Każda doba jest prognozowana o północy na kolejne 24 godziny.
- Test obejmuje okres od września do grudnia 2026 (96 dób) i korzysta z danych godzinowych z ENTSO-E.
- Błędy podaję w % mocy zainstalowanej.
- „+ pogoda” oznacza, że model dostaje jako kowariant prognozę wiatru ECMWF wydaną 24 h wcześniej.

| Model | Kriegers Flak nMAE [%] | Rødsand 2 nMAE [%] | pokrycie przedziału 80% |
|---|---:|---:|---:|
| **Timestral + pogoda** | **9,8** | **8,3** | 0,80 |
| TimesFM 3.0 + pogoda | 10,0 | 8,5 | 0,79 |
| Chronos-2 + pogoda | 11,5 | 9,4 | 0,80–0,81 |
| LightGBM (uczony na 12 miesiącach) | 11,9 | 10,5 | – |
| empiryczna krzywa mocy + prognoza wiatru | 12,4 | 11,6 | – |
| Timestral / TimesFM 3.0 / Chronos-2 (sama historia) | 22,1–23,0 | 21,1–21,7 | 0,72–0,81 |
| WindFM (model dla wiatru, sama historia) | 22,4 | 23,2 | 0,69–0,70 |
| ostatnia znana wartość | 23,7 | 22,3 | – |

**Wyniki wyglądają obiecująco.** Z prognozą wiatru jako kowariantem modele fundamentalne, które nigdy nie widziały tych farm, wygrywają z LightGBM uczonym na pełnym roku danych każdej farmy, a ich przedziały 80% mają właściwe pokrycie. Bez prognozy pogody każdy model jest tylko trochę lepszy od ostatniej znanej wartości. To wyniki wstępne: test obejmuje jedną jesień i dwie farmy.

![Błędy prognoz farm wiatrowych](docs/figures/wind_farms_errors.png)

**Baltic Power** ([notebook 07](notebooks/07_baltic_power.ipynb))
- Farma wciąż się rozkręca. Jej moc dostępna rosła skokowo od ok. 126 MW do ok. 674 MW (59% z 1140 MW).
- Ok. 13% kwadransów ma zerową produkcję.
- Notebook to analiza danych. Z prognozą wiatru z doby D-1 prosta krzywa mocy daje nMAE ok. 14% mocy dostępnej.

## Uruchomienie notebooków

1. Pobierz dane skryptami z [src/data/](src/data/) (zob. [Dane](#dane)), uruchamiając je z katalogu głównego repozytorium. Każdy skrypt ma `--help`, a większość także `--append`, które dopisuje tylko brakujące dni.
2. Utwórz folder na zapisane prognozy: `mkdir results`.
3. Otwórz notebooki w Jupyterze albo VS Code z jądrem `.venv` i uruchom je od początku.

Notebooki zapisują prognozy modeli w `results/*.pkl`. Pierwsze uruchomienie notebooków 02, 03, 05 i 06 je liczy, co na CPU laptopa trwa od kilku minut do ok. godziny.
