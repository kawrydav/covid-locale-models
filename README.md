# COVID forecasts from locale-specific models

Weekly forecasts of COVID-19 hospital admissions, and of the share of ER visits that are for COVID, for the [CDC COVID-19 Forecast Hub](https://github.com/CDCgov/covid19-forecast-hub):
every state, DC, Puerto Rico and the US, for the current week and the next three, as 23 quantiles. Model name: `kawrydav-covid26`.
It grew out of the flu models in [flusight-locale-models](https://github.com/kawrydav/flusight-locale-models).

**Status:** new. First forecast planned for the reference date 2026-12-26.

## How the forecast works

1. **Data.** The hub's own data file: weekly admissions (NHSN) and the share of ER visits that are for COVID (NSSP), with every past release.
2. **The newest week.** The first number for a week is usually revised up later, because some hospitals report late. The CDC publishes how
   many have reported and how many beds they have, so each state's number is multiplied by usual beds / beds reporting (or the same with the
   number of hospitals, where beds are not known), also for the week before, and the US number is raised by as
   much as all the states' together (`hospitals.py`; past counts in `hospitals-reporting.csv`, from the copies of CDC's public domain NHSN
   data kept by Carnegie Mellon's Delphi group). Without those counts, the typical past revision is used (`corrections.py`). The newest ER visit shares are raised by their
   typical past revision too (`er_revisions.py`), as no counts exist for them. A number that is implausibly low for one state alone, such as 1 after 126, is a reporting failure and is replaced by the
   number expected from the weeks before.
3. **Two models** predict how much admissions will grow (on the log scale), from recent growth and level of admissions and ER visits and from
   national growth:
   - **`shared_start`**: a ridge regression that learns weights from all states together; each state then moves away from them only as far as
     its own past supports. Its range comes from its past misses.
   - **`quantile_trees`**: decision trees (LightGBM), one set per quantile, trained on all states together. They also see where the state is in
     its current wave (`wave.py`): weeks since the rise began, admissions so far, how fast it started, and weeks since the last peak; and
     whether it is around Thanksgiving, Christmas or New Year (`holiday.py`). For trying out ideas there is a quick mode (`quick = true`):
     7 quantiles are trained and the other 16 filled in, with nearly the same score (within 0.2%). Submissions always train all 23.
4. **The average** of the two, quantile by quantile, is the forecast. The US total uses a regression on its own past.
5. **ER visits** (`er_share.py`, since December 28, 2026; optional for the hub): the same kind of average, a shared ridge regression and quantile
   trees, predicts the growth of the ER share from its own past alone, with ranges 1.3 times as wide. States without a newest ER number are left out.

- **Neural network** (`network.py`, since December 29, 2026): half of the forecast, for admissions and ER visits; the models above are the
  other half. A small network that first learns from all three viruses' admissions or ER visits (and flu seasons since 2010) and then from COVID-19 alone. Error against
  the models without it, past year (every second week, log scale): states -7%, US -14%; ER visits -11% and -18%. If PyTorch or the other viruses' data is missing, the forecast is made without it and the job reports it.

Unlike the flu model there is no time of year and no weather: COVID waves do not keep to a season, and weather did not help.

## Sample paths

Along with the ranges, the hub gets 200 possible futures for each place and target (`paths.py`, settings under `[paths]`). Each week's 200 values are read off that week's
range, so they hold the same forecast. How the weeks go together was learned from where the real numbers fell in our past forecasts' ranges: six
correlations each for the states and the US (a Gaussian copula). The paths are added when the forecast is sent and not saved here; the same
forecast always gives the same paths. `python -m localecovid score` also compares them with other teams' paths: the whole path (energy score), the
total, the highest week, and the differences between weeks (variogram score).

## No ready-made forecasting models

We decided on December 29, 2026 not to use pretrained, general-purpose forecasting models such as Amazon's Chronos. Anyone can run those as they
are. These forecasts are meant to come from our own choice and combination of data, clues, corrections and models, all trained here on data about
respiratory viruses. Standard building blocks such as regression, LightGBM and PyTorch are used, but nothing that arrives already trained.

## How good it is

Backtest using the data as released at each deadline, December 20, 2025 to December 19, 2026. Error (weighted interval score) relative to the hub's
baseline, lower is better: **0.544** on the log scale and **0.670** on patient counts (hub ensemble: 0.540 and 0.648).

ER visit share, same period: **0.43** (log) and **0.65** (hub ensemble: 0.39 and 0.58), ranges close to right (50% range held 50%).

Expect live results to be worse: this is a backtest, and some choices were made after looking at that year. Known weak spots: the ranges are too
narrow (the middle 50% range held the outcome 39% of the time), and forecasts tend to follow a turn about a week late.

## Files

| File | What it does |
|---|---|
| `locales.toml` | Which model forecasts which locale, and the settings |
| `localecovid/clues.py`, `wave.py`, `holiday.py` | The inputs the models can use |
| `localecovid/models/` | The models |
| `localecovid/data.py` | Downloads the hub's data, and works out what was known at each past deadline |
| `localecovid/weekly.py`, `hub_pr.py` | The weekly job, and the pull request to the hub |

## Use

Needs Python 3.11 or newer.

    pip install -e ".[dev]"
    python -m localecovid update       # download the latest data
    python -m localecovid forecast     # write this week's file to forecasts/
    python -m localecovid score        # provisional score of the newest round against all other teams (or: score 2026-12-26)
    pytest                             # run the tests

## Weekly forecasts

Every Wednesday, GitHub runs `python -m localecovid weekly` a few times (`.github/workflows/weekly.yml`). Once the new data is out it saves a forecast to
`forecasts/`, which is never changed afterwards, and sends it to the hub as a pull request from the fork named in `locales.toml`, before the 11 PM
Eastern deadline. This needs a GitHub token with `public_repo` access, saved as the repository secret `COVID_PR_TOKEN`. When the hub moves a
deadline, list it under `[deadlines]` in `locales.toml` and add runs on that day to the workflow.

**How each forecast was made** is kept in `forecasts/records/`, one file per forecast (`localecovid/record.py`, since December 29, 2026): the version of the code,
all settings, the software versions, fingerprints (SHA-256) of the forecast and of the downloaded inputs, and what the job printed, such as whether
the neural network was used. The inputs themselves are not copied there.

## Data and license

- **Data:** the COVID-19 Forecast Hub's target data (CDC's NHSN and NSSP), US federal data in the public domain, downloaded at each run and not stored here.
- **Forecasts** in `forecasts/` and those sent to the hub are released under CC-BY-4.0.
- **Code:** Copyright (C) 2026 kawrydav. Free software under the GNU General Public License, version 3 or (at your option) any later version, with no
  warranty. See [LICENSE](LICENSE).
