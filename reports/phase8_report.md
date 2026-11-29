# Phase 8 Report — Model Export for the Website

**Status:** ✅ Done · **Date:** 2026-11-28, updated 2026-11-29 (Phase 8b) · **Code:** `src/phase8_model_export.py`, `src/predict.py` · **Model files:** `model/`

## Goal
Prepare everything the website needs to predict one flight from five inputs: **airline, origin airport, destination airport, date and departure time.**

The models and settings are the ones fixed before the test (Phase 7). **One feature was removed afterwards, `DAYS_TO_HOLIDAY`** ([Phase 8b](phase8b_report.md)): together with the month and the day of week it pointed to single days of 2015, so the website gave very different answers for the same flight in different weeks.

**Measured performance:** the Phase 7 test result (MAE 17.73 min, ROC-AUC 0.677) belongs to version B with 14 columns. The website models use 13 columns and were **not tested again** (the test set stays used once). On validation the 13-column version is very close: MAE 17.90 vs 17.88, ROC-AUC 0.672 vs 0.680 (Phase 8b).

---

## 8.1–8.3 Final models trained on all data
| | Value |
|---|---|
| Training data | **All usable flights: 5,714,008** (train + validation + test, 365 days) |
| Features | Version B without `DAYS_TO_HOLIDAY`, **13 columns** (Phase 6b, Phase 8b) |
| Routes | 4,657 |
| Delayed share (> 15 min) | 17.9% |
| Missing values | **0** in every column (traffic tables and categories now come from the whole year) |

| Model | Settings | Training time | File size |
|---|---|---|---|
| Regression | LightGBM, `l1`, 300 trees, lr 0.1, 127 leaves | 40.7 s | 13.0 MB |
| Classification | LightGBM, cross entropy, same settings | 29.4 s | 11.9 MB |

*The 13-column models were exported outside Kaggle (same script, library versions from `requirements.txt`), so the times are from a different machine; the first export with 14 columns took 177.7 s and 120.5 s on Kaggle. How the rebuild was checked is described in Phase 8b.*

**Why train on test as well?** The test set's job ended in Phase 7: the result was measured once and reported. No further choice is made, so the model for real use is trained on every available example. This final model cannot be measured any more; its performance is expected to be close to the Phase 7 test result (more training data helps slightly, the removed feature costs slightly; see the validation numbers above).

---

## 8.4 Route table
The model needs 14 columns, but a website user only knows five things. Distance, scheduled flight time and scheduled arrival time are taken from the **typical (median) value of the route in 2015**.

| Route | Distance | Scheduled time | Arrival − departure (local clocks) | Flights |
|---|---|---|---|---|
| SFO → LAX | 337 | 86 min | 86 min | 14,756 |
| LAX → SFO | 337 | 81 min | 81 min | 14,431 |
| JFK → LAX | 2,475 | 379 min | **199 min** | 12,948 |
| LAX → JFK | 2,475 | 328 min | **508 min** | 12,942 |
| LAS → LAX | 236 | 72 min | 72 min | 10,589 |

`ARR_OFFSET` = scheduled arrival minus scheduled departure, in local clock time (`% 1440` for flights past midnight). It contains both the flight time and the **time zone difference**: JFK → LAX takes 379 minutes but lands only 199 minutes later on the clock (−3 hours), LAX → JFK 328 + 180 = 508. The arrival time therefore cannot be computed from the flight time; the offset per route is stored.

### Route only, or airline + route?
On the same route, airlines can have different schedules, so a table per airline + route was also measured (mean absolute difference between each flight's real value and the table value, all data):

| Table | Scheduled time error | Arrival offset error |
|---|---|---|
| Route only | 4.33 min | 6.65 min |
| Airline + route | 3.96 min | 6.26 min |

Adding the airline reduces the error by only ~0.4 min. Most of the remaining difference comes from schedules changing with the time of day on the same route, which neither table captures. This is very small compared with the model's own error (~17.7 min), so the **simpler route-only table is kept**.

**Limitation — airports without daylight saving time:** Arizona, Hawaii, Puerto Rico, the US Virgin Islands, Guam and American Samoa (16 of the 322 airports, for example PHX, HNL and SJU) do not use daylight saving time, so the clock difference to most other airports changes by one hour between summer and winter. The route table keeps one median offset for the whole year, so for routes to or from these airports the estimated arrival time can be **one hour off** in part of the year. The delay prediction is hardly affected (arrival hour is a minor feature), but the website should label the arrival time as an *estimated local time*.

---

## 8.5 Lists for the website
| File | Content |
|---|---|
| `airline_list.csv` | **13 airlines** with names. US Airways (`US`) is removed: it merged with American Airlines and only has flights in the first half of 2015 (Phase 1). Its flights were still used for training. |
| `airport_list.csv` | **322 airports** with name, city and state (all codes have a name thanks to the October fix in Phase 2) |
| `airline_routes.csv` | **8,222 airline–route pairs**: after an airline is chosen, the website only offers routes that the airline really flew, so the model is never asked about an airline–route combination it has not seen |

---

## 8.6 The prediction function (`src/predict.py`)
| Function | What it does |
|---|---|
| `load_model_files(folder)` | Loads the two models, the category lists, the traffic tables and the route table **once**, when the website starts |
| `predict_flight(files, airline, origin, destination, date, departure_time)` | Builds the one-row table with the **same functions used in training** (`preprocess.add_features`, `features.add_new_features`, `features.make_table` with `features.website_cols`) and returns the expected delay, the probability of a delay over 15 minutes, a risk level and the estimated arrival time |
| `check_input(...)` | Stops with a clear message for an unknown airline (including `US`), an airline that did not fly the route, or a departure time that is not a valid HHMM (0000–2359, minutes < 60) |
| `risk_level(probability)` | low < 0.17 ≤ medium < 0.30 ≤ high. **0.17** is the classification threshold chosen on validation (Phase 6b). **0.30** is a round value fixed by hand; unlike 0.17 it is not the result of a search (no script tunes it) |

Checks:
- `date.isoweekday()` (Monday = 1) matches the dataset's `DAY_OF_WEEK` for **100%** of flights.
- Codes are cleaned before the checks (`" jfk"` → `"JFK"`), and wrong inputs raise an error instead of returning an unreliable prediction. *Added after a review:* before this, `XX`, `US`, an airline on a route it never flew, or a time like `2475` silently returned a prediction.
- **Holiday calendar fixed:** pandas' calendar counts Juneteenth (19 June, a federal holiday only since 2021), which the model never saw in 2015. `features.py` now uses the 2015 rules: 19 June 2026 gives `DAYS_TO_HOLIDAY` = 14 (as in 2015) instead of 0. *Since Phase 8b the website models no longer use this column; the fix still matters for Phases 6b and 7.*
- **Only the day of the date is used** (*added after a review*): `"2026-12-24 19:00"` is read as 24 December. Before, a time written after the date changed `DAYS_TO_HOLIDAY` and with it the prediction (probability 0.322 instead of 0.326).

**The year is not a feature.** From the date the model uses only the month and the day of week. A prediction for a 2026 date therefore means "how did flights in these conditions behave in 2015?". The website should say this clearly.

---

## 8.7 Checks
### Function vs. model on real rows (5 random flights)
| Flight | Date | Dep. | Real arr. | Function arr. | Delay: real row | Delay: function | Probability: real row | Probability: function |
|---|---|---|---|---|---|---|---|---|
| EV SHV→DFW | 2015-01-16 | 1220 | 1320 | 1325 | −2.7 | −2.3 | 0.270 | 0.252 |
| WN PHL→MCO | 2015-11-11 | 1210 | 1445 | 1445 | −10.2 | −10.2 | 0.111 | 0.111 |
| MQ DFW→GRR | 2015-03-03 | 930 | 1250 | 1300 | 4.6 | −0.1 | 0.229 | 0.223 |
| WN DAL→PHX | 2015-06-11 | 1030 | 1055 | 1105 | 0.1 | −0.1 | 0.155 | 0.164 |
| NK MSY→IAH | 2015-04-24 | 855 | 1005 | 1013 | 2.7 | −1.2 | 0.208 | 0.169 |

When the flight's schedule equals the route's typical schedule, the function gives exactly the model's prediction (WN PHL→MCO). Otherwise the small differences come only from the typical values in the route table (arrival 5–10 minutes off).

*Values of the 13-column models. With 14 columns the MQ DFW→GRR flight of 3 March 2015 got 0.523; without `DAYS_TO_HOLIDAY` it gets 0.229. The old model had learned that one day, which is the problem described in Phase 8b.*

### Example questions
| Flight | Date, time | Expected delay | Probability | Risk |
|---|---|---|---|---|
| AA JFK → LAX | 14 Oct, 07:00 | −17.6 min (early) | 5.2% | low |
| AA JFK → LAX | 14 Oct, 19:00 | −13.9 min | 13.3% | low |
| AA JFK → LAX | 26 Jun, 19:00 | −6.9 min | 26.9% | medium |
| AA JFK → LAX | 23 Dec, 19:00 | −1.7 min | **30.9%** | **high** |
| DL ATL → LGA | 26 Jun, 19:00 | **+4.1 min** | **31.9%** | **high** |

- The model follows the patterns found in Phase 7: the risk is lowest on an October morning and highest on December and summer evenings.
- The 23 December example was 50.4% (+13.4 min) with 14 columns. The model can no longer tell the days just before Christmas from other December Wednesdays; this is the price of the Phase 8b change.
- A **negative expected delay means an early arrival**; long flights often have extra time in the schedule. The website should show "about 20 min early".
- The expected delay is a **median** prediction, so it stays low even when the probability is high (31% → −2 min), because delays are very skewed (Phase 1). Showing both numbers together gives the clearest picture.

---

## 8.8 Are the risk levels meaningful?
First checked on the Phase 7 test predictions of **version B with 14 columns** (model trained on train + validation, flights never seen). This is a second look at the test predictions, but it only describes the fixed cut-offs; nothing is chosen from it. The same table for the 13-column website features, measured on validation, is in [Phase 8b](phase8b_report.md) and gives the same picture (11.2% / 21.4% / 33.4%); those are the numbers the website shows.

| Risk level | Share of flights | Mean predicted probability | Really delayed (> 15 min) | Median real delay |
|---|---|---|---|---|
| Low (< 0.17) | 61.2% | 9.4% | **11.3%** | −7 min |
| Medium (0.17–0.30) | 25.1% | 22.5% | **21.6%** | −3 min |
| High (≥ 0.30) | 13.7% | 40.7% | **35.4%** | +5 min |
| All flights | 100% | | 17.2% | |

- The real delay rate **rises clearly from level to level**: a "high" flight is delayed **about 3 times as often** as a "low" one (35.4% vs 11.3%), and about 2 times the average.
- **Calibration** (do the probabilities match reality?), checked with the mean predicted probability per level (column added after a review):
  - **Medium:** well calibrated (22.5% predicted, 21.6% real).
  - **High:** the model is **too pessimistic** by about 5 points (40.7% predicted, 35.4% real).
  - **Low:** the model is **slightly too optimistic** by about 2 points (9.4% predicted, 11.3% real).
  - So the probabilities are a little too extreme at both ends, but they rank flights correctly and are close to reality on average. For the website, the **risk level** is more reliable than the exact percentage; if a percentage is shown, it should be rounded (for example "about 40%") and not read as exact.
- Even in the "high" level, most flights (65%) are not delayed. The website should present the result as a **risk**, not as a yes/no answer.

---

## Outputs
| File | Location |
|---|---|
| `src/phase8_model_export.py`, `src/predict.py` | GitHub |
| `model/regression_model.joblib`, `model/classification_model.joblib`, `model/categories.joblib` | GitHub (`model/`) |
| `model/origin_traffic.csv`, `model/dest_traffic.csv`, `model/route_table.csv` | GitHub (`model/`) |
| `model/airline_list.csv`, `model/airport_list.csv`, `model/airline_routes.csv` | GitHub (`model/`) |
| `results/phase8_risk_levels.csv` | GitHub |
| Phase 8b: `src/phase8b_website_features.py`, `results/phase8b_*.csv` | GitHub |

**Using the model in the website** (Python, with `src/` on the path):
```python
import predict
files = predict.load_model_files("model")
predict.predict_flight(files, "AA", "JFK", "LAX", "2026-12-23", 1900)
# {'expected_delay_min': -1.7, 'delay_probability': 0.309, 'risk': 'high', 'arrival_time': 2219,
#  'arrival_source': 'route_table', 'scheduled_arrival_day': 0, 'predicted_arrival_time': 2217, 'predicted_arrival_day': 0}
```
The library versions must match [requirements.txt](../requirements.txt) (especially `lightgbm` and `scikit-learn`), otherwise the saved models may not load.

## Next phase
**Phase 9 — Presentation charts:** the most important figures from the saved results (delay distribution, correlation matrix, delay by month, model comparison, feature importance, confusion matrix, ROC curve).
