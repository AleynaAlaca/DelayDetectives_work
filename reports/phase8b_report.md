# Phase 8b Report — Website Features: `DAYS_TO_HOLIDAY` Removed

**Status:** ✅ Done · **Date:** 2026-11-29 · **Code:** `src/phase8b_website_features.py` · **Results:** [`results/phase8b_feature_check.csv`](../results/phase8b_feature_check.csv), [`results/phase8b_risk_levels.csv`](../results/phase8b_risk_levels.csv)

## Goal
A review of Phase 8 found that the website model gives **very different answers for the same flight in different weeks of the same month**. This phase finds the cause, measures three ways to fix it on validation, and changes the website model.

**The test set is not used in this phase.** All models here are trained on train and measured on validation.

## Done criterion
> The cause is shown with numbers, the options are compared on validation only, and the website model no longer changes its answer between weeks for the same flight → **✅ Met**

---

## The problem
The model never sees the date itself. In version B it sees three date columns: **month**, **day of week** and **`DAYS_TO_HOLIDAY`**. Together these three values are almost a date:

| Date columns | Days of 2015 that no other day shares its values with |
|---|---|
| Month + day of week | 0 of 365 |
| Month + day of week + `DAYS_TO_HOLIDAY` | **337 of 365** |

- For 337 days, the three values point to **exactly one day of 2015**. The model can then learn "what happened on 28 December 2015" (for example one storm) instead of "what December Mondays are usually like".
- This does not show up in Phases 6b and 7: validation and test days were never in training, so there was nothing to replay. **The Phase 7 test result is not affected.**
- It does show up on the website: the Phase 8 models are trained on **all 365 days**, and 2026 has the same calendar as 2015 (same weekday on every date), so every 2026 date maps exactly onto one remembered day of 2015.

### What a user saw (website function, models trained on all data)
| Flight | Dates | Before (14 columns) | After (13 columns) |
|---|---|---|---|
| AA DFW → ORD, 17:00, Mondays | 7 / 14 / 21 / 28 Dec 2026 | 13.9% / 13.9% / 19.3% / **49.8%** | 19.6% on all four |
| WN MDW → DEN, 17:00, Wednesdays | 4 / 11 / 18 / 25 Mar 2026 | **41.9%** / 12.4% / 14.2% / 24.6% | 24.8% on all four |

The same airline, route, time, month and weekday went from "low" to "high" risk only because of the week. None of these dates is close to a holiday in the sense the feature was meant for (4 March is 16 days from the nearest holiday).

---

## Options compared (validation)
Same models and settings as Phases 6b–7 (LightGBM, 300 trees, learning rate 0.1, 127 leaves), trained on train. Only the holiday column differs.

**Spread** = for 2,000 random train flights, each flight is copied to every day of 2015 with the same month and weekday (4 or 5 days); the spread is the highest minus the lowest prediction among the copies. It shows how much the answer moves when only the week changes.

| Option | Identifiable days | Validation MAE | ROC-AUC | Log loss | F1 at 0.17 | Spread of probability: median / 90th pct | Spread of delay: median / 90th pct |
|---|---|---|---|---|---|---|---|
| B (14 columns, Phases 6b–7) | 337 | **17.877** | **0.6798** | **0.4355** | **0.3730** | 0.095 / 0.311 | 4.6 / 13.6 min |
| B, `DAYS_TO_HOLIDAY` capped at 7 | 119 | 17.959 | 0.6690 | 0.4401 | 0.3643 | 0.031 / 0.209 | 1.3 / 9.2 min |
| **B without `DAYS_TO_HOLIDAY` (13 columns)** | **0** | 17.902 | 0.6719 | 0.4362 | 0.3647 | **0 / 0** | **0 / 0 min** |
| *A (Phase 6b, for reference)* | *0* | *17.980* | *0.6721* | *0.4358* | *0.3651 (at 0.18)* | | |

Baseline MAE on validation: 18.80.

- **With 14 columns, one flight in ten moves by more than 31 percentage points between weeks** (and 13.6 minutes of expected delay). That is larger than the whole distance between "low" and "high" risk.
- **Capping at 7 days does not solve it.** The idea was to keep only "close to a holiday", but 119 days are still identifiable, the spread stays large, and the validation results are *worse* than removing the column.
- **Removing the column costs little:** MAE +0.025 min (17.877 → 17.902), ROC-AUC −0.008, log loss +0.0007.
- **Regression keeps most of the Phase 6b gain** without it: 17.980 (A) → 17.902, that is 0.078 of the 0.103 min. The gain came mainly from the route.
- **Classification goes back to version A's level** (ROC-AUC 0.6719 vs 0.6721). This matches Phase 7, where the classification gain of version B did not repeat on test (A 0.678, B 0.677): that part of the validation gain was not robust.

## Decision
**The website models use version B without `DAYS_TO_HOLIDAY` (13 columns).**

| Reason | Detail |
|---|---|
| The website must not replay single days | With 13 columns no day is identifiable; the same flight on the same weekday of a month always gets the same answer |
| Small cost | 0.025 min MAE and 0.008 ROC-AUC on validation |
| The lost part did not hold on test anyway | Phase 7: B's classification gain over A disappeared on test |
| Simpler | One input less; the website no longer needs the holiday calendar for the model |

The classification threshold stays **0.17**: on validation the 13-column model's best F1 is 0.3647 at 0.18 and also 0.3647 at 0.17, so there is no reason to move it.

`features.py` keeps `model_cols` (14 columns) for Phases 6b and 7, which stay reproducible, and adds `website_cols` (13 columns) for Phase 8 and `predict.py`.

---

## Risk levels of the website features (validation)
Low < 0.17 ≤ medium < 0.30 ≤ high, checked on the validation predictions of the 13-column model trained on train (days never seen in training):

| Risk level | Share of flights | Mean predicted probability | Really delayed (> 15 min) | Median real delay |
|---|---|---|---|---|
| Low (< 0.17) | 57.1% | 9.9% | **11.2%** | −7 min |
| Medium (0.17–0.30) | 27.9% | 22.5% | **21.4%** | −3 min |
| High (≥ 0.30) | 14.9% | 39.8% | **33.4%** | +3 min |
| All flights | 100% | | 17.4% | |

- The real delay rate still rises clearly from level to level: "high" is delayed **3 times as often** as "low".
- Calibration is as in Phase 8: medium is close (22.5% predicted, 21.4% real), high is too pessimistic by about 6 points, low slightly too optimistic.
- These are the numbers the website shows under "Reading the result".

---

## What this does not fix
- **The website model is not tested.** The test set was used once in Phase 7 for version B with 14 columns, and it is not opened again. For the 13-column model only the validation numbers above exist. Its test performance is expected to be close to Phase 7 (validation differs by 0.025 min and 0.008 ROC-AUC), but this was not measured.
- **Holiday information is lost.** The model can no longer tell 23 December from another December Wednesday: AA JFK → LAX at 19:00 on 23 December goes from 50.4% to 30.9%. Part of the old number was real holiday traffic and part was the memory of 23 December 2015 itself; with one year of data the two cannot be separated.
- **Month + day of week is still only 4 or 5 days of 2015.** "A Monday in December" is an average of four Mondays of one year. More years of data would be needed to learn stable seasonal patterns (Phase 7 already notes that performance on another year was not measured).

## Outputs
| File | Location |
|---|---|
| `src/phase8b_website_features.py` | GitHub |
| `results/phase8b_feature_check.csv`, `results/phase8b_risk_levels.csv` | GitHub |
| `src/features.py` (`website_cols`), `src/predict.py`, `src/phase8_model_export.py` | GitHub (changed) |
| `model/regression_model.joblib`, `model/classification_model.joblib` | GitHub (retrained with 13 columns) |

**How the model files were rebuilt:** `src/phase8_model_export.py` was run outside Kaggle with the library versions in `requirements.txt`. As a check, the unchanged script was run first: it gave exactly the model files that were in the repository (largest difference between predictions on 200,000 flights: 0; all tables identical). The 13-column models were then exported with the changed script.
