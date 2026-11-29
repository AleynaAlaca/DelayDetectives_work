# Phase 5b Report — Split Comparison: Month-Based vs Day-Based

**Status:** ✅ Done · **Date:** 2026-11-28 · **Code:** `src/phase5b_split_comparison.py` · **Results:** [`results/phase5b_split_comparison.csv`](../results/phase5b_split_comparison.csv), [`results/phase5b_day_split_by_month.csv`](../results/phase5b_day_split_by_month.csv)

## Goal
Phase 3 replaced the first, month-based split with a day-based split. This phase checks whether that choice changes the conclusions of Phase 5: the same models are trained with both splits and compared.

| Split | Train | Validation |
|---|---|---|
| **Day-based** (Phase 3, current) | 70% of the days of every month (4,040,848 flights) | 15% of the days of every month (853,977 flights) |
| **Month-based** (first plan) | January–August (3,299,725 flights) | September–October (801,657 flights) |

- Both splits are built from the **same rows** (`train.parquet` + `val.parquet`). The 52 locked test days are never loaded, so the month-based numbers are slightly different from the first attempt in Phase 3 (baseline 15.69 instead of 15.54).
- November–December (the test months of the month-based plan) are not used for evaluation.
- Before this comparison, the Phase 5 numbers were reproduced independently on a local machine from the raw CSV: baseline 18.80, LightGBM (l2) 20.32, LightGBM (l1) 18.17, chosen model 17.98 — identical to the Kaggle results.

## Done criterion
> The same models are evaluated with both splits, both splits are compared on the same flights, and one split is kept with a reason → **✅ Met**

---

## Results

### 1. Each split on its own validation set
| Model | Month | Day-based MAE | vs. baseline (18.80) | Month-based MAE | vs. baseline (15.69) |
|---|---|---|---|---|---|
| **Baseline (median)** | – | **18.80** | – | **15.69** | – |
| Ridge + median shift | no | 18.79 | ≈ 0 | 16.24 | **+0.55** (worse) |
| LightGBM (l2) | no | 20.37 | +1.57 | 19.45 | **+3.76** (worse) |
| LightGBM (l1), default | no | 18.23 | −0.56 | 15.30 | −0.38 |
| LightGBM (l1), default | cyclical | 18.17 | −0.63 | 15.35 | −0.34 |
| LightGBM (l1), chosen settings | no | 18.01 | −0.79 (4.2%) | **15.18** | **−0.50 (3.2%)** |
| LightGBM (l1), chosen settings | cyclical | **17.98** | **−0.82 (4.3%)** | 15.35 | −0.33 (2.1%) |

*Chosen settings = 300 trees, learning rate 0.1, 127 leaves (Phase 5).*

### 2. Both splits on the same flights
The two validation sets contain different flights, so their MAE values cannot be compared directly. Nine days are validation days in **both** splits (19, 21, 27, 30 September; 8, 11, 19, 21, 31 October; 137,619 flights). Neither model saw these days in training.

| Trained with | Month | MAE on the 9 common days | Gain over baseline |
|---|---|---|---|
| Day-based train | no | 13.73 | 0.82 |
| **Day-based train** | **cyclical** | **13.52** | **1.03** |
| Month-based train (Jan–Aug) | no | 14.21 | 0.54 |
| Month-based train (Jan–Aug) | cyclical | 14.37 | 0.38 |

### 3. The months are very different (day-based validation, month by month)
| Month | > 15 min late | Baseline MAE | Gain (no month) | Gain (cyclical month) |
|---|---|---|---|---|
| 1 | 17.5% | 19.27 | 0.85 | 0.46 |
| 2 | 21.8% | 21.77 | 0.63 | 0.77 |
| 3 | 14.1% | 15.41 | 0.75 | 0.64 |
| 4 | 13.8% | 16.14 | 0.62 | 0.55 |
| 5 | 22.8% | 22.37 | 0.94 | 0.92 |
| 6 | 23.7% | 22.58 | 0.78 | 1.16 |
| 7 | 21.4% | 21.48 | 1.20 | 1.43 |
| 8 | 19.7% | 20.11 | 0.77 | 0.77 |
| **9** | **11.3%** | **14.54** | 0.90 | 1.11 |
| **10** | **10.6%** | **14.56** | 0.75 | 0.97 |
| 11 | 17.3% | 20.00 | 0.54 | 0.56 |
| 12 | 14.3% | 17.42 | 0.58 | 0.38 |

### 4. Predicting the next month
Train on all earlier months, validate on month *m* (chosen settings). This repeats the month-based idea seven times instead of once.

| Validation month | Baseline MAE | Gain (no month) | Gain (cyclical month) |
|---|---|---|---|
| 4 | 17.85 | 0.16 | **−0.43** |
| 5 | 19.61 | 0.54 | 0.56 |
| 6 | 22.17 | 0.58 | 0.49 |
| 7 | 20.21 | 0.76 | 0.80 |
| 8 | 18.57 | 0.74 | 0.76 |
| 9 | 15.72 | 0.56 | 0.71 |
| 10 | 15.65 | 0.70 | 0.28 |
| **Average** | | **0.58** | **0.45** |

---

## Findings

### 1. A lower MAE with the month-based split does not mean a better model
The month-based MAE (15.18) is 2.8 minutes lower than the day-based MAE (17.98), but the **baseline** drops by almost the same amount (18.80 → 15.69). September and October are the two calmest months of the year (11% of flights late, against 20% in January–August), so every prediction looks better there, including the constant one. What the model adds is **smaller**: 0.50 min (3.2%) instead of 0.82 min (4.3%).
**An MAE value only has a meaning next to the baseline of the same flights.**

### 2. On the same flights, training on all months is better
On the nine common days the model trained with the day-based split reaches 13.52, the model trained on January–August 14.21 (best version of each). The day-based model has seen flights from every season, including other September and October days; the month-based model has never seen autumn.

### 3. The model choice does not depend on the split
The ranking is the same in both splits: **LightGBM (l1) > baseline > Ridge + median shift > LightGBM (l2)**. The conclusion of Phase 5 (LightGBM with the absolute-error objective) holds.

The month-based split is harder for the other models: Ridge + shift and LightGBM (l2) are now clearly **worse than the baseline**. Train and validation no longer look alike (train mean +5.9 / median −4, validation mean −0.6 / median −7), and a shift learned in January–August is wrong for September–October.

### 4. The fluctuation is in the data, not in the split method
The baseline MAE of a single month ranges from 14.5 (September, October) to 22.6 (June). A month-based split does not remove this; it fixes the validation set to the two easiest months. Whatever is measured, the gain of the model stays in the same range:

| How it is measured | Gain over baseline |
|---|---|
| Day-based split, Phase 3 days | 0.82 |
| Day-based split, three other random draws of the days | 0.75 – 0.95 |
| Month-based split (Sep–Oct) | 0.33 – 0.50 |
| Next month, months 4–10 | 0.16 – 0.80 |

The absolute MAE moves by several minutes with the choice of days or months; the gain moves much less. **The gain over the baseline is the number to report, and the test MAE in Phase 7 can differ from the validation MAE by about a minute without anything being wrong.**

### 5. The month feature is not reliable
| | No month | Cyclical month |
|---|---|---|
| Day-based split | 0.79 | **0.82** |
| Month-based split | **0.50** | 0.33 |
| Next month, average of months 4–10 | **0.58** | 0.45 |

With the day-based split the month adds 0.03 min. When the model has to predict months it has not seen, the month sometimes helps a little and sometimes hurts a lot (April −0.43, October 0.28 against 0.70). The dataset has only one year, so the model cannot tell a real seasonal pattern from what happened in that month of 2015.

---

## Decisions
1. **Keep the day-based split** as the main split. Train, validation and test are comparable, all seasons are in train, and it gives the better model on the same flights.
2. **Keep the month-based result as a robustness check**: on unseen future months the model still beats the baseline, by 0.3–0.5 min.
3. **The month feature stays in the final model, as a known limitation.** Without it the model would lose 0.03 min on the day-based validation set and avoid the risk seen in Finding 5. Phase 7 has already measured the final model (with the month feature) on the test set, so the model is not changed afterwards; the website should say that predictions repeat the seasonal pattern of 2015.
4. Always report MAE together with the baseline of the same set.

## Limitations
- The nine common days are a small sample (all in September–October).
- The day-based split measures prediction of unseen days in the same year; the month-based split measures prediction of unseen months. The website will predict flights of a later year, which neither split measures: all data is from 2015.
- In the day-based split the same days of the month are used in every month (the shuffle uses the same seed for each month), so the validation set has more Saturdays (11) than Wednesdays or Fridays (6). Three re-draws with independent seeds gave the same conclusion (gain 0.75–0.95). The split is not changed, so that Phases 4–8 stay consistent.
- RandomForest was not repeated with the month-based split (25 minutes per run; in Phase 5 it matched LightGBM (l2), which is covered here).

## Outputs
| File | Location |
|---|---|
| `src/phase5b_split_comparison.py` | GitHub |
| `results/phase5b_split_comparison.csv` | GitHub |
| `results/phase5b_day_split_by_month.csv` | GitHub |
