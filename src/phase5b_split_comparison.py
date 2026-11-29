"""
Phase 5b — Split Comparison: month-based vs day-based

Goal: check whether the conclusions of Phase 5 depend on how the data was split.
The same models are trained with two splits and compared:
    day-based   : days of every month shuffled into train / validation (Phase 3, current)
    month-based : train = January-August, validation = September-October (first plan)

Only the rows of train.parquet and val.parquet are used. The 52 locked test days are
never loaded, and November-December (the test months of the month-based plan) are
never used for evaluation in the month-based split.

Runs on Kaggle with two inputs attached (Add Input), same as Phase 5:
    - Phase 3 notebook output   -> train.parquet, val.parquet
    - Phase 4 notebook output   -> preprocess.py
Output (in /kaggle/working/results):
    phase5b_split_comparison.csv
"""

# %% 5b.1 — Load train and validation (not test)
import os
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

input_root = os.environ.get("DD_INPUT", "/kaggle/input")
output_dir = os.environ.get("DD_OUTPUT", "/kaggle/working/results")

data_dir = None
code_dir = None
for folder, subfolders, files in os.walk(input_root):
    if "train.parquet" in files:
        data_dir = folder
    if "preprocess.py" in files:
        code_dir = folder

assert data_dir is not None, "train.parquet not found -> add Phase 3 notebook as Input"
assert code_dir is not None, "preprocess.py not found -> add Phase 4 notebook as Input"

sys.path.append(code_dir)
import preprocess

day_train = preprocess.add_features(pd.read_parquet(data_dir + "/train.parquet"))
day_val = preprocess.add_features(pd.read_parquet(data_dir + "/val.parquet"))

os.makedirs(output_dir, exist_ok=True)
print("day-based   train:", len(day_train), "| val:", len(day_val))

# %% 5b.2 — Month-based split, built from the same rows (locked test days stay out)
all_rows = pd.concat([day_train, day_val], ignore_index=True)

month_train = all_rows[all_rows["MONTH"] <= 8]
month_val = all_rows[all_rows["MONTH"].isin([9, 10])]

print("month-based train:", len(month_train), "| val:", len(month_val))
print("days: train", month_train["DATE"].nunique(), "| val", month_val["DATE"].nunique())

# %% 5b.3 — How alike are train and validation in each split?
target = "ARRIVAL_DELAY"

for name, tr, va in [("day-based", day_train, day_val), ("month-based", month_train, month_val)]:
    for part_name, part in [("train", tr), ("val", va)]:
        print(name, part_name,
              "| mean", round(part[target].mean(), 2),
              "| median", part[target].median(),
              "| >15 min late", round((part[target] > 15).mean() * 100, 1), "%",
              "| months", part["MONTH"].nunique())

# %% 5b.4 — Helpers: train a model on one part, predict another part
chosen = {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 127}
results = []

def lgbm_predict(tr, va, use_month, objective, settings):
    categories = preprocess.learn_categories(tr)
    X_tr = preprocess.make_lgbm_table(tr, categories, use_month)
    X_va = preprocess.make_lgbm_table(va, categories, use_month)
    model = LGBMRegressor(objective=objective, random_state=42, verbose=-1, **settings)
    model.fit(X_tr, tr[target])
    return model.predict(X_va)

def ridge_shift_predict(tr, va):
    prep = preprocess.make_onehot_preprocessor(use_month=False)
    X_tr = prep.fit_transform(tr)
    X_va = prep.transform(va)
    model = Ridge(alpha=1.0).fit(X_tr, tr[target])
    shift = np.median(tr[target] - model.predict(X_tr))
    return model.predict(X_va) + shift

def add_result(split, evaluated_on, model, month, tr, va, pred):
    baseline = mean_absolute_error(va[target], np.full(len(va), tr[target].median()))
    mae = mean_absolute_error(va[target], pred)
    results.append({"split": split, "evaluated_on": evaluated_on, "model": model, "month": month,
                    "flights": len(va), "baseline_mae": baseline, "val_mae": mae,
                    "gain": baseline - mae, "gain_percent": (baseline - mae) / baseline * 100})
    print(split, "|", evaluated_on, "|", model, "| month:", month,
          "| baseline", round(baseline, 2), "| MAE", round(mae, 2), "| gain", round(baseline - mae, 2))

# %% 5b.5 — The same models with both splits, each on its own validation set
predictions = {}

for split, tr, va in [("day-based", day_train, day_val), ("month-based", month_train, month_val)]:
    add_result(split, "own validation", "Ridge + median shift", "no", tr, va, ridge_shift_predict(tr, va))
    add_result(split, "own validation", "LightGBM (l2)", "no", tr, va, lgbm_predict(tr, va, False, "l2", {}))
    add_result(split, "own validation", "LightGBM (l1)", "no", tr, va, lgbm_predict(tr, va, False, "l1", {}))
    add_result(split, "own validation", "LightGBM (l1)", "cyclical", tr, va, lgbm_predict(tr, va, True, "l1", {}))
    for use_month, label in [(False, "no"), (True, "cyclical")]:
        pred = lgbm_predict(tr, va, use_month, "l1", chosen)
        predictions[(split, label)] = pred
        add_result(split, "own validation", "LightGBM (l1) chosen settings", label, tr, va, pred)

# %% 5b.6 — Both splits on the SAME flights: validation days of the day-based split in Sep-Oct
# Neither model saw these days in training, so this is the only direct comparison.
common = day_val[day_val["MONTH"].isin([9, 10])]
print("Common days:", sorted(common["DATE"].dt.strftime("%m-%d").unique()), "| flights:", len(common))

for split, tr in [("day-based", day_train), ("month-based", month_train[~month_train["DATE"].isin(common["DATE"])])]:
    for use_month, label in [(False, "no"), (True, "cyclical")]:
        pred = lgbm_predict(tr, common, use_month, "l1", chosen)
        add_result(split, "common Sep-Oct days", "LightGBM (l1) chosen settings", label, tr, common, pred)

# %% 5b.7 — Day-based validation, month by month (how different are the months?)
by_month = pd.DataFrame({
    "MONTH": day_val["MONTH"].values,
    "late_15": (day_val[target] > 15).values * 100,
    "baseline": (day_val[target] - day_train[target].median()).abs().values,
    "model_no_month": np.abs(day_val[target].values - predictions[("day-based", "no")]),
    "model_month": np.abs(day_val[target].values - predictions[("day-based", "cyclical")]),
}).groupby("MONTH").mean()
by_month["gain_no_month"] = by_month["baseline"] - by_month["model_no_month"]
by_month["gain_month"] = by_month["baseline"] - by_month["model_month"]
print(by_month.round(2))

# %% 5b.8 — Predicting the next month: train on all earlier months, validate on month m
# (months 4-10 only; November and December stay untouched)
for m in range(4, 11):
    tr = all_rows[all_rows["MONTH"] < m]
    va = all_rows[all_rows["MONTH"] == m]
    for use_month, label in [(False, "no"), (True, "cyclical")]:
        pred = lgbm_predict(tr, va, use_month, "l1", chosen)
        add_result("next month", "month " + str(m), "LightGBM (l1) chosen settings", label, tr, va, pred)

# %% 5b.9 — Save
results_table = pd.DataFrame(results).round(2)
results_table.to_csv(output_dir + "/phase5b_split_comparison.csv", index=False)
by_month.round(2).to_csv(output_dir + "/phase5b_day_split_by_month.csv")
print(results_table.to_string(index=False))
