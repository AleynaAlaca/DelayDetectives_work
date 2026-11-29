"""
Phase 8b — Website Features: should DAYS_TO_HOLIDAY stay in the website model?

Found in a review of Phase 8: month + day of week + DAYS_TO_HOLIDAY together point to single days
of 2015. A model trained on all days can then replay what happened on one day of 2015, and the
website gives very different answers for the same flight in different weeks of the same month.

This script measures the problem and the cost of three options on validation:
    B                        version B as in Phases 6b-7 (14 columns)
    B, holiday within 7 days DAYS_TO_HOLIDAY capped at 7 (only "close to a holiday" is kept)
    B without holiday        DAYS_TO_HOLIDAY removed (13 columns)
All models are trained on train only. The test set is not used.

Runs on Kaggle with these inputs attached (Add Input):
    - Phase 3 notebook output    -> train.parquet, val.parquet
    - Phase 4 notebook output    -> preprocess.py
    - Phase 6b notebook output   -> features.py
Outputs (in /kaggle/working/results):
    phase8b_feature_check.csv      the three options: identifiable days, validation metrics, spread
    phase8b_risk_levels.csv        risk levels of the chosen option on validation
"""

# %% 8b.1 — Load train and validation, build the version B table
import os
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.metrics import mean_absolute_error, roc_auc_score, log_loss, f1_score

data_dir = None
code_dirs = []
for folder, subfolders, files in os.walk("/kaggle/input"):
    if "train.parquet" in files:
        data_dir = folder
    if "preprocess.py" in files or "features.py" in files:
        code_dirs.append(folder)

assert data_dir is not None, "train.parquet not found -> add Phase 3 notebook as Input"
assert len(code_dirs) == 2, "add Phase 4 (preprocess.py) and Phase 6b (features.py) as Input"

for folder in code_dirs:
    sys.path.append(folder)
import preprocess
import features

train = preprocess.add_features(pd.read_parquet(data_dir + "/train.parquet"))
val = preprocess.add_features(pd.read_parquet(data_dir + "/val.parquet"))

origin_traffic, dest_traffic = features.learn_traffic_tables(features.add_hour_and_route(train))
train = features.add_new_features(train, origin_traffic, dest_traffic)
val = features.add_new_features(val, origin_traffic, dest_traffic)

categories = features.learn_categories(train)
X_train = features.make_table(train, categories)
X_val = features.make_table(val, categories)

y_train = train["ARRIVAL_DELAY"]
y_val = val["ARRIVAL_DELAY"]
late_train = (y_train > 15).astype(int)
late_val = (y_val > 15).astype(int)

os.makedirs("/kaggle/working/results", exist_ok=True)
print("train:", X_train.shape, "| val:", X_val.shape)

# %% 8b.2 — The three options
options = {
    "B (14 columns)": "keep",
    "B, holiday within 7 days": "cap",
    "B without holiday (13 columns)": "drop",
}

def change(table, how):
    """Apply one option to a table that has a DAYS_TO_HOLIDAY column."""
    if how == "cap":
        table = table.copy()
        table["DAYS_TO_HOLIDAY"] = table["DAYS_TO_HOLIDAY"].clip(upper=7)
    if how == "drop":
        table = table.drop(columns=["DAYS_TO_HOLIDAY"])
    return table

print("Columns without holiday equal features.website_cols:",
      list(change(X_train, "drop").columns) == features.website_cols)

# %% 8b.3 — How many days of the year can the date columns point to exactly?
# The model sees a date only as month, day of week and (in version B) days to the nearest holiday.
# A day is "identifiable" when no other day of the year has the same values.
year = pd.DataFrame({"DATE": pd.date_range("2015-01-01", "2015-12-31")})
year["MONTH"] = year["DATE"].dt.month
year["DAY_OF_WEEK"] = year["DATE"].dt.dayofweek + 1
year["DAYS_TO_HOLIDAY"] = features.days_to_holiday(year["DATE"])

identifiable = {}
for name, how in options.items():
    date_values = change(year[["MONTH", "DAY_OF_WEEK", "DAYS_TO_HOLIDAY"]], how)
    days_per_value = date_values.groupby(list(date_values.columns)).size()
    identifiable[name] = int((days_per_value == 1).sum())
    print(name, "| identifiable days:", identifiable[name], "of", len(year))

# 2026 has the same calendar as 2015 (both start on a Thursday, no leap day),
# so every 2026 date gets exactly the values of the same date in 2015
same_weekday = (pd.date_range("2026-01-01", "2026-12-31").dayofweek == year["DATE"].dt.dayofweek).all()
print("2026 dates fall on the same weekdays as 2015:", same_weekday)

# %% 8b.4 — Flights for the spread check: the same flight on every same weekday of its month
# 2,000 random train flights; each one is copied to all days of 2015 with the same month and
# day of week (4 or 5 days). Only DAYS_TO_HOLIDAY differs between the copies.
sample = X_train.sample(2000, random_state=42).copy()
sample["FLIGHT_ID"] = range(len(sample))
sample["MONTH"] = train.loc[sample.index, "MONTH"].values

copies = sample.drop(columns=["DAYS_TO_HOLIDAY"]).astype({"DAY_OF_WEEK": int})
copies = copies.merge(year, on=["MONTH", "DAY_OF_WEEK"])
copies["DAY_OF_WEEK"] = pd.Categorical(copies["DAY_OF_WEEK"], categories=categories["DAY_OF_WEEK"])
print("flights:", len(sample), "| copies:", len(copies))

# %% 8b.5 — Train every option on train, measure on validation and on the copies
settings = dict(n_estimators=300, learning_rate=0.1, num_leaves=127, random_state=42, verbose=-1)
thresholds = np.arange(0.05, 0.51, 0.01)

results = []
val_probability = {}

for name, how in options.items():
    regression = LGBMRegressor(objective="l1", **settings).fit(change(X_train, how), y_train)
    classification = LGBMClassifier(objective="binary", **settings).fit(change(X_train, how), late_train)

    probability = classification.predict_proba(change(X_val, how))[:, 1]
    val_probability[name] = probability
    f1_values = [f1_score(late_val, probability >= t) for t in thresholds]

    copy_table = change(copies[features.model_cols], how)
    copies["delay"] = regression.predict(copy_table)
    copies["probability"] = classification.predict_proba(copy_table)[:, 1]
    spread = copies.groupby("FLIGHT_ID")[["delay", "probability"]].agg(lambda s: s.max() - s.min())

    results.append({
        "option": name,
        "identifiable_days": identifiable[name],
        "val_mae": mean_absolute_error(y_val, regression.predict(change(X_val, how))),
        "roc_auc": roc_auc_score(late_val, probability),
        "log_loss": log_loss(late_val, probability),
        "f1_at_0.17": f1_score(late_val, probability >= 0.17),
        "best_f1": max(f1_values),
        "best_threshold": thresholds[int(np.argmax(f1_values))],
        "spread_probability_median": spread["probability"].median(),
        "spread_probability_p90": spread["probability"].quantile(0.9),
        "spread_delay_median": spread["delay"].median(),
        "spread_delay_p90": spread["delay"].quantile(0.9),
    })
    print(name, "| validation MAE:", round(results[-1]["val_mae"], 3),
          "| ROC-AUC:", round(results[-1]["roc_auc"], 4),
          "| median spread of the probability:", round(results[-1]["spread_probability_median"], 3))

results_table = pd.DataFrame(results).round({"val_mae": 3, "roc_auc": 4, "log_loss": 4, "f1_at_0.17": 4,
                                             "best_f1": 4, "best_threshold": 2,
                                             "spread_probability_median": 3, "spread_probability_p90": 3,
                                             "spread_delay_median": 1, "spread_delay_p90": 1})
results_table.to_csv("/kaggle/working/results/phase8b_feature_check.csv", index=False)
print(results_table.to_string(index=False))

# %% 8b.6 — Risk levels of the chosen option on validation (low < 0.17 <= medium < 0.30 <= high)
chosen = "B without holiday (13 columns)"

levels = pd.DataFrame({"probability": val_probability[chosen], "actual_late": late_val.values,
                       "actual_delay": y_val.values})
levels["risk"] = pd.cut(levels["probability"], bins=[0, 0.17, 0.30, 1],
                        labels=["low", "medium", "high"], right=False)

risk_table = levels.groupby("risk", observed=True).agg(
    flights=("actual_late", "size"),
    mean_probability=("probability", "mean"),
    really_delayed=("actual_late", "mean"),
    median_delay=("actual_delay", "median"),
)
risk_table["share_of_flights"] = risk_table["flights"] / len(levels)
print(risk_table.round(3))
print("All validation flights delayed:", round(levels["actual_late"].mean(), 3))

risk_table.round(3).to_csv("/kaggle/working/results/phase8b_risk_levels.csv")
print(sorted(os.listdir("/kaggle/working/results")))
