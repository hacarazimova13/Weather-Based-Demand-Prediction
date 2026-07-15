import os
import time
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error


print("Starting cloud scalability experiment...")


DATA_PATH = "data/processed/final_dataset.parquet"
OUTPUT_PATH = "outputs/tables/cloud_scalability_results.csv"

os.makedirs("outputs/tables", exist_ok=True)


print("Loading dataset...")
df = pd.read_parquet(DATA_PATH)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


target = "load"

features = [
    "lag_1",
    "lag_24",
    "hour",
    "day_of_week",
    "month",
    "temperature_c",
    "humidity",
    "temp_squared"
]

X = df[features]
y = df[target]


best_params = {
    "n_estimators": 599,
    "max_depth": 7,
    "learning_rate": 0.05361080791746795,
    "subsample": 0.6882991084263588,
    "colsample_bytree": 0.9996303719745209,
    "min_child_weight": 9,
    "gamma": 1.3064257656392155,
    "objective": "reg:squarederror",
    "random_state": 42,
    "n_jobs": -1
}


dataset_sizes = [10000, 20000, 35000, 45000]

results = []


for size in dataset_sizes:
    print(f"\nRunning experiment for dataset size: {size}")

    df_subset = df.iloc[:size].copy()

    X_subset = df_subset[features]
    y_subset = df_subset[target]

    tscv = TimeSeriesSplit(n_splits=3)

    mae_scores = []
    rmse_scores = []
    fold_times = []

    total_start = time.time()

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X_subset), start=1):
        X_train = X_subset.iloc[train_idx]
        X_test = X_subset.iloc[test_idx]
        y_train = y_subset.iloc[train_idx]
        y_test = y_subset.iloc[test_idx]

        model = xgb.XGBRegressor(**best_params)

        start = time.time()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        end = time.time()

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        runtime = end - start

        mae_scores.append(mae)
        rmse_scores.append(rmse)
        fold_times.append(runtime)

        print(
            f"Fold {fold}: "
            f"MAE={mae:.4f}, "
            f"RMSE={rmse:.4f}, "
            f"Training Time={runtime:.4f}s"
        )

    total_end = time.time()

    results.append({
        "Dataset_Size": size,
        "MAE": np.mean(mae_scores),
        "RMSE": np.mean(rmse_scores),
        "Avg_Fold_Training_Time_sec": np.mean(fold_times),
        "Total_Experiment_Time_sec": total_end - total_start
    })


results_df = pd.DataFrame(results)

print("\n=== CLOUD SCALABILITY RESULTS ===")
print(results_df)

results_df.to_csv(OUTPUT_PATH, index=False)

print(f"\nResults saved to: {OUTPUT_PATH}")
print("Cloud scalability experiment completed successfully.")

