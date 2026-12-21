import time

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

CPUS = ["xeon_e5_2695_v2", "xeon_e5_2680_v4"]

NUMBER_OF_PROGRAMS = 3000
NUMBER_OF_FOLDS = 5
SEED = 999

speedup_log_columns = [f"log_speedup_{cpu}" for cpu in CPUS]

# Here we would remove "schedule" column right away, since it contains a textual representation of the optimization schedule, useless for our ML models.
df = pd.read_csv("../data/looperset_table.csv", usecols = lambda column: column != "schedule")
df = df[(df["n_transformations"] > 0) & df[speedup_log_columns].notna().all(axis = 1)]

rng = np.random.default_rng(SEED)

programs = df["program_name"].unique()
random_programs = rng.choice(programs, size = min(NUMBER_OF_PROGRAMS, len(programs)), replace = False)

# Only the selected random programs remain in the data frame for model training.
df = df[df["program_name"].isin(random_programs)].reset_index(drop = True)

feature_columns = [column for column in df.columns if column not in {"program_name", "schedule_index"} and not column.startswith("log_speedup_") and not column.startswith("log_initial_")]

X = df[feature_columns].astype(float).values
groups = df["program_name"].values
folds = list(GroupKFold(n_splits = NUMBER_OF_FOLDS).split(X, groups, groups))

print(f"Rows: {len(df)} | Programs: {df['program_name'].nunique()} | Features: {len(feature_columns)} | Folds: {NUMBER_OF_FOLDS}")

models = {
    "Baseline (No Speedup)": lambda: DummyRegressor(strategy = "constant", constant = 0.0),
    "Baseline (Mean)": lambda: DummyRegressor(strategy = "mean"),
    "Ridge (Linear)": lambda: make_pipeline(StandardScaler(), Ridge(alpha = 1.0)),
    "Kernel RBF + Ridge": lambda: make_pipeline(
        StandardScaler(),
        Nystroem(kernel = "rbf", gamma = 0.03, n_components = 300, random_state = SEED),
        Ridge(alpha = 1.0)),
    "Random Forest": lambda: RandomForestRegressor(n_estimators = 100, min_samples_leaf = 3, max_samples = 0.3, n_jobs = -1, random_state = SEED),
    "Gradient Boosting": lambda: HistGradientBoostingRegressor(max_iter = 300, learning_rate = 0.1, max_leaf_nodes = 63, early_stopping = False, random_state = SEED)
}

def analyze_programs(program_names, speedup_log, predicted_speedup_log):
    result_df = pd.DataFrame({
        "program_names": program_names,
        "speedup_log": speedup_log,
        "predicted_speedup_log": predicted_speedup_log
    })

    spearman_within_program = []
    selected_log_speedups = []
    oracle_log_speedups = []
    average_log_speedups = []

    for _, program_rows in result_df.groupby("program_names"):
        # We need at least 3 samples per program to calculate meaningful evaluation metrics.
        if len(program_rows) < 3:
            continue

        if program_rows["speedup_log"].nunique() > 1 and program_rows["predicted_speedup_log"].nunique() > 1:
            spearman_r = spearmanr(program_rows["predicted_speedup_log"], program_rows["speedup_log"]).correlation

            if not np.isnan(spearman_r):
                spearman_within_program.append(spearman_r)

        selected_log_speedups.append(program_rows["speedup_log"].values[int(np.argmax(program_rows["predicted_speedup_log"].values))])
        oracle_log_speedups.append(program_rows["speedup_log"].max())
        average_log_speedups.append(program_rows["speedup_log"].mean())

    return (np.mean(spearman_within_program) if spearman_within_program else np.nan, np.mean(selected_log_speedups), np.mean(oracle_log_speedups), np.mean(average_log_speedups))

start = time.time()
rows = []

for cpu in CPUS:
    y = df[f"log_speedup_{cpu}"].values

    for fold, (train_index, test_index) in enumerate(folds, start = 1):
        print(f"CPU [{cpu}] (Fold {fold} / {NUMBER_OF_FOLDS}): {time.time() - start:.0f}s")

        for name, create_model in models.items():
            model = create_model()
            model.fit(X[train_index], y[train_index])

            prediction = model.predict(X[test_index])

            spearman_within_program, selected_log_speedups, oracle_log_speedups, average_log_speedups = analyze_programs(groups[test_index], y[test_index], prediction)

            rows.append({
                "cpu": cpu,
                "model": name,
                "fold": fold,
                "rmse": np.sqrt(mean_squared_error(y[test_index], prediction)),
                "mae": mean_absolute_error(y[test_index], prediction),
                "r2": r2_score(y[test_index], prediction),
                "spearman_within_program": spearman_within_program,
                "selected_log_speedups": selected_log_speedups,
                "oracle_log_speedups": oracle_log_speedups,
                "average_log_speedups": average_log_speedups
            })

result_df = pd.DataFrame(rows)
result_df.to_csv("../results/experiment_1_folds.csv", index = False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)

metrics = ["rmse", "mae", "r2", "spearman_within_program", "selected_log_speedups", "oracle_log_speedups", "average_log_speedups"]

for cpu in CPUS:
    summary_df = result_df[result_df["cpu"] == cpu].groupby("model", sort = False)[metrics].agg(["mean", "std"])
    summary_df.to_csv(f"../results/experiment_1_summary_{cpu}.csv")

    print(f"Summary for CPU: {cpu}:")
    print(summary_df.round(3).to_string())

print(f"Time: {time.time() - start:.0f}s")