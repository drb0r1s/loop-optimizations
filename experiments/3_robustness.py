import time

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

from helpers.analyze_programs import analyze_programs

CPUS = ["xeon_e5_2695_v2", "xeon_e5_2680_v4"]

NUMBER_OF_PROGRAMS = 3000
SEEDS = [997, 998, 999]
NUMBER_OF_FOLDS = 5
MAX_ITERATIONS = 200

PROGRAM = ["memory_size_mb", "n_iterators", "n_computations", "n_buffers", "max_loop_depth", "n_top_level_loops", "n_nonconstant_iterators", "frac_nonconstant_iterators", "log_max_iteration_volume", "n_total_reads", "n_max_reads", "mean_computation_depth"]

LOOP_TRANSFORMATION_GROUPS = {
    "skew": ["n_S", "skew_abs_max"],
    "interchange": ["n_I"],
    "reversal": ["n_R"],
    "parallel": ["n_P", "parallel_level"],
    "tiling": ["n_T2", "n_T3", "tile_log_sum", "tile_factor_max"],
    "unroll": ["n_U", "unroll_factor"],
    "fusion": ["n_F"],
}

COLUMNS = PROGRAM + [column for group in LOOP_TRANSFORMATION_GROUPS.values() for column in group]
INDEX = {column: index for index, column in enumerate(COLUMNS)}

PROGRAM_INDEX = [INDEX[column] for column in PROGRAM]
LTG_INDEX = {key: [INDEX[column] for column in group] for key, group in LOOP_TRANSFORMATION_GROUPS.items()}

PARALLEL_COMBINATIONS = [("parallel", "tiling"), ("parallel", "interchange"), ("parallel", "skew"), ("parallel", "unroll")]

MODELS = {
    "Independent": [],
    "Independent & (Parallel, Tiling)": [("parallel", "tiling")],
    "Independent & Parallel Combinations": PARALLEL_COMBINATIONS,
    "Unrestricted": None,
}

def build_cst(ltg_pairs):
    if ltg_pairs is None:
        return None

    cst = [PROGRAM_INDEX + LTG_INDEX[group] for group in LOOP_TRANSFORMATION_GROUPS]

    for first_transformation, second_transformation in ltg_pairs:
        cst.append(PROGRAM_INDEX + LTG_INDEX[first_transformation] + LTG_INDEX[second_transformation])

    return cst

speedup_log_columns = [f"log_speedup_{cpu}" for cpu in CPUS]

df = pd.read_csv("data/looperset_table.csv", usecols = ["program_name", "n_transformations"] + COLUMNS + speedup_log_columns)
df = df[(df["n_transformations"] > 0) & df[speedup_log_columns].notna().all(axis = 1)]

programs = df["program_name"].unique()

start = time.time()
rows = []

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    random_program = rng.choice(programs, size = min(NUMBER_OF_PROGRAMS, len(programs)), replace = False)

    # Only the selected random programs remain in the data frame for model training.
    seed_df = df[df["program_name"].isin(random_program)].reset_index(drop = True)

    X = seed_df[COLUMNS].astype(float).values
    groups = seed_df["program_name"].values
    folds = list(GroupKFold(n_splits = NUMBER_OF_FOLDS).split(X, groups, groups))

    print(f"Seed [{seed}] | Rows: {len(seed_df)} | Programs: {seed_df['program_name'].nunique()}")
    print(f"Time: {time.time() - start:.0f}s")

    for cpu in CPUS:
        y = seed_df[f"log_speedup_{cpu}"].values

        for name, ltg_pairs in MODELS.items():
            cst = build_cst(ltg_pairs)

            for fold, (train_index, test_index) in enumerate(folds):
                model = HistGradientBoostingRegressor(max_iter = MAX_ITERATIONS, learning_rate = 0.1, max_leaf_nodes = 63, early_stopping = False, interaction_cst = cst, random_state = seed)
                model.fit(X[train_index], y[train_index])

                prediction = model.predict(X[test_index])

                spearman_within_program, selected_log_speedups, oracle_log_speedups, average_log_speedups = analyze_programs(groups[test_index], y[test_index], prediction)

                rows.append({
                    "seed": seed,
                    "cpu": cpu,
                    "model": name,
                    "fold": fold,
                    "rmse": np.sqrt(mean_squared_error(y[test_index], prediction)),
                    "r2": r2_score(y[test_index], prediction),
                    "spearman_within_program": spearman_within_program,
                    "selected_log_speedups": selected_log_speedups,
                    "oracle_log_speedups": oracle_log_speedups,
                    "average_log_speedups": average_log_speedups
                })

result_df = pd.DataFrame(rows)
result_df.to_csv("results/experiment_3_folds.csv", index = False)

key = ["seed", "cpu", "fold"]

base = result_df[result_df["model"] == "Independent"].set_index(key)["rmse"]
top = result_df[result_df["model"] == "Unrestricted"].set_index(key)["rmse"]

result_df = result_df.join(base.rename("rmse_independent"), on = key).join(top.rename("rmse_unrestricted"), on = key)
result_df["recovered_gap"] = (result_df["rmse_independent"] - result_df["rmse"]) / (result_df["rmse_independent"] - result_df["rmse_unrestricted"])

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)

for cpu in CPUS:
    cpu_result_df = result_df[result_df["cpu"] == cpu]
    
    summary_df = cpu_result_df.groupby("model")[["rmse", "r2", "spearman_within_program", "selected_log_speedups", "oracle_log_speedups", "average_log_speedups", "recovered_gap"]].agg(["mean", "std"])
    summary_df.to_csv(f"results/experiment_3_summary_{cpu}.csv")

    print(f"Summary for CPU: {cpu} over {len(SEEDS)} seeds and {NUMBER_OF_FOLDS} folds:")
    print(summary_df.round(3).to_string())

print(f"Time: {time.time() - start:.0f}s")