import time, itertools

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

CPUS = ["xeon_e5_2695_v2", "xeon_e5_2680_v4"]

NUMBER_OF_PROGRAMS = 3000
NUMBER_OF_FOLDS = 5
SEED = 999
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

PAIRS = list(itertools.combinations(LOOP_TRANSFORMATION_GROUPS.keys(), 2))

speedup_log_columns = [f"log_speedup_{cpu}" for cpu in CPUS]

df = pd.read_csv("../data/looperset_table.csv", usecols = ["program_name", "n_transformations"] + COLUMNS + speedup_log_columns)
df = df[(df["n_transformations"] > 0) & df[speedup_log_columns].notna().all(axis = 1)]

rng = np.random.default_rng(SEED)

programs = df["program_name"].unique()
random_programs = rng.choice(programs, size = min(NUMBER_OF_PROGRAMS, len(programs)), replace = False)

# Only the selected random programs remain in the data frame for model training.
df = df[df["program_name"].isin(random_programs)].reset_index(drop = True)

X = df[COLUMNS].astype(float).values
groups = df["program_name"].values
folds = list(GroupKFold(n_splits = NUMBER_OF_FOLDS).split(X, groups, groups))

print(f"Rows: {len(df)} | Programs: {df['program_name'].nunique()} | Features: {len(COLUMNS)} | Folds: {NUMBER_OF_FOLDS}")

# Testing how often do transformations occur together.

ltg_df = pd.DataFrame({
    "skew": df["n_S"] > 0,
    "interchange": df["n_I"] > 0,
    "reversal": df["n_R"] > 0,
    "parallel": df["n_P"] > 0,
    "tiling": (df["n_T2"] + df["n_T3"]) > 0,
    "unroll": df["n_U"] > 0,
    "fusion": df["n_F"] > 0,
})

print("Share of schedules containing each loop transformation group:")
print(ltg_df.mean().round(3).to_string())

ltg_cooccurrence_rows = []

for first_transformation, second_transformation in PAIRS:
    # Actual proportion of schedules containing both optimization groups.
    observed_proportion = (ltg_df[first_transformation] & ltg_df[second_transformation]).mean()
    # Proportion expected to contain both groups if their occurrences were statistically independent.
    expected_proportion = ltg_df[first_transformation].mean() * ltg_df[second_transformation].mean()

    ltg_cooccurrence_rows.append({
        "pair": f"{first_transformation} & {second_transformation}",
        "observed_proportion": observed_proportion,
        "expected_proportion": expected_proportion,
        "ltg_cooccurrence": observed_proportion / expected_proportion if expected_proportion > 0 else np.nan
    })

ltg_cooccurrence_df = pd.DataFrame(ltg_cooccurrence_rows).sort_values("ltg_cooccurrence")
ltg_cooccurrence_df.to_csv("../results/experiment_2_cooccurrence.csv", index = False)

print("Co-occurrence of loop transformation group pairs (observed / expected)")
print(ltg_cooccurrence_df.round(3).to_string(index = False))

def get_cv_scores(y, cst):
    cv_scores = []

    for train_index, test_index in folds:
        model = HistGradientBoostingRegressor(max_iter = MAX_ITERATIONS, learning_rate = 0.1, max_leaf_nodes = 63, early_stopping = False, interaction_cst = cst, random_state = SEED)
        model.fit(X[train_index], y[train_index])

        prediction = model.predict(X[test_index])

        cv_scores.append((np.sqrt(mean_squared_error(y[test_index], prediction)), r2_score(y[test_index], prediction)))

    return np.array(cv_scores) # [RMSE, R2]

additive_cst = [PROGRAM_INDEX + LTG_INDEX[group] for group in LOOP_TRANSFORMATION_GROUPS]

summary_rows = []
pair_rows = []

start = time.time()

for cpu in CPUS:
    y = df[f"log_speedup_{cpu}"].values

    print(f"CPU [{cpu}]")

    additive_cv_scores = get_cv_scores(y, additive_cst)
    unrestricted_cv_scores = get_cv_scores(y, None)

    rmse_difference = additive_cv_scores[:, 0] - unrestricted_cv_scores[:, 0]

    print(f"[Additive Independence Model] RMSE | Mean: {additive_cv_scores[:, 0].mean():.3f} | Standard Deviation: {additive_cv_scores[:, 0].std():.3f}")
    print(f"[Unrestricted Independence Model] RMSE | Mean: {unrestricted_cv_scores[:, 0].mean():.3f} | Standard Deviation: {unrestricted_cv_scores[:, 0].std():.3f}")

    print(f"[RMSE Difference] | Mean: {rmse_difference.mean():.3f} | Standard Deviation: {rmse_difference.std():.3f}")

    print(f"Unrestricted Independence Model was better in {(rmse_difference > 0).sum()} / {NUMBER_OF_FOLDS} folds.")
    print(f"Time: {time.time() - start:.0f}s")

    summary_rows.append({
        "cpu": cpu,
        "rmse_additive_independence_mean": additive_cv_scores[:, 0].mean(),
        "rmse_additive_independence_stddev": additive_cv_scores[:, 0].std(),
        "r2_additive_independence": additive_cv_scores[:, 1].mean(),
        "rmse_unrestricted_independence_mean": unrestricted_cv_scores[:, 0].mean(),
        "rmse_unrestricted_independence_stddev": unrestricted_cv_scores[:, 0].std(),
        "r2_unrestricted_independence": unrestricted_cv_scores[:, 1].mean(),
        "rmse_difference_mean": rmse_difference.mean(),
        "rmse_difference_stddev": rmse_difference.std(),
    })

    for first_transformation, second_transformation in PAIRS:
        cst = additive_cst + [PROGRAM_INDEX + LTG_INDEX[first_transformation] + LTG_INDEX[second_transformation]]
        cv_scores = get_cv_scores(y, cst)

        current_rmse_difference = additive_cv_scores[:, 0] - cv_scores[:, 0]
        share = current_rmse_difference.mean() / rmse_difference.mean() if rmse_difference.mean() > 0 else np.nan

        pair_rows.append({
            "cpu": cpu,
            "pair": f"{first_transformation} & {second_transformation}",
            "rmse_difference_mean": current_rmse_difference.mean(),
            "rmse_difference_stddev": current_rmse_difference.std(),
            "rmse_difference_share": share
        })

        print(f"[{first_transformation} & {second_transformation}] RMSE Difference | Mean: {current_rmse_difference.mean():.4f} | Standard Deviation: {current_rmse_difference.std()} ({100 * share:5.1f}%)")
        print(f"Time: {time.time() - start:.0f}s")

pd.DataFrame(summary_rows).to_csv("../results/experiment_2_summary.csv", index = False)

pairs = pd.DataFrame(pair_rows)
pairs.to_csv("../results/experiment_2_pairs.csv", index = False)

print("Pair ranking by CPU")

pair_ranking = pairs.pivot(index = "pair", columns="cpu", values="rmse_difference_mean")
pair_ranking = pair_ranking[CPUS].sort_values(CPUS[0], ascending = False)

print(pair_ranking.round(4).to_string())

spearman_r = spearmanr(pair_ranking[CPUS[0]], pair_ranking[CPUS[1]])

print(f"Cross-CPU agreement of pair ranking: Spearman r = {spearman_r.correlation:.3f} (p = {spearman_r.pvalue:.4f})")
print(f"Time: {time.time() - start:.0f}s")