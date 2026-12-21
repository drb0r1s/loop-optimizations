import itertools

import numpy as np
import pandas as pd

CPUS = ["xeon_e5_2695_v2", "xeon_e5_2680_v4"]

LOOP_TRANSFORMATION_GROUPS = {
    "skew": ["n_S"],
    "interchange": ["n_I"],
    "reversal": ["n_R"],
    "parallel": ["n_P"],
    "tiling": ["n_T2", "n_T3"],
    "unroll": ["n_U"],
    "fusion": ["n_F"],
}

PAIRS = list(itertools.combinations(LOOP_TRANSFORMATION_GROUPS.keys(), 2))
BOOTSTRAP_ITERATIONS = 500

speedup_log_columns = [f"log_speedup_{cpu}" for cpu in CPUS]

columns = ["program_name", "n_transformations"] + sorted({column for group in LOOP_TRANSFORMATION_GROUPS.values() for column in group}) + speedup_log_columns

df = pd.read_csv("data/looperset_table.csv", usecols = columns)
df = df[(df["n_transformations"] > 0) & df[speedup_log_columns].notna().all(axis = 1)].reset_index(drop = True)

program_name_ids, _ = pd.factorize(df["program_name"])
programs = int(program_name_ids.max()) + 1

transformation_presence = {key: (df[column].sum(axis = 1) > 0).values for key, column in LOOP_TRANSFORMATION_GROUPS.items()}

print(f"Rows: {len(df)} | Programs: {programs}")

rng = np.random.default_rng(0)

bootstrap_weights = rng.multinomial(programs, np.full(programs, 1.0 / programs), size = BOOTSTRAP_ITERATIONS).astype(float)

rows = []

for cpu in CPUS:
    y = df[f"log_speedup_{cpu}"].values

    program_mean = np.bincount(program_name_ids, weights = y, minlength = programs) / np.bincount(program_name_ids, minlength = programs)
    program_speedup = y - program_mean[program_name_ids]

    for first_transformation, second_transformation in PAIRS:
        # Presence: None (0), First (1), Second (2), Both (3)
        cell = transformation_presence[first_transformation].astype(int) + 2 * transformation_presence[second_transformation].astype(int)

        speedup_sums = np.zeros((programs, 4))
        speedup_counts = np.zeros((programs, 4))

        for i in range(4):
            mask = cell == i

            speedup_sums[:, i] = np.bincount(program_name_ids, weights = program_speedup * mask, minlength = programs)
            speedup_counts[:, i] = np.bincount(program_name_ids, weights = mask.astype(float), minlength = programs)

        speedup_means = speedup_sums.sum(0) / speedup_counts.sum(0)
        contrast = speedup_means[3] - speedup_means[2] - speedup_means[1] + speedup_means[0]
        
        with np.errstate(divide = "ignore", invalid = "ignore"):
            bootstrap_means = (bootstrap_weights @ speedup_sums) / (bootstrap_weights @ speedup_counts)

        bootstrap_contrasts = bootstrap_means[:, 3] - bootstrap_means[:, 2] - bootstrap_means[:, 1] + bootstrap_means[:, 0]
        lower_confidence_bound, upper_confidence_bound = np.nanpercentile(bootstrap_contrasts, [2.5, 97.5])

        rows.append({
            "cpu": cpu,
            "pair": f"{first_transformation} & {second_transformation}",
            "contrast": contrast,
            "lower_confidence_bound": lower_confidence_bound,
            "upper_confidence_bound": upper_confidence_bound,
            "zero_excluded": bool(lower_confidence_bound > 0 or upper_confidence_bound < 0),
            "mean_none": speedup_means[0],
            "mean_first_only": speedup_means[1],
            "mean_second_only": speedup_means[2],
            "mean_both": speedup_means[3],
            "n_both": int(speedup_counts[:, 3].sum()),
        })

result_df = pd.DataFrame(rows)
result_df.to_csv("results/experiment_4_contrasts.csv", index = False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)

for cpu in CPUS:
    cpu_result_df = result_df[result_df["cpu"] == cpu].copy()
    cpu_result_df = cpu_result_df.reindex(cpu_result_df["contrast"].abs().sort_values(ascending = False).index)

    print(f"CPU [{cpu}] Interaction Contrast")
    print(cpu_result_df[["pair", "contrast", "lower_confidence_bound", "upper_confidence_bound", "zero_excluded", "n_both"]].round(3).to_string(index = False))

    parallel_tiling = cpu_result_df[cpu_result_df["pair"] == "parallel & tiling"].iloc[0]

    print(f"[Parallel & Tiling] Mean speedup relative to program mean | None: {parallel_tiling.mean_none:+.3f} | Parallel only: {parallel_tiling.mean_first_only:+.3f} | Tiling only: {parallel_tiling.mean_second_only:+.3f} | Both: {parallel_tiling.mean_both:+.3f}")

print("Paired Model Comparisons")

result_df = pd.read_csv("results/experiment_3_folds.csv")

comparison_pairs = [
    ("Independent", "Independent & (Parallel, Tiling)"),
    ("Independent & (Parallel, Tiling)", "Independent & Parallel Combinations"),
    ("Independent & (Parallel, Tiling)", "Unrestricted"),
    ("Independent & Parallel Combinations", "Unrestricted")
]

for cpu in CPUS:
    summary_df = result_df[result_df["cpu"] == cpu].pivot_table(index = ["seed", "fold"], columns = "model", values = ["rmse", "selected_log_speedups"])

    print(f"CPU [{cpu}]")

    for first_transformation, second_transformation in comparison_pairs:
        rmse_improvement = summary_df["rmse"][first_transformation] - summary_df["rmse"][second_transformation] # Lower error.
        selected_log_speedups_improvement = summary_df["selected_log_speedups"][second_transformation] - summary_df["selected_log_speedups"][first_transformation] # Better schedules.

        print(f"{first_transformation} -> {second_transformation}")
        print(f"[RMSE Improvement] Mean: {rmse_improvement.mean():+.4f} | Standard Deviation: {rmse_improvement.std():.4f} | Better in: {(rmse_improvement > 0).sum()} / {len(rmse_improvement)}")
        print(f"[Selected log2 Speedups Improvement] Mean: {selected_log_speedups_improvement.mean():+.4f} | Standard Deviation: {selected_log_speedups_improvement.std():.4f} | Better in: {(selected_log_speedups_improvement > 0).sum()} / {len(selected_log_speedups_improvement)}")