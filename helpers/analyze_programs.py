import numpy as np
import pandas as pd

from scipy.stats import spearmanr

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