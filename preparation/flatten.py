import csv, gzip, json, math, re, time
from statistics import median

ORIGINAL_DATASET = "data/pact25/looperset_v3_pact_validation_compact.jsonl.gz"
CPUS = ["xeon_e5_2695_v2", "xeon_e5_2680_v4"]
OUT = "../data/looperset_table.csv"

# Loop Skewing (S), Loop Interchange (I), Loop Reversal (R), Loop Parallelization (P), 2D Loop Tiling (T2), 3D Loop Tiling (T3), Loop Unrolling (U), Loop Fusion (F)
LOOP_TRANSFORMATIONS = ["S", "I", "R", "P", "T2", "T3", "U", "F"]
LOOP_TRANSFORMATIONS_REGEX = re.compile(r"^([A-Z][0-9]?)\((.*)\)$")

def to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def parse_schedule(schedule):
    loop_transformations_data = {f"n_{loop_transformation}": 0 for loop_transformation in LOOP_TRANSFORMATIONS}

    tile_log2_sum = 0.0
    tile_factor_max = 0

    unroll_factor = 0
    parallel_level = -1
    skew_abs_max = 0

    for loop_transformation_string in (schedule or "").split("|"):
        loop_transformation = LOOP_TRANSFORMATIONS_REGEX.match(loop_transformation_string.strip())

        if not loop_transformation or loop_transformation.group(1) not in LOOP_TRANSFORMATIONS:
            continue

        # Here we extract each property of the loop transformation.
        name = loop_transformation.group(1)
        
        loop_transformations_data[f"n_{name}"] += 1
        
        head = loop_transformation.group(2).partition("comps=")[0]
        head_parts = [head_part.strip() for head_part in head.split(",") if head_part.strip()]

        levels = [to_int(head_part[1:]) for head_part in head_parts if head_part.startswith("L")]
        levels = [level for level in levels if level is not None] # Getting rid of the empty levels.

        # Other values in head that are not levels (tile sizes, unrolling factor).
        values = [to_int(head_part) for head_part in head_parts if not head_part.startswith("L")]
        values = [value for value in values if value is not None] # Getting rid of the empty values.

        # 2D Loop Tiling, 3D Loop Tiling
        if name in ("T2", "T3"):
            for value in values:
                if value > 0:
                    tile_log2_sum += math.log2(value)
                    tile_factor_max = max(tile_factor_max, value)

        # Loop Unrolling
        elif name == "U" and values:
            unroll_factor = max(unroll_factor, values[0])

        # Loop Parallelization
        elif name == "P" and levels:
            parallel_level = levels[0] if parallel_level < 0 else min(parallel_level, levels[0])

        # Loop Skewing
        elif name == "S" and values:
            skew_abs_max = max(skew_abs_max, max(abs(value) for value in values))

    loop_transformations_data["n_transformations"] = sum(loop_transformations_data[f"n_{loop_transformation}"] for loop_transformation in LOOP_TRANSFORMATIONS)
    loop_transformations_data["n_distinct_loop_transformations"] = sum(1 for loop_transformation in LOOP_TRANSFORMATIONS if loop_transformations_data[f"n_{loop_transformation}"] > 0)
        
    loop_transformations_data["tile_log2_sum"] = tile_log2_sum
    loop_transformations_data["tile_factor_max"] = tile_factor_max
        
    loop_transformations_data["unroll_factor"] = unroll_factor
        
    loop_transformations_data["parallel_level"] = parallel_level
    loop_transformations_data["skew_abs_max"] = skew_abs_max

    return loop_transformations_data

def get_program_features(annotation):
    iterators = annotation.get("iterators") or {}
    computations = annotation.get("computations") or {}
    buffers = annotation.get("buffers") or {}

    def depth(name):
        visited = set()
        depth_level = 1

        current = iterators[name].get("parent_iterator")

        while current in iterators and current not in visited:
            visited.add(current)
            depth_level += 1

            current = iterators[current].get("parent_iterator")

        return depth_level

    depths = [depth(iterator) for iterator in iterators]

    n_top = sum(1 for value in iterators.values() if value.get("parent_iterator") not in iterators)

    iterator_bounds = {}
    nonconstant_iterators = 0

    for iterator_name, iterator_metadata in iterators.items():
        lower_bound = to_int(iterator_metadata.get("lower_bound"))
        upper_bound = to_int(iterator_metadata.get("upper_bound"))

        if lower_bound is None or upper_bound is None:
            nonconstant_iterators += 1

        else:
            iterator_bounds[iterator_name] = max(upper_bound - lower_bound, 1)

    iteration_volumes = [sum(math.log2(iterator_bounds[iterator_name]) for iterator_name in (computation.get("iterators") or []) if iterator_name in iterator_bounds) for computation in computations.values()]
    reads = [len(computation.get("accesses") or []) for computation in computations.values()]
    computation_depth = [len(computation.get("iterators") or []) for computation in computations.values()]

    return {
        "memory_size_mb": annotation.get("memory_size"),
        "n_iterators": len(iterators),
        "n_computations": len(computations),
        "n_buffers": len(buffers),
        "max_loop_depth": max(depths) if depths else 0,
        "n_top_level_loops": n_top,
        "n_nonconstant_iterators": nonconstant_iterators,
        "frac_nonconstant_iterators": nonconstant_iterators / len(iterators) if iterators else 0,
        "log2_max_iteration_volume": max(iteration_volumes) if iteration_volumes else 0,
        "n_total_reads": sum(reads),
        "n_max_reads": max(reads) if reads else 0,
        "mean_computation_depth": sum(computation_depth) / len(computation_depth) if computation_depth else 0,
    }

def main():
    start = time.time()
    writer = None

    # Processed and skipped programs.
    n_processed = 0
    n_skipped = 0

    n_rows = 0

    valid_cpu_counts = {cpu: 0 for cpu in CPUS}
    n_both_valid = 0

    with gzip.open(ORIGINAL_DATASET, "rt", encoding="utf-8") as fin, open(OUT, "w", newline="", encoding="utf-8") as fout:
        for line in fin:
            n_processed += 1

            try:
                program = json.loads(line)
                
                program_features = get_program_features(program["program_annotation"])
                initial_execution_time = program.get("initial_execution_time") or {}
                rows = []

                for index, schedule in enumerate(program["schedules_list"]):
                    execution_times = schedule.get("execution_times") or {}
                    
                    row = {
                        "program_name": program["program_name"],
                        "schedule_index": index
                    }

                    row.update(program_features)
                    row.update(parse_schedule(schedule.get("schedule_str")))

                    row["schedule"] = schedule.get("schedule_str")

                    is_valid = False

                    for cpu in CPUS:
                        speedup_log = ""
                        init_log = ""

                        base_execution_time = initial_execution_time.get(cpu)
                        cpu_execution_times = execution_times.get(cpu)

                        if base_execution_time and base_execution_time > 0:
                            init_log = math.log2(base_execution_time)

                        if base_execution_time and base_execution_time > 0 and cpu_execution_times:
                            median_execution_time = median(cpu_execution_times)

                            if median_execution_time > 0:
                                speedup_log = math.log2(base_execution_time / median_execution_time)
                                is_valid = True

                        row[f"log2_speedup_{cpu}"] = speedup_log
                        row[f"log2_initial_ms_{cpu}"] = init_log

                    if is_valid:
                        rows.append(row)

            except Exception as _:
                n_skipped += 1
                continue

            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(fout, fieldnames = list(row.keys()))
                    writer.writeheader()

                writer.writerow(row)

                n_rows += 1

                found_speedups = [row[f"log2_speedup_{cpu}"] != "" for cpu in CPUS]

                for cpu, count in zip(CPUS, found_speedups):
                    valid_cpu_counts[cpu] += count

                n_both_valid += all(found_speedups)

    print("The downloaded dataset has been flattened.")
    print(f"[PROGRAMS] Read: {n_processed} | Skipped (erros): {n_skipped}")
    print(f"[ROWS] Written: {n_rows} | Location: {OUT}")

    for cpu in CPUS:
        print(f"Rows with a label for {cpu}: {valid_cpu_counts[cpu]}")

    print(f"Rows with labels for both CPUs: {n_both_valid}")

    print(f"Time: {time.time() - start:.0f}s")

main()