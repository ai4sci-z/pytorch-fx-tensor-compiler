"""Recompute the Project5 benchmark metrics from samples without CUDA."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import geometric_mean, median
from uuid import UUID


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DECODER_CASES = {
    ("prefill", 1, 128), ("prefill", 1, 512), ("prefill", 1, 1024),
    ("decode", 1, 128), ("decode", 8, 512), ("decode", 32, 2048),
}
GENERATION_CASES = {(batch, length) for batch in (1, 8, 32) for length in (128, 512, 2048)}
DYNAMIC_SEQUENCE = [
    [1, 1536], [8, 1536], [32, 1536], [128, 1536],
    [8, 2048], [32, 2048], [128, 2048], [8, 1536],
    [1, 1536], [32, 1536], [8, 2048], [32, 2048],
]
DYNAMIC_MODES = ("inductor-dynamic", "mini-dynamic")
BUCKET_MODES = ("mini-bucket", "mini-bucket-full-coverage")
SIZE_OBLIVIOUS_MODES = ("inductor-size-oblivious", "mini-size-oblivious")
MODES = ("eager", "inductor", "mini")
REPEATS = 5
ROW_SOFTMAX_SHAPES = ((17, 1), (31, 127), (257, 513), (1024, 1536), (64, 4096))
ROW_SOFTMAX_OPS = ["row_amax", "sub", "exp", "row_sum", "div"]
ROW_FALLBACKS = {
    "noncontiguous", "width_limit", "wrong_axis", "empty_axis", "rank_3", "unsupported_op",
    "cross_row_broadcast", "distinct_domains", "scalar_divisor", "signed_zero_amax",
    "signed_zero_amax_division",
}
LAYOUT_CASES = (
    ("contiguous_offset", "gapped_row_major", (1, 0), ((19, 37), (129, 257), (1024, 1023)), (4, 8, 12)),
    ("transpose", "gapped_transpose", (0, 1), ((31, 17), (257, 127), (1023, 1024)), (0, 0, 0)),
    ("permute_offset", "gapped_permute", (1, 3, 2, 0),
     ((3, 5, 7, 13), (7, 31, 13, 17), (13, 59, 31, 47)), (4, 8, 12)),
)
COMPILE_FIELDS = ("fx_captures", "lowered_graphs", "generated_sources", "triton_specializations")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, description):
    if not condition:
        raise ValueError(description)


def gpu_uuid(value):
    return UUID(value.removeprefix("GPU-"))


def single_card_environment(root):
    data = load(root / "environment.json")
    indices = data["gpu_indices"]
    require(len(indices) == 1 and type(indices[0]) is int and indices[0] >= 0,
            "Expected one physical GPU index in environment.json")
    index = indices[0]
    require(set(data["gpus"]) == {str(index)}, "GPU index and environment records disagree")
    gpu = data["gpus"][str(index)]
    require(gpu["name"] == "NVIDIA L40" and gpu_uuid(gpu["uuid"]).int != 0,
            "Expected an identified NVIDIA L40 in environment.json")
    require(data["model"] == MODEL and data["revision"] == REVISION,
            "Unexpected checkpoint in environment.json")
    return index, gpu


def check_device(value, gpu, path):
    require(isinstance(value, str) and gpu_uuid(value) == gpu_uuid(gpu["uuid"]),
            f"GPU UUID mismatch in {path}: {value!r}")


def checked_samples(samples, description, *, repeats=REPEATS):
    require(
        len(samples) == repeats and all(math.isfinite(sample) and sample > 0 for sample in samples),
        f"Expected {repeats} positive samples for {description}",
    )
    return samples


def checked_median(samples, reported, description, *, repeats=REPEATS):
    actual = median(checked_samples(samples, description, repeats=repeats))
    require(math.isclose(actual, reported, rel_tol=1e-8), f"Median mismatch for {description}")
    return actual


def verify_compile(path, *, repeats=REPEATS, gpu=None):
    data = load(path)
    if gpu is not None:
        require(len(data["samples"]) == 2 * repeats, f"Unexpected compile row count in {path}")
        for sample in data["samples"]:
            check_device(sample.get("device_uuid"), gpu, path)
    results = {}
    for mode in ("inductor", "mini"):
        rows = [row for row in data["samples"] if row["mode"] == mode]
        require({row["trial"] for row in rows} == set(range(1, repeats + 1)), f"Missing {mode} compile trial")
        require(all(row["shape"] == [8, 1536] for row in rows), f"Unexpected {mode} compile shape")
        results[mode] = {
            field: checked_median([row[field] for row in rows], data["medians"][mode][field],
                                  f"{mode} {field}", repeats=repeats)
            for field in ("first_call_s", "warm_ms", "peak_allocated_bytes")
        }
        results[mode]["wrapper_plus_first_call_s"] = median(
            row["wrapper_setup_s"] + row["first_call_s"] for row in rows
        )
    return results


def verify_smoke_generation(path, *, gpu=None):
    data = load(path)
    backend = data["mini_backend"]
    require(data["revision"] == REVISION and backend in ("projection", "projection-gemv", "projection-policy"),
            f"Unexpected single-card smoke configuration in {path}")
    if gpu is not None:
        check_device(data.get("gpu_uuid"), gpu, path)
        require(data["repeats"] == 1, f"Unexpected smoke sample count in {path}")
    require(len(data["cases"]) == 1, f"Expected one smoke generation case in {path}")
    row = data["cases"][0]
    require(row["generated_tokens"] >= 2, f"Smoke case must generate multiple tokens in {path}")
    gemv = row.get("gemv_per_graph")
    if backend == "projection-policy":
        require((row["batch"], row["prompt_tokens"]) == (1, 128), f"Unexpected policy smoke case in {path}")
        verify_policy_lowering(data, row, path)
    else:
        gemv_matches = gemv == [0, 112] if backend == "projection-gemv" else gemv in (None, [0, 0])
        require(row["rewrites_per_graph"] == [0, 56] and gemv_matches,
                f"Unexpected Qwen projection lowering counts in {path}")
    for mode in ("inductor", "mini"):
        comparison = row["correctness_against_eager"][mode]
        require(comparison["greedy_token_agreement"] == 1 and
                comparison["teacher_forced_logits"]["normalized_rmse"] <= 0.06,
                f"Smoke generation correctness failure for {mode} in {path}")
    return {
        "batch": row["batch"], "prompt_tokens": row["prompt_tokens"],
        "generated_tokens": row["generated_tokens"], "rewrites_per_graph": row["rewrites_per_graph"],
        "gemv_per_graph": gemv, "median": row["median"],
        "correctness": row["correctness_against_eager"],
    }


def verify_dynamic(root, prefix, modes=DYNAMIC_MODES, *, repeats=REPEATS, gpu=None, legacy_smoke=False):
    results = {}
    for mode in modes:
        cold, warm = [], []
        for trial in range(1, repeats + 1):
            for suffix, measurements in (("", cold), ("_warm", warm)):
                path = root / f"{prefix}{trial}{suffix}.json"
                record = load(path)[mode]
                if gpu is not None:
                    require(record["gpu"] == gpu["name"], f"GPU name mismatch in {path}")
                    if not legacy_smoke or "gpu_uuid" in record:
                        check_device(record.get("gpu_uuid"), gpu, path)
                result = record["results"]
                calls = result["calls"]
                require(record["shape_sequence"] == DYNAMIC_SEQUENCE and
                        [call["shape"] for call in calls] == DYNAMIC_SEQUENCE,
                        f"Unexpected dynamic sequence in {path}")
                for counter, field in (("compiles", "new_compiles"),
                                       ("inductor_compiles", "new_inductor_compiles")):
                    require(result[counter] == sum(call[field] for call in calls),
                            f"Inconsistent {counter} for {mode} in {path}")
                require(result["recompiles"] == max(result["compiles"] - 1, 0),
                        f"Inconsistent outer recompile count for {mode} in {path}")
                if "fallback_compiles" in result:
                    require(result["size_oblivious"] == (mode in SIZE_OBLIVIOUS_MODES) and
                            result["fallback_compiles"] == sum(call["new_fallback_compiles"] for call in calls) and
                            result["dynamo_captures"] == result["compiles"] + result["fallback_compiles"],
                            f"Inconsistent Dynamo capture counts for {mode} in {path}")
                if gpu is not None:
                    checked_samples([call["call_ms"] for call in calls], f"{path} {mode}",
                                    repeats=len(DYNAMIC_SEQUENCE))
                    for counter in ("fx_graph_cache_hit", "fx_graph_cache_miss", "fx_graph_cache_bypass"):
                        require(result[counter] == sum(call["cache_events"][counter] for call in calls),
                                f"Inconsistent {counter} for {mode} in {path}")
                measurements.append(result)
        results[mode] = {
            "dynamo_recompiles_per_run": [row["recompiles"] for row in cold],
            "cold_inductor_compiles_per_run": [row["inductor_compiles"] for row in cold],
            "cold_calls_reusing_compilers_per_run": [row["compiler_reuse_calls"] for row in cold],
            "cold_triton_calls_per_run": [row.get("triton_calls", 0) for row in cold],
            "calls_per_run": len(DYNAMIC_SEQUENCE),
            "cold_first_call_ms_median": median(row["calls"][0]["call_ms"] for row in cold),
            "cold_sequence_ms_median": median(sum(call["call_ms"] for call in row["calls"]) for row in cold),
            "warm_first_call_ms_median": median(row["calls"][0]["call_ms"] for row in warm),
            "warm_sequence_ms_median": median(sum(call["call_ms"] for call in row["calls"]) for row in warm),
            "warm_fx_cache_hits": sum(row["fx_graph_cache_hit"] for row in warm),
            "warm_fx_cache_queries": sum(row["fx_graph_cache_hit"] + row["fx_graph_cache_miss"] for row in warm),
        }
        if all("fallback_compiles" in row for row in cold):
            results[mode].update({
                "cold_outer_dynamo_captures_per_run": [row["compiles"] for row in cold],
                "cold_fallback_dynamo_captures_per_run": [row["fallback_compiles"] for row in cold],
                "cold_total_dynamo_captures_per_run": [row["dynamo_captures"] for row in cold],
            })
        if all("triton_specializations" in row for row in cold):
            results[mode]["cold_triton_specializations_per_run"] = [row["triton_specializations"] for row in cold]
    return results


def dynamic_thresholds(results):
    baseline = results["inductor-dynamic"]
    assessments = {}
    for mode, candidate in results.items():
        if mode == "inductor-dynamic":
            continue
        baseline_recompiles = median(baseline["dynamo_recompiles_per_run"])
        candidate_recompiles = median(candidate["dynamo_recompiles_per_run"])
        reduction = 100 * (1 - candidate_recompiles / baseline_recompiles) if baseline_recompiles else None
        queries = candidate["warm_fx_cache_queries"]
        hit_pct = 100 * candidate["warm_fx_cache_hits"] / queries if queries else None
        cold_ratio = candidate["cold_sequence_ms_median"] / baseline["cold_sequence_ms_median"]
        assessments[mode] = {
            "outer_dynamo_recompile_reduction_pct": reduction,
            "warm_fx_cache_hit_pct": hit_pct,
            "cold_sequence_ratio": cold_ratio,
            "meets_all_goals": (reduction is not None and reduction >= 50
                                and hit_pct is not None and hit_pct >= 90 and cold_ratio <= 1.2),
        }
    return assessments


def verify_decoder(path, *, repeats=REPEATS, require_full=True, gpu=None, expected_modes=None):
    data = load(path)
    require(data["revision"] == REVISION, f"Unexpected checkpoint in {path}")
    if gpu is not None:
        check_device(data.get("gpu_uuid"), gpu, path)
        require(data["model"] == MODEL and data["dtype"] == "BF16" and data["layer_index"] == 0
                and data["repeats"] == repeats, f"Unexpected decoder configuration in {path}")
        if "weight_mutation_guard" in data:
            require(data["weight_mutation_guard"]["mutated_output_error"]["max_abs"] == 0,
                    f"Projection weight mutation fallback failed in {path}")
    rows = []
    keys = set()
    for row in data["cases"]:
        phase, batch, length = key = (row["phase"], row["batch"], row["length"])
        require(key not in keys, f"Duplicate decoder case {key}")
        keys.add(key)
        if expected_modes is not None:
            require(set(row["samples_ms"]) == expected_modes, f"Missing decoder mode for {key} in {path}")
        if gpu is not None:
            if "output_errors" in row:
                output_errors = [error for comparisons in row["output_errors"].values()
                                 for error in comparisons.values()]
            else:
                output_errors = list(row["normalized_output_errors"].values())
            kv_errors = [error for errors in row["new_kv_errors"].values() for error in errors]
            require(output_errors and (phase != "decode" or kv_errors)
                    and all(0 <= error["normalized_rmse"] <= 0.025 for error in output_errors + kv_errors),
                    f"Decoder output or KV correctness failure for {key} in {path}")
            if "gemv_policy" in row["samples_ms"]:
                packing = row["packing"]["gemv_policy"]
                require(packing["groups"] == (2 if phase == "decode" else 1)
                        and packing["gemv_sites"] == (4 if phase == "decode" and batch == 1 else 0),
                        f"Unexpected decoder lowering counts for {key} in {path}")
        timings = {
            mode: checked_median(samples, row["median_ms"][mode], f"{key} {mode}", repeats=repeats)
            for mode, samples in row["samples_ms"].items()
        }
        rows.append({"phase": phase, "batch": batch, "length": length, "median_ms": timings,
                     "latency_reduction_pct": {
                         mode: 100 * (1 - value / timings["inductor"])
                         for mode, value in timings.items() if mode not in ("eager", "inductor")
                     }})
    if require_full:
        require(keys == DECODER_CASES, f"Decoder case matrix is incomplete in {path}")
    geomean = {
        mode: 100 * (1 - geometric_mean(row["median_ms"][mode] / row["median_ms"]["inductor"] for row in rows))
        for mode in rows[0]["latency_reduction_pct"]
    }
    return {"cases": rows, "geomean_latency_reduction_pct": geomean}


def decoder_thresholds(results, mode):
    geomean = results["geomean_latency_reduction_pct"][mode]
    minimum = min(row["latency_reduction_pct"][mode] for row in results["cases"])
    return {
        "geomean_latency_reduction_pct": geomean,
        "minimum_case_latency_reduction_pct": minimum,
        "meets_all_goals": geomean >= 15 and minimum >= -5,
    }


def generation_row(row, *, repeats=REPEATS):
    key = row["batch"], row["prompt_tokens"]
    require(row["generated_tokens"] == 128, f"Wrong generation length for {key}")
    metrics = ("ttft_ms", "tpot_ms", "output_tokens_per_s", "peak_allocated_bytes")
    p95 = {}
    medians = {}
    for mode in MODES:
        samples = row["samples"][mode]
        medians[mode] = {
            metric: checked_median([sample[metric] for sample in samples], row["median"][mode][metric],
                                   f"{key} {mode} {metric}", repeats=repeats)
            for metric in metrics
        }
        p95[mode] = sorted(sample["ttft_ms"] for sample in samples)[math.ceil(0.95 * len(samples)) - 1]
        require(math.isclose(p95[mode], row["p95_ttft_ms"][mode], rel_tol=1e-8), f"P95 mismatch for {key} {mode}")
    baseline, candidate = medians["inductor"], medians["mini"]
    tpot = 100 * (1 - candidate["tpot_ms"] / baseline["tpot_ms"])
    throughput = 100 * (candidate["output_tokens_per_s"] / baseline["output_tokens_per_s"] - 1)
    ttft = 100 * (p95["mini"] / p95["inductor"] - 1)
    allocated = 100 * (candidate["peak_allocated_bytes"] / baseline["peak_allocated_bytes"] - 1)
    return {
        "batch": key[0], "prompt_tokens": key[1],
        "tpot_reduction_pct": tpot, "throughput_change_pct": throughput,
        "p95_ttft_change_pct": ttft, "peak_allocated_change_pct": allocated,
        "meets_all_goals": tpot >= 8 and throughput >= 10 and ttft <= 5 and allocated <= 5,
    }


def verify_generation(paths, repeat_path, *, gpu=None):
    cases = {}
    for path in [*paths, repeat_path]:
        data = load(path)
        require(data["revision"] == REVISION and data["mini_backend"] == "projection",
                f"Unexpected generation configuration in {path}")
        rows = [generation_row(row) for row in data["cases"]]
        if gpu is not None:
            check_device(data.get("gpu_uuid"), gpu, path)
            require(data["model"] == MODEL and data["dtype"] == "BF16" and data["decoder_layers"] == 28
                    and data["inductor_cuda_graphs"] is False and data["repeats"] == REPEATS,
                    f"Unexpected generation settings in {path}")
            for metrics, row in zip(rows, data["cases"]):
                require(row["rewrites_per_graph"] == [0, 56] and row["gemv_per_graph"] == [0, 0],
                        f"Unexpected projection lowering counts in {path}")
                correctness = {**row["correctness_against_eager"],
                               "mini_vs_inductor": row["correctness_against_inductor"]}
                for mode in ("inductor", "mini", "mini_vs_inductor"):
                    comparison = correctness[mode]
                    require(0 <= comparison["teacher_forced_logits"]["normalized_rmse"] <= 0.06
                            and 0 <= comparison["greedy_token_agreement"] <= 1,
                            f"Generation correctness evidence out of bounds for {mode} in {path}")
                metrics["correctness"] = correctness
        if path == repeat_path:
            require(len(rows) == 1 and (rows[0]["batch"], rows[0]["prompt_tokens"]) == (1, 128),
                    "Unexpected generation repeat case")
            repeat = rows[0]
            continue
        for row in rows:
            key = row["batch"], row["prompt_tokens"]
            require(key not in cases, f"Duplicate generation case {key}")
            cases[key] = row
    require(set(cases) == GENERATION_CASES, "Generation case matrix is incomplete")
    repeat_label = "same_card_repeat" if gpu is not None else "holdout"
    return {
        "cases": [cases[key] for key in sorted(cases)], repeat_label: repeat,
        "median_tpot_reduction_pct": median(row["tpot_reduction_pct"] for row in cases.values()),
        "median_throughput_change_pct": median(row["throughput_change_pct"] for row in cases.values()),
        "cases_meeting_all_goals": sum(row["meets_all_goals"] for row in cases.values()),
    }


def verify_generation_gemv(paths, diagnostic_path=None, *, repeats=REPEATS, gpu=None):
    def check_file(path, sample_count):
        data = load(path)
        if gpu is not None:
            check_device(data.get("gpu_uuid"), gpu, path)
        require(data["revision"] == REVISION and data["mini_backend"] == "projection-gemv"
                and data["dtype"] == "BF16" and data["decoder_layers"] == 28
                and data["inductor_cuda_graphs"] is False and data["repeats"] == sample_count,
                f"Unexpected GEMV generation configuration in {path}")
        require(len(data["cases"]) == 1, f"Expected one GEMV generation case in {path}")
        row = data["cases"][0]
        require(row["rewrites_per_graph"] == [0, 56] and row["gemv_per_graph"] == [0, 112],
                f"Unexpected GEMV lowering counts in {path}")
        correctness = {**row["correctness_against_eager"],
                       "mini_vs_inductor": row["correctness_against_inductor"]}
        for mode in ("inductor", "mini", "mini_vs_inductor"):
            comparison = correctness[mode]
            error = comparison["teacher_forced_logits"]["normalized_rmse"]
            require(0 <= error <= 0.06 and comparison["greedy_token_agreement"] == 1,
                    f"GEMV generation correctness failure for {mode} in {path}")
        return {
            **generation_row(row, repeats=sample_count), "ttft_samples_per_mode": sample_count,
            "greedy_token_agreement_to_inductor": correctness["mini_vs_inductor"]["greedy_token_agreement"],
            "normalized_rmse_to_inductor": correctness["mini_vs_inductor"]["teacher_forced_logits"]["normalized_rmse"],
        }

    rows = [check_file(path, repeats) for path in paths]
    require(sorted((row["batch"], row["prompt_tokens"]) for row in rows)
            == [(1, 128), (1, 512), (1, 2048)], "GEMV generation case matrix is incomplete")
    result = {
        "cases": sorted(rows, key=lambda row: row["prompt_tokens"]),
        "median_tpot_reduction_pct": median(row["tpot_reduction_pct"] for row in rows),
        "median_throughput_change_pct": median(row["throughput_change_pct"] for row in rows),
        "cases_meeting_all_goals": sum(row["meets_all_goals"] for row in rows),
    }
    if diagnostic_path is not None:
        diagnostic = check_file(diagnostic_path, 20)
        require((diagnostic["batch"], diagnostic["prompt_tokens"]) == (1, 128),
                "Unexpected GEMV generation TTFT diagnostic case")
        if gpu is not None:
            result["ttft_diagnostic"] = {
                key: diagnostic[key] for key in (
                    "batch", "prompt_tokens", "p95_ttft_change_pct", "ttft_samples_per_mode",
                    "greedy_token_agreement_to_inductor", "normalized_rmse_to_inductor",
                )
            }
        else:
            result["single_card_20_sample_check"] = diagnostic
    return result


def verify_policy_lowering(data, row, path):
    batch, prompt = row["batch"], row["prompt_tokens"]
    capacity = prompt + row["generated_tokens"] - 1
    grouped = (batch in (8, 32) and capacity >= 257) or (
        data.get("sample_order") == "adjacent alternating compiled pairs, eager measured after"
        and batch == 1 and capacity >= 2048
    )
    require(data["shared_inductor_prefill"] is True and row["rewrites_per_graph"] == [56]
            and row["gemv_per_graph"] == [112 if batch == 1 else 0]
            and row["grouped_attention_per_graph"] == [28 if grouped else 0],
            f"Unexpected projection policy lowering counts for {(batch, prompt)} in {path}")


def verify_generation_policy(paths, diagnostic_path, *, gpu):
    def check_file(path, sample_count):
        data = load(path)
        check_device(data.get("gpu_uuid"), gpu, path)
        require(data["gpu"] == gpu["name"] and data["model"] == MODEL and data["revision"] == REVISION
                and data["mini_backend"] == "projection-policy" and data["dtype"] == "BF16"
                and data["decoder_layers"] == 28 and data["inductor_cuda_graphs"] is False
                and data["repeats"] == sample_count, f"Unexpected projection policy configuration in {path}")
        require(data["cases"], f"Missing projection policy cases in {path}")
        rows = []
        for row in data["cases"]:
            key = row["batch"], row["prompt_tokens"]
            require(key in GENERATION_CASES, f"Unexpected projection policy case {key} in {path}")
            verify_policy_lowering(data, row, path)
            metrics = generation_row(row, repeats=sample_count)
            for mode in MODES:
                for sample in row["samples"][mode]:
                    duration_ms = sample["ttft_ms"] + (row["generated_tokens"] - 1) * sample["tpot_ms"]
                    throughput = 1000 * row["batch"] * row["generated_tokens"] / duration_ms
                    require(math.isclose(throughput, sample["output_tokens_per_s"], rel_tol=1e-8),
                            f"Inconsistent generation timings for {key} {mode} in {path}")
            correctness = {**row["correctness_against_eager"],
                           "mini_vs_inductor": row["correctness_against_inductor"]}
            for mode in ("inductor", "mini", "mini_vs_inductor"):
                comparison = correctness[mode]
                logits_error = comparison["teacher_forced_logits"]
                agreement = comparison["greedy_token_agreement"]
                require(0 <= logits_error["normalized_rmse"] <= 0.06
                        and 0 <= logits_error["max_abs"] < math.inf and 0 <= agreement <= 1,
                        f"Invalid projection policy numerical results for {key} {mode} in {path}")
                if mode != "mini_vs_inductor":
                    sequences = comparison["greedy_exact_sequences"]
                    require(type(sequences) is int and 0 <= sequences <= row["batch"]
                            and (sequences == row["batch"]) == (agreement == 1)
                            and 0 <= comparison["teacher_forced_top1_token_agreement"] <= 1,
                            f"Invalid projection policy token results for {key} {mode} in {path}")
            rows.append({**metrics, "correctness": correctness, "ttft_samples_per_mode": sample_count})
        return rows

    rows = [row for path in paths for row in check_file(path, REPEATS)]
    require(len(rows) == len(GENERATION_CASES)
            and {(row["batch"], row["prompt_tokens"]) for row in rows} == GENERATION_CASES,
            "Projection policy generation case matrix is incomplete or has duplicates")
    diagnostic = check_file(diagnostic_path, 20)
    require(len(diagnostic) == 1 and (diagnostic[0]["batch"], diagnostic[0]["prompt_tokens"]) == (1, 128),
            "Unexpected projection policy TTFT diagnostic case")
    return {
        "cases": sorted(rows, key=lambda row: (row["batch"], row["prompt_tokens"])),
        "median_tpot_reduction_pct": median(row["tpot_reduction_pct"] for row in rows),
        "median_throughput_change_pct": median(row["throughput_change_pct"] for row in rows),
        "cases_meeting_all_goals": sum(row["meets_all_goals"] for row in rows),
        "ttft_diagnostic": {
            **diagnostic[0], "meets_ttft_goal": diagnostic[0]["p95_ttft_change_pct"] <= 5,
        },
    }


def verify_shared_storage(path, *, gpu=None):
    data = load(path)
    if gpu is not None:
        check_device(data.get("gpu_uuid"), gpu, path)
        require(data["model"] == MODEL and data["revision"] == REVISION and data["dtype"] == "BF16",
                f"Unexpected projection shared-storage configuration in {path}")
    shared = data["shared_storage"]
    require(0 <= shared["in_place_update_error"]["normalized_rmse"] <= 0.025,
            f"Projection shared-storage in-place update failed in {path}")
    require(shared["storage_replacement_fallback_error"]["normalized_rmse"] == 0
            and shared["storage_replacement_fallback_error"]["max_abs"] == 0,
            f"Projection shared-storage fallback failed in {path}")
    return shared


def check_generated_decisions(decisions, sources, operations, inputs, description):
    names = [decision["name"] for decision in decisions]
    require(len(names) == len(set(names)) and set(names) == set(sources),
            f"Generated sources and FX decisions disagree for {description}")
    for decision, name in zip(decisions, names, strict=True):
        require(decision["accepted"] is True and decision["fx"].startswith("graph():"),
                f"Missing accepted FX decision for {description}")
        require(decision["operations"] == operations
                and decision["tensor_loads"] == inputs and decision["tensor_stores"] == 1,
                f"Unexpected FX decision operations for {description}")
        check_generated_program(name, decision["value_ir"], sources[name], operations, inputs, description)


def check_generated_program(name, ir, source, operations, inputs, description, *, stores=1):
    require(f"def {name}(" in source and source.count("tl.load(") == inputs
            and source.count("tl.store(") == stores,
            f"Unexpected generated Triton loads or stores for {description}")
    instructions = ir["instructions"]
    require([step["opcode"] for step in instructions] == operations and ir["loads"] == list(range(inputs)),
            f"Unexpected value IR operations for {description}")
    available = set(ir["loads"])
    for step in instructions:
        result = step["result"]
        require(result not in available and all(
            operand["value"] in available if "value" in operand else "fp32_bits" in operand
            for operand in step["operands"]
        ), f"Invalid value IR dependency for {description}")
        available.add(result)
    if stores == 1:
        require(ir["result"] == instructions[-1]["result"], f"Invalid value IR result for {description}")
    else:
        require(len(ir["results"]) == stores and all(value in available for value in ir["results"])
                and ir["result"] == ir["results"][0],
                f"Invalid multi-output value IR results for {description}")


def check_softmax_value_flow(instructions, loaded, description):
    maximum, shifted, exponent, total, probability = [step["result"] for step in instructions]
    dependencies = ((loaded,), (loaded, maximum), (shifted,), (exponent,), (exponent, total))
    require(all(step["operands"] == [{"value": value} for value in operands]
                for step, operands in zip(instructions, dependencies, strict=True)),
            f"Unexpected softmax IR data flow for {description}")
    return probability


def check_softmax_source(source, width, reductions, description):
    require(all(source.count(op) == reductions for op in
                ("tl.reduce(", "_maximum_with_nan", "libdevice.exp(", "tl.sum(", "tl.div_rn("))
            and f"valid = cols < {width}\n" in source and f"idx = row * {width} + cols\n" in source,
            f"Unexpected generated Triton softmax for {description}")


def check_builtin_softmax_lowering(ir, source, shape, errors, nan_rows, description):
    loaded, = ir["loads"]
    check_softmax_value_flow(ir["instructions"], loaded, description)
    require(ir["static_layout"] == {"input_shapes": [shape], "output_shape": shape}
            and ir["row_program"] == {"axis": -1, "result_shape": shape},
            f"Unexpected softmax IR layout for {description}")
    height, width = shape
    check_softmax_source(source, width, 1, description)
    require(set(errors) == {"eager", "generated"}, f"Missing FP64 comparisons for {description}")
    for mode, error in errors.items():
        # The per-element tolerance is atol=3e-7 plus rtol=2e-5 times a probability at most 1.
        require(error["finite_elements"] == (height - nan_rows) * width
                and error["nan_elements"] == nan_rows * width
                and 0 <= error["max_abs_error"] <= 3e-7 + 2e-5
                and 0 <= error["max_probability_mass_error"] <= 2e-6,
                f"Unexpected {mode} FP64 comparison for {description}")
    return errors["generated"]["max_abs_error"]


def verify_builtin_softmax(path, cases):
    direct_calls = {
        "torch_softmax": ("call_function[target=torch.softmax]", ", -1)"),
        "tensor_softmax": ("call_method[target=softmax]", "dim: 1, dtype: None"),
        "functional_softmax": ("call_function[target=torch.nn.functional.softmax]", "dim: -1, dtype: torch.float32"),
    }
    rejected_calls = {"wrong_axis": "dim: 0", "higher_precision_dtype": "dtype: torch.float64"}
    require(set(cases) == {*direct_calls, *rejected_calls, "matmul_softmax"},
            f"Missing or unexpected built-in softmax cases in {path}")
    errors = {}
    for name, (target, arguments) in direct_calls.items():
        description = f"{name} in {path}"
        case = cases[name]
        shape = [7, 33]
        decision = case["decision"]
        require(case["input_shapes"] == [shape] and case["output_shape"] == shape
                and case["output_stride"] == [shape[1], 1]
                and target in decision["fx"] and arguments in decision["fx"]
                and decision["input_positions"] == [0]
                and decision["schedule"] == {"block": 64, "num_warps": 4, "specialized_row_width": True},
                f"Unexpected FX, tensor layout or schedule for {description}")
        sources = case["sources"]
        check_generated_decisions([decision], sources, ROW_SOFTMAX_OPS, 1, description)
        errors[name] = check_builtin_softmax_lowering(
            decision["value_ir"], sources[decision["name"]], shape, case["errors_vs_fp64"], 3, description,
        )

    for name, argument in rejected_calls.items():
        direct = cases[name]["direct"]
        mixed = cases[name]["mixed"]
        fx = direct["fx"]
        require(direct["accepted"] is False and direct["reason"]
                and fx.startswith("graph():") and "softmax]" in fx and argument in fx
                and mixed["original_fx"] == fx and mixed["reason"] == "no_eligible_region"
                and mixed["regions"] == mixed["candidates"] == [],
                f"Unexpected built-in softmax fallback {name} in {path}")

    mixed = cases["matmul_softmax"]
    description = f"matmul softmax in {path}"
    shape = [29, 73]
    decision = mixed["decision"]
    candidate = {"index": 0, "nodes": ["softmax"], "inputs": ["matmul"], "output": "softmax",
                 "shape": shape, "adjacent_sums": [], "decision": "extract"}
    require(mixed["matmul_mkn"] == [29, 64, 73] and mixed["output_stride"] == [73, 1]
            and decision["candidates"] == [candidate] and len(decision["regions"]) == 1,
            f"Unexpected shape or partition for {description}")
    region, = decision["regions"]
    original, lowered = decision["original_fx"], decision["lowered_fx"]
    require(all(region.get(key) == value for key, value in candidate.items()) and region["num_warps"] == 4
            and original.startswith("graph():") and lowered.startswith("graph():")
            and "call_function[target=operator.matmul]" in original and "call_function[target=operator.matmul]" in lowered
            and "call_function[target=torch.nn.functional.softmax](args = (%matmul,), kwargs = {dim: 1})" in original
            and "softmax]" not in lowered and lowered.count("triton_kernel_wrapper_mutation]") == 1
            and "grid: [(29, 1, 1)]" in lowered and "x0: %matmul" in lowered and "BLOCK: 128" in lowered,
            f"Unexpected FX rewrite for {description}")
    ir, kernel, sources = region["value_ir"], region["kernel"], mixed["sources"]
    require(set(sources) == {kernel}, f"Unexpected generated Triton sources for {description}")
    check_generated_program(kernel, ir, sources[kernel], ROW_SOFTMAX_OPS, 1, description)
    errors["matmul_softmax"] = check_builtin_softmax_lowering(
        ir, sources[kernel], shape, mixed["errors_vs_fp64"], 0, description,
    )
    return {"direct_cases": len(direct_calls), "mixed_cases": 1, "fallback_cases": len(rejected_calls),
            "max_errors_vs_fp64": errors}


def verify_softmax_cse(path, cases):
    require(set(cases) == {"same_input", "distinct_inputs"}, f"Missing softmax CSE controls in {path}")
    variants = (
        ("same_input", 1, 2, [*ROW_SOFTMAX_OPS, "mul", "add"], (
            "call_function[target=torch.softmax](args = (%l_value_, -1)",
            "call_method[target=softmax](args = (%l_value_,), kwargs = {dim: 1})",
            "call_function[target=torch.nn.functional.softmax](args = (%l_value_,), "
            "kwargs = {dim: -1, dtype: torch.float32})",
        )),
        ("distinct_inputs", 2, 0, [*ROW_SOFTMAX_OPS, *ROW_SOFTMAX_OPS, "add"], (
            "call_function[target=torch.softmax](args = (%l_left_, -1)",
            "call_method[target=softmax](args = (%l_right_,), kwargs = {dim: 1})",
        )),
    )
    shape = [7, 33]
    metrics = {}
    for name, inputs, eliminated, operations, calls in variants:
        description = f"softmax CSE {name} in {path}"
        case = cases[name]
        decision, sources = case["decision"], case["sources"]
        ir = decision["value_ir"]
        require(case["input_shapes"] == [shape] * inputs and case["output_shape"] == shape
                and case["output_stride"] == [33, 1]
                and all(call in decision["fx"] for call in calls)
                and decision["input_positions"] == ir["input_positions"] == list(range(inputs))
                and decision["schedule"] == {"block": 64, "num_warps": 4, "specialized_row_width": True}
                and ir["cse_eliminated"] == eliminated
                and ir["static_layout"] == {"input_shapes": [shape] * inputs, "output_shape": shape}
                and ir["row_program"] == {"axis": -1, "result_shape": shape},
                f"Unexpected FX, schedule or value IR for {description}")
        check_generated_decisions([decision], sources, operations, inputs, description)
        check_softmax_source(sources[decision["name"]], shape[1], inputs, description)
        instructions = ir["instructions"]
        left = check_softmax_value_flow(instructions[:5], ir["loads"][0], description)
        if inputs == 1:
            square = instructions[5]
            require(square["operands"] == [{"value": left}, {"value": left}],
                    f"The softmax square must reuse the shared probability for {description}")
            right = square["result"]
        else:
            right = check_softmax_value_flow(instructions[5:10], ir["loads"][1], description)
        require(instructions[-1]["operands"] == [{"value": left}, {"value": right}],
                f"Unexpected final sum for {description}")
        errors = case["errors_vs_fp64"]
        require(set(errors) == {"eager", "generated"}, f"Missing FP64 comparisons for {description}")
        for mode, error in errors.items():
            # The probability sum and p + p² both have a result bounded by 2.
            require(error["finite_elements"] == 4 * shape[1] and error["nan_elements"] == 3 * shape[1]
                    and 0 <= error["max_abs_error"] <= 3e-7 + 2e-5 * 2,
                    f"Unexpected {mode} FP64 comparison for {description}")
        metrics[name] = {"cse_eliminated": eliminated, "max_error_vs_fp64": errors["generated"]["max_abs_error"]}
    return metrics


def verify_reduction_cse(path, cases):
    require(set(cases) == {"same_input", "distinct_inputs", "exposed_amax"},
            f"Missing explicit reduction CSE controls in {path}")
    shape = [7, 33]
    metrics = {}
    for name, inputs, output, stride, eliminated, operations in (
        ("same_input", 1, shape, [33, 1], 4,
         ["row_sum", "row_amax", "add", "add", "mul", "exp", "add", "sub", "exp", "add", "sub", "exp", "add"]),
        ("distinct_inputs", 2, [7], [1], 0, ["row_sum", "row_sum", "sub"]),
    ):
        description = f"explicit reduction CSE {name} in {path}"
        case = cases[name]
        decision, sources = case["decision"], case["sources"]
        ir, source = decision["value_ir"], sources[decision["name"]]
        check_generated_decisions([decision], sources, operations, inputs, description)
        require(case["input_shapes"] == [shape] * inputs and case["output_shape"] == output
                and case["output_stride"] == stride
                and ir["cse_eliminated"] == eliminated
                and ir["static_layout"] == {"input_shapes": [shape] * inputs, "output_shape": shape}
                and ir["row_program"] == {"axis": -1, "result_shape": output}
                and decision["schedule"] == {"block": 64, "num_warps": 4, "specialized_row_width": True}
                and source.count("tl.sum(") == operations.count("row_sum")
                and source.count("tl.reduce(") == operations.count("row_amax"),
                f"Unexpected reduction CSE lowering for {description}")
        instructions = ir["instructions"]
        if name == "same_input":
            total, maximum = ({"value": instruction["result"]} for instruction in instructions[:2])
            require(instructions[2]["operands"] == [total, total]
                    and instructions[3]["operands"] == [{"value": instructions[2]["result"]}, total]
                    and instructions[5]["operands"] == [maximum]
                    and instructions[7]["operands"] == [{"value": 0}, maximum]
                    and instructions[10]["operands"] == [maximum, {"value": 0}],
                    f"The consumers must reuse the same reductions for {description}")
            for operator in ("sum", "amax"):
                fx = decision["fx"]
                require(fx.count(f"call_function[target=torch.{operator}]") == 1
                        and fx.count(f"call_method[target={operator}]") == 2,
                        f"Missing explicit repeated {operator} calls for {description}")
        else:
            require([step["operands"] for step in instructions[:2]] == [[{"value": 0}], [{"value": 1}]],
                    f"Reductions over distinct inputs must stay distinct for {description}")
        errors = case["errors_vs_fp64"]
        require(set(errors) == {"eager", "generated"}, f"Missing FP64 comparisons for {description}")
        # The smoke input is integer-valued in [-2, 2] and at most 33 elements contribute to each sum.
        limit = 3e-7 + 2e-5 * (3 * 66 * 0.125 + math.exp(2) + 2 * math.exp(4)) if eliminated else 0
        for mode, error in errors.items():
            check_fp64_error(error, math.prod(output), 0, f"{mode} {description}", absolute_limit=limit)
        metrics[name] = {"cse_eliminated": eliminated,
                         "max_error_vs_fp64": errors["generated"]["max_abs_error"]}
    fallback = cases["exposed_amax"]
    require(fallback["accepted"] is False and "row amax must reach exp" in fallback["reason"]
            and "call_method[target=amax]" in fallback["fx"]
            and "call_function[target=torch.amax]" in fallback["fx"],
            f"Missing signed-zero-sensitive amax fallback in {path}")
    return {**metrics, "exposed_amax_fallback": True}


def verify_row_program(path, data):
    fallbacks = data["fallbacks"]
    require(set(fallbacks) == ROW_FALLBACKS and all(
        row["accepted"] is False and row["reason"] and row["fx"].startswith("graph():")
        for row in fallbacks.values()
    ), f"Missing or invalid row-program fallback in {path}")
    cases = data["cases"]
    require(set(cases) == {"stable_softmax", "affine_softmax", "centered_square_sum"}
            and set(data["nonfinite"]) == {"stable_softmax", "maximum_exponential"},
            f"Missing row-program families in {path}")
    softmax = ROW_SOFTMAX_OPS
    groups = (
        ("stable_softmax", cases["stable_softmax"], ROW_SOFTMAX_SHAPES, softmax),
        ("affine_softmax", cases["affine_softmax"], ROW_SOFTMAX_SHAPES,
         ["mul", "add", *softmax, "mul", "add"]),
        ("centered_square_sum", cases["centered_square_sum"], ((31, 8), (257, 33)),
         ["row_sum", "mul", "sub", "mul", "row_sum"]),
        ("nonfinite_softmax", [data["nonfinite"]["stable_softmax"]], ((7, 33),), softmax),
        ("maximum_exponential", [data["nonfinite"]["maximum_exponential"]], ((7, 33),), ["row_amax", "exp"]),
    )
    max_softmax_error = 0
    for name, rows, shapes, operations in groups:
        require(len(rows) == len(shapes), f"Unexpected {name} case count in {path}")
        for case, (height, width) in zip(rows, shapes, strict=True):
            description = f"{name} {height}x{width} in {path}"
            input_shapes = [[height, width]]
            if name == "affine_softmax":
                input_shapes.extend(([width], [height, 1]))
            vector_result = "softmax" in name
            result_shape = [height, width] if vector_result else [height]
            require(case["input_shapes"] == input_shapes and case["output_shape"] == result_shape
                    and case["output_stride"] == ([width, 1] if vector_result else [1]),
                    f"Unexpected tensor shapes or output stride for {description}")
            decision = case["decision"]
            check_generated_decisions([decision], case["sources"], operations, len(input_shapes), description)
            ir = decision["value_ir"]
            schedule = decision["schedule"]
            require(ir["static_layout"] == {"input_shapes": input_shapes, "output_shape": [height, width]}
                    and ir["row_program"] == {"axis": -1, "result_shape": result_shape}
                    and schedule["block"] == 1 << (width - 1).bit_length()
                    and schedule["specialized_row_width"] is True and schedule["num_warps"] in (1, 2, 4, 8, 16, 32),
                    f"Unexpected iteration domain or schedule for {description}")
            finite, nan = math.prod(result_shape), 0
            if name == "nonfinite_softmax":
                finite, nan = 4 * width, 3 * width
            if name == "maximum_exponential":
                finite, nan = 4, 1
            for mode in ("eager", "generated"):
                error = case["errors_vs_fp64"][mode]
                maximum = error["max_abs_error"]
                require(error["finite_elements"] == finite and error["nan_elements"] == nan
                        and math.isfinite(maximum) and maximum >= 0,
                        f"Unexpected {mode} FP64 comparison for {description}")
                if vector_result:
                    # The producer checks atol=3e-7 and rtol=2e-5 per element. A
                    # softmax reference is at most 1, or 1.625 with the affine transform.
                    bound = 1.625 if name == "affine_softmax" else 1
                    require(maximum <= 3e-7 + 2e-5 * bound, f"Excessive {mode} error for {description}")
                if name in ("stable_softmax", "nonfinite_softmax"):
                    require(0 <= error["max_probability_mass_error"] <= 2e-6,
                            f"Unexpected {mode} probability mass for {description}")
            if name in ("stable_softmax", "affine_softmax"):
                max_softmax_error = max(max_softmax_error, case["errors_vs_fp64"]["generated"]["max_abs_error"])
    metrics = {
        "ordinary_cases": sum(map(len, cases.values())), "nonfinite_cases": len(data["nonfinite"]),
        "fallback_cases": len(fallbacks), "max_softmax_error_vs_fp64": max_softmax_error,
    }
    if "builtin_softmax" in data:
        metrics["builtin_softmax"] = verify_builtin_softmax(path, data["builtin_softmax"])
    if "softmax_cse" in data:
        metrics["softmax_cse"] = verify_softmax_cse(path, data["softmax_cse"])
    if "reduction_cse" in data:
        metrics["reduction_cse"] = verify_reduction_cse(path, data["reduction_cse"])
    return metrics


def verify_layout(path, data, *, gapped):
    policy = "gapped_strides" if gapped else "dense_permutation"
    require(data["layout_policy"] == policy and data["check_only"] is True,
            f"Unexpected layout smoke configuration in {path}")
    fallback_names = {
        "disabled_transpose", "mixed_permutations", "expanded_input", "broadcast_shape_mismatch",
        "noncanonical_singleton", "overlapping_slice" if gapped else "gapped_slices",
    }
    require(set(data["fallbacks"]) == fallback_names, f"Missing layout fallbacks in {path}")
    for name, evidence in data["fallbacks"].items():
        counts = evidence["counts"]
        decisions = evidence["decisions"]
        require(counts["fx_captures"] == len(decisions) == 1 and counts["triton_specializations"] == 0
                and (counts["compile_fallbacks"], counts["runtime_fallbacks"]) in ((1, 0), (0, 1))
                and decisions[0]["accepted"] is bool(counts["runtime_fallbacks"]),
                f"Invalid fallback for {name} in {path}")
    layouts = data["layouts"]
    require(set(layouts) == {spec[gapped] for spec in LAYOUT_CASES}, f"Unexpected layouts in {path}")
    for dense_name, gapped_name, order, shapes, offsets in LAYOUT_CASES:
        name = gapped_name if gapped else dense_name
        description = f"{name} in {path}"
        layout = layouts[name]
        counts = layout["counts"]
        cases = layout["cases"]
        decisions = layout["generated_fx"]
        variants = layout["triton_variants"]
        expected = len(shapes) if gapped else 1
        require(len(cases) == len(shapes) and len(decisions) == len(variants) == expected
                and counts == {**dict.fromkeys(COMPILE_FIELDS, expected),
                               "compile_fallbacks": 0, "runtime_fallbacks": 0}
                and {variant[0] for variant in variants} == set(layout["sources"]),
                f"Unexpected compile or specialization counts for {description}")
        check_generated_decisions(decisions, layout["sources"], ["add", "relu", "sub", "mul", "add"], 3,
                                  description)
        for i, (case, shape, offset) in enumerate(zip(cases, shapes, offsets, strict=True)):
            stride = [0] * len(shape)
            for axis_index, axis in enumerate(order):
                stride[axis] = math.prod(shape[inner] for inner in order[:axis_index])
            if gapped:
                offset = (4, 8, 12)[i]
            input_strides = [stride] * 3
            if gapped:
                fastest = order[0]
                input_strides = []
                for step, padding in ((1, 3), (2, 5), (3, 7)):
                    physical_width = shape[fastest] * step + padding
                    input_strides.append([
                        step if axis == fastest else value // shape[fastest] * physical_width
                        for axis, value in enumerate(stride)
                    ])
                require(decisions[i]["value_ir"]["strided_layout"] == {
                    "shape": list(shape), "input_strides": input_strides, "output_strides": stride,
                    "order": list(order),
                }, f"Value IR layout mismatch for {description}, case {i + 1}")
            require(case["shape"] == list(shape) and case["input_storage_offsets"] == [offset] * 3
                    and case["input_strides"] == input_strides
                    and case["generated_output_stride"] == case["eager_output_stride"] == stride,
                    f"Unexpected shape, storage offset, or strides for {description}, case {i + 1}")
            require(case["compile_deltas"] == {
                **dict.fromkeys(COMPILE_FIELDS, int(gapped or i == 0)),
                "compile_fallbacks": 0, "runtime_fallbacks": 0,
            }, f"Unexpected compile deltas for {description}, case {i + 1}")
    return {"cases": sum(len(layout["cases"]) for layout in layouts.values()),
            "fallback_cases": len(data["fallbacks"]), "layouts": {name: row["counts"] for name, row in layouts.items()}}


def check_fp64_error(error, finite, nan, description, *, absolute_limit=math.inf):
    maximum = error["max_abs_error"]
    require(error["finite_elements"] == finite and error["nan_elements"] == nan
            and math.isfinite(maximum) and 0 <= maximum <= absolute_limit,
            f"Unexpected FP64 comparison for {description}")
    return maximum


def check_ptx_artifact(path, record, kernel, description):
    ptx_path = Path(record["ptx"])
    require(ptx_path.parent == Path("ptx") and ptx_path.suffix == ".ptx",
            f"Unexpected PTX record for {description}")
    ptx = (path.parent / ptx_path).read_bytes()
    require(sha256(ptx).hexdigest() == record["ptx_sha256"]
            and f".entry {kernel}(".encode() in ptx and b".target sm_89" in ptx,
            f"PTX digest, entry point or GPU target mismatch for {description}")
    return ptx.decode()


def verify_row_tile_checks(path, data):
    tiles = (1, 2, 4, 8)
    require(data["num_warps"] == 4 and data["rows_per_program"] == list(tiles)
            and data["max_tile_elements"] == 4096 and data["cases"] == {},
            f"Unexpected row tile smoke configuration in {path}")
    checks = data["checks"]
    require(set(checks) == {"stable_softmax", "maximum_exponential", "tile_limit"},
            f"Missing row tile controls in {path}")
    for name, operations, output_shape, stride, finite, nan in (
        ("stable_softmax", ROW_SOFTMAX_OPS, [7, 33], [33, 1], 132, 99),
        ("maximum_exponential", ["row_amax", "exp"], [7], [1], 4, 1),
    ):
        check = checks[name]
        cases = check["cases"]
        require(check["shape"] == [7, 33] and check["output_stride"] == stride
                and set(cases) == {f"rows_{tile}" for tile in tiles},
                f"Unexpected shapes or schedules for {name} in {path}")
        reference_ir = cases["rows_1"]["decision"]["value_ir"]
        require(reference_ir["static_layout"] == {"input_shapes": [[7, 33]], "output_shape": [7, 33]}
                and reference_ir["row_program"] == {"axis": -1, "result_shape": output_shape},
                f"Unexpected row tile value IR for {name} in {path}")
        for tile in tiles:
            description = f"{name} rows_{tile} in {path}"
            case = cases[f"rows_{tile}"]
            decision, sources = case["decision"], case["sources"]
            check_generated_decisions([decision], sources, operations, 1, description)
            schedule = {"block": 64, "num_warps": 4, "specialized_row_width": True}
            if tile > 1:
                schedule.update(rows_per_program=tile, grid=(7 + tile - 1) // tile)
            require(decision["schedule"] == schedule and decision["value_ir"] == reference_ir,
                    f"Row tiling changed the value IR or missed the expected schedule for {description}")
            source = sources[decision["name"]]
            if tile > 1:
                require(f"row = tl.program_id(0) * {tile} + tl.arange(0, {tile})" in source
                        and "valid_rows = row < n_rows" in source
                        and "valid = valid_rows[:, None] & (cols[None, :] < 33)" in source,
                        f"Missing partial-row or column mask for {description}")
            errors = case["errors_vs_fp64"]
            check_fp64_error(errors, finite, nan, description, absolute_limit=3e-7 + 2e-5)
            if name == "stable_softmax":
                require(0 <= errors["max_probability_mass_error"] <= 2e-6,
                        f"Unexpected probability mass for {description}")
    limit = checks["tile_limit"]
    require(limit["shape"] == [9, 1024] and limit["rows_per_program"] == 8
            and limit["decision"]["accepted"] is False and "row tile" in limit["decision"]["reason"]
            and limit["decision"]["fx"].startswith("graph():"),
            f"Missing oversized row tile fallback in {path}")
    return {"graphs": 2, "schedules_per_graph": len(tiles), "tile_limit_fallback": True}


def verify_dynamic_row_checks(path, data):
    graphs, controls = data["graphs"], data["controls"]
    require(set(graphs) == {"affine_softmax", "centered_square_sum"}
            and set(controls) == {"singleton", "symbolic_width"},
            f"Missing dynamic row graphs or controls in {path}")
    compile_once = {**dict.fromkeys(COMPILE_FIELDS, 1), "compile_fallbacks": 0, "runtime_fallbacks": 0}
    rows = [17, 39, 257, 1027]
    metrics = {}
    for name, width, operations, input_shapes, result_tail, stride, limit in (
        ("affine_softmax", 127, ["mul", "add", *ROW_SOFTMAX_OPS, "mul", "add"],
         [[None, 127], [127], [None, 1]], [127], [127, 1], 3e-7 + 2e-5 * 1.625),
        ("centered_square_sum", 513, ["row_sum", "mul", "sub", "mul", "row_sum"],
         [[None, 513]], [], [1], math.inf),
    ):
        description = f"{name} in {path}"
        graph = graphs[name]
        require(graph["counts"] == compile_once and [call["rows"] for call in graph["calls"]] == rows,
                f"Unexpected dynamic row captures or shape coverage for {description}")
        codegen = graph["codegen"]
        check_generated_decisions(codegen["decisions"], codegen["sources"], operations, len(input_shapes), description)
        decision, = codegen["decisions"]
        kernel = decision["name"]
        ir, source = decision["value_ir"], codegen["sources"][kernel]
        require(ir["dynamic_row"] == {"input": 0, "input_shapes": input_shapes, "iteration_shape": [None, width]}
                and ir["row_program"] == {"axis": -1, "result_shape": [None, *result_tail]}
                and decision["schedule"] == {"block": 1 << (width - 1).bit_length(), "num_warps": 4,
                                              "specialized_row_width": True, "rows_per_program": 4,
                                              "grid": None, "dynamic_grid": True}
                and "row = tl.program_id(0) * 4 + tl.arange(0, 4)" in source
                and "valid_rows = row < n_rows" in source
                and f"valid = valid_rows[:, None] & (cols[None, :] < {width})" in source,
                f"Unexpected dynamic row index, tile, or masks for {description}")
        specialization, = codegen["specializations"]
        require(specialization["name"] == kernel,
                f"Unexpected dynamic row PTX record for {description}")
        check_ptx_artifact(path, specialization, kernel, description)
        max_error = 0
        for index, call in enumerate(graph["calls"]):
            count = call["rows"]
            reified = [[count if dim is None else dim for dim in shape] for shape in input_shapes]
            shape = [count, *result_tail]
            require(call["width"] == width and call["input_shapes"] == reified and call["output_shape"] == shape
                    and call["output_stride"] == stride and math.isfinite(call["call_ms"]) and call["call_ms"] > 0
                    and call["counter_deltas"] == (compile_once if index == 0 else dict.fromkeys(compile_once, 0)),
                    f"Unexpected result or specialization at {count} rows for {description}")
            max_error = max(max_error, check_fp64_error(
                call["errors_vs_fp64"], math.prod(shape), 0, description, absolute_limit=limit,
            ))
        metrics[name] = {**compile_once, "row_counts": rows, "max_error_vs_fp64": max_error}
    require(graphs["affine_softmax"]["runtime_guard_accepts"] == {
        "matches_reified_shapes": True, "wrong_static_width": False,
        "mismatched_dynamic_rows": False, "noncontiguous_input": False,
    }, f"Unexpected dynamic row runtime guard decisions in {path}")
    for name, rows, route, counts in (
        ("singleton", 1, "triton", compile_once),
        ("symbolic_width", 17, "fallback", {**dict.fromkeys(compile_once, 0),
                                            "fx_captures": 1, "compile_fallbacks": 1}),
    ):
        control = controls[name]
        decision, = control["decisions"]
        require(control["shape"] == [rows, 127] and control["route"] == route and control["counts"] == counts
                and decision["accepted"] is (route == "triton") and decision["fx"].startswith("graph():"),
                f"Unexpected {name} dynamic row control in {path}")
        if route == "fallback":
            require("static positive reduction widths" in decision["reason"],
                    f"Unexpected symbolic width fallback reason in {path}")
        errors = control["errors_vs_fp64"]
        check_fp64_error(errors, rows * 127, 0, f"{name} in {path}", absolute_limit=3e-7 + 2e-5)
        require(0 <= errors["max_probability_mass_error"] <= 2e-6,
                f"Unexpected probability mass for {name} in {path}")
    return metrics


def check_mixed_row_lowering(record, rows, width, description):
    decision, sources = record["decision"], record["sources"]
    region, = decision["regions"]
    candidate, = decision["candidates"]
    expected = {"index": 0, "nodes": ["add", "vector", "row_total", "scaled", "duplicate", "keepdim"],
                "inputs": ["matmul", "l_bias_"], "output": "vector", "shape": [rows, width],
                "adjacent_sums": [], "outputs": ["vector", "scaled", "duplicate", "keepdim"], "decision": "extract"}
    require(candidate == expected and all(region.get(key) == value for key, value in expected.items()),
            f"Unexpected mixed-output FX partition for {description}")
    kernel, ir = region["kernel"], region["value_ir"]
    require(set(sources) == {kernel} and region["num_warps"] == 4,
            f"Unexpected mixed-output kernel for {description}")
    source = sources[kernel]
    check_generated_program(kernel, ir, source, ["add", "relu", "row_sum", "mul", "row_sum"], 2, description, stores=4)
    _, vector, total, scaled, keepdim = ir["instructions"]
    require(ir["static_layout"] == {"input_shapes": [[rows, width], [width]], "output_shape": [rows, width],
                                    "result_shapes": [[rows, width], [rows], [rows], [rows, 1]]}
            and ir["row_program"] == {"axis": -1, "result_shape": [rows, width]}
            and ir["cse_eliminated"] == 1
            and ir["results"] == [vector["result"], scaled["result"], scaled["result"], keepdim["result"]]
            and total["operands"] == keepdim["operands"] == [{"value": vector["result"]}]
            and scaled["operands"] == [{"value": total["result"]}, {"fp32_bits": "0x3f000000"}],
            f"Unexpected mixed-output shapes or value reuse for {description}")
    stores = [f"tl.store(out{index} + {offset}, v{value}{mask})"
              for index, (value, offset, mask) in enumerate(zip(
                  ir["results"], ("idx", "row", "row", "row"), (", valid", "", "", ""), strict=True,
              ))]
    require(all(store in source for store in stores), f"Missing independent output stores for {description}")
    original, lowered = decision["original_fx"], decision["lowered_fx"]
    require(original.startswith("graph():") and lowered.startswith("graph():")
            and "call_function[target=operator.matmul]" in original and "call_function[target=operator.matmul]" in lowered
            and lowered.count("torch.ops.aten.empty.memory_format]") == 4
            and lowered.count("triton_kernel_wrapper_mutation]") == 1
            and f"grid: [({rows}, 1, 1)]" in lowered
            and "out0: %empty, out1: %empty_1, out2: %empty_2, out3: %empty_3" in lowered
            and "call_method[target=unsqueeze](args = (%empty_1, 0)" in lowered
            and "return (empty_1, empty, empty_2, empty_3, unsqueeze)" in lowered,
            f"Unexpected FX rewrite or output storage mapping for {description}")
    return kernel


def verify_multi_row_outputs(path, data):
    cases = data["cases"]
    correctness = cases["multi_row_outputs"]
    check_mixed_row_lowering(correctness["mixed_outputs"], 29, 73, f"alias control in {path}")
    fallback = correctness["exposed_amax"]
    require(fallback["regions"] == fallback["candidates"] == [] and fallback["reason"] == "no_eligible_region"
            and "call_method[target=amax]" in fallback["original_fx"] and "return (exp, maximum)" in fallback["original_fx"],
            f"Unexpected exposed amax fallback in {path}")

    rows = cases["multi_row_outputs_benchmark"]
    require([row["matmul_mkn"] for row in rows] == [[29, 64, 73], [257, 128, 513], [1024, 128, 1536]],
            f"Unexpected mixed-output benchmark shape coverage in {path}")
    modes = ("inductor", "single_output", "multi_output")
    repeats = 32
    metrics = []
    for row in rows:
        height, inner, width = row["matmul_mkn"]
        description = f"mixed row outputs at {height}x{inner}x{width} in {path}"
        compilation = row["compilation"]
        require(set(compilation) == {"single_output", "multi_output"},
                f"Missing benchmark compilation decisions for {description}")
        kernel = check_mixed_row_lowering(compilation["multi_output"], height, width, description)
        single = compilation["single_output"]
        require(single["sources"] == {} and single["decision"]["regions"] == []
                and single["decision"]["reason"] == "no_eligible_region"
                and single["decision"]["original_fx"] == compilation["multi_output"]["decision"]["original_fx"],
                f"Unexpected single-output baseline decision for {description}")
        require(all(set(row[field]) == set(modes) for field in ("latency", "profiles", "errors_vs_fp64"))
                and len(row["sample_orders"]) == repeats
                and all(sorted(order) == sorted(modes) for order in row["sample_orders"]),
                f"Missing paired samples, profiles or references for {description}")
        counts, medians, samples = {}, {}, {}
        for mode in modes:
            latency = row["latency"][mode]
            samples[mode] = latency["samples_us"]
            medians[mode] = checked_median(samples[mode], latency["median_us"], f"{mode} {description}", repeats=repeats)
            profile = row["profiles"][mode]
            kernels = profile["cuda_kernels"]
            counts[mode] = profile["kernel_count"]
            require(profile["decode_steps"] == 1 and counts[mode] > 0
                    and counts[mode] == sum(entry["count"] for entry in kernels)
                    and all(type(entry["count"]) is int and entry["count"] > 0 for entry in kernels)
                    and sum(entry["count"] for entry in kernels if kernel in entry["name"]) == int(mode == "multi_output"),
                    f"Unexpected {mode} launch profile for {description}")
            for error, elements in zip(
                row["errors_vs_fp64"][mode], (height, height * width, height, height, height, height), strict=True,
            ):
                check_fp64_error(error, elements, 0, f"{mode} {description}", absolute_limit=0)
        ratios = {mode: median(value / base for value, base in zip(samples["multi_output"], samples[mode], strict=True))
                  for mode in ("inductor", "single_output")}
        require(set(row["paired_ratios"]) == set(ratios) and all(
            math.isclose(ratio, row["paired_ratios"][mode], rel_tol=1e-8) for mode, ratio in ratios.items()
        ), f"Paired replay ratios disagree for {description}")
        metrics.append({"matmul_mkn": row["matmul_mkn"], "kernel_counts": counts, "median_us": medians,
                        "paired_ratios": ratios, "max_error_vs_fp64": 0})
    return {"alias_control": "independent output stores and retained view", "benchmark": metrics}


def verify_reduction_cse_ablation(root):
    manifest = root / "source.sha256"
    digests = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        source = (root / relative).resolve()
        require(source.is_relative_to(root.resolve()) and relative not in digests,
                f"Invalid source path {relative} in {manifest}")
        require(sha256(source.read_bytes()).hexdigest() == digest, f"Source digest mismatch for {source}")
        digests[relative] = digest
    generator_digests = {"baseline": digests["pointwise_codegen_before_reduction_cse.py"],
                         "cse": digests["source/pointwise_codegen.py"]}
    require(len(set(generator_digests.values())) == 2, f"Expected different generators in {root}")
    shapes = [[257, 513], [1024, 1536], [64, 4096]]
    rounds = {}
    for seed in (7711, 7712):
        path = root / str(seed) / "ablation.json"
        data = load(path)
        device = data["gpu"], gpu_uuid(data["gpu_uuid"]), data["torch"], data["triton"]
        require(device[0] == "NVIDIA L40" and device[1].int != 0
                and (not rounds or device == first_device)
                and data["seed"] == seed and data["samples"] == 48 and data["graph_calls"] == 32
                and data["generator_sha256"] == generator_digests,
                f"Unexpected ablation configuration in {path}")
        if not rounds:
            first_device = device
        cases = data["cases"]
        require(set(cases) == {"same_input", "distinct_inputs"}, f"Missing ablation graphs in {path}")
        rounds[seed] = {}
        for name, rows in cases.items():
            require([row["shape"] for row in rows] == shapes, f"Unexpected {name} shape coverage in {path}")
            rounds[seed][name] = [check_reduction_cse_pair(path, name, row) for row in rows]
    return rounds


def check_reduction_cse_pair(path, name, row):
    height, width = row["shape"]
    description = f"{name} at {height}x{width} in {path}"
    modes = ("baseline", "cse")
    kernels = row["kernels"]
    require(all(set(row[field]) == set(modes) for field in ("kernels", "latency", "errors_vs_fp64"))
            and len(row["sample_orders"]) == 48
            and all(sorted(order) == sorted(modes) for order in row["sample_orders"])
            and row["sample_orders"][0] == list(modes)
            and row["sample_orders"][1] == list(reversed(modes)),
            f"Missing paired ablation samples or references for {description}")
    distinct = name == "distinct_inputs"
    for mode, kernel_record in kernels.items():
        eliminated = 2 * int(mode == "cse" and not distinct)
        count = 2 - eliminated // 2
        schedule = {"block": 1 << (width - 1).bit_length(), "num_warps": 4, "specialized_row_width": True}
        operations = ["row_sum"] * count + ["row_amax"] * count + ["mul", "exp", "add", "sub", "exp", "add"]
        decision, sources = kernel_record["decision"], kernel_record["sources"]
        check_generated_decisions([decision], sources, operations, 1 + distinct, description)
        kernel = kernel_record["kernel"]
        ir, source = decision["value_ir"], sources[kernel]
        require(decision["name"] == kernel and decision["schedule"] == schedule
                and ir["cse_eliminated"] == eliminated
                and ir["static_layout"] == {"input_shapes": [row["shape"]] * (1 + distinct),
                                            "output_shape": row["shape"]}
                and ir["row_program"] == {"axis": -1, "result_shape": [height]}
                and source.count("tl.reduce(") == source.count("tl.sum(") == count
                and sha256(source.encode()).hexdigest() == kernel_record["source_sha256"],
                f"Unexpected {mode} reduction CSE lowering for {description}")
        expected_operands = [{"value": 0}, {"value": int(distinct)}][:count] * 2
        reductions = ir["instructions"][:2 * count]
        require([step["operands"] for step in reductions] == [[value] for value in expected_operands],
                f"Unexpected {mode} reduction operands for {description}")
        ptx = check_ptx_artifact(path, kernel_record, kernel, description)
        instructions = Counter()
        for line in ptx.splitlines():
            match = re.match(r"^\s*(?:@!?%\w+\s+)?([a-z][\w.]*)\b[^;]*;", line.split("//", 1)[0])
            if match:
                instructions[match[1]] += 1
        require(instructions and instructions == kernel_record["ptx_instruction_counts"],
                f"Unexpected {mode} PTX instruction frequencies for {description}")
        trace_path = Path("traces") / f"{name}-{height}x{width}-{mode}.json"
        require(kernel_record["trace"] == str(trace_path), f"Unexpected trace path for {description}")
        trace = load(path.parent / trace_path)
        launches = [event for event in trace["traceEvents"] if event.get("cat") == "kernel" and event.get("ph") == "X"]
        require(len(launches) == 1, f"Expected one kernel launch for {mode} {description}")
        launch, = launches
        args = launch["args"]
        require(launch["name"] == kernel
                and args["grid"] == [height, 1, 1] and args["block"] == [128, 1, 1]
                and args["registers per thread"] == kernel_record["registers_per_thread"]
                and args["shared memory"] == kernel_record["shared_memory_bytes"],
                f"Unexpected {mode} kernel launch geometry or resources for {description}")
        check_fp64_error(row["errors_vs_fp64"][mode], height, 0, description)
        latency = row["latency"][mode]
        checked_median(latency["samples_us"], latency["median_us"], f"{mode} {description}", repeats=48)
    baseline, candidate = (kernels[mode] for mode in modes)
    require(row["errors_vs_fp64"]["baseline"] == row["errors_vs_fp64"]["cse"]
            and all((baseline[field] == candidate[field]) == distinct for field in ("source_sha256", "ptx_sha256")),
            f"Unexpected reduction CSE parity or code changes for {description}")
    latency = row["latency"]
    ratio = median(value / base for value, base in zip(
        latency["cse"]["samples_us"], latency["baseline"]["samples_us"], strict=True,
    ))
    require(math.isclose(ratio, row["paired_ratio_vs_baseline"], rel_tol=1e-8),
            f"Paired reduction CSE ratio disagrees for {description}")
    return {"shape": row["shape"], "paired_ratio_vs_baseline": ratio, "generated_reductions": [4, 4 if distinct else 2],
            "ptx_instruction_counts_match": baseline["ptx_instruction_counts"] == candidate["ptx_instruction_counts"],
            "registers_per_thread": [baseline["registers_per_thread"], candidate["registers_per_thread"]],
            "shared_memory_bytes": [baseline["shared_memory_bytes"], candidate["shared_memory_bytes"]]}


def verify_compiler_smoke(root, gpu):
    artifacts = {name: root / f"{name}.json" for name in ("row_program", "dense_layout", "gapped_layout")}
    manifest = root / "source.sha256"
    sources = set()
    if manifest.is_file():
        sources = {Path(line.split(maxsplit=1)[1].strip()).name
                   for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()}
    # Older smoke runs predate the first set of compiler artifacts.
    if not ({"bench_pointwise_layout.py", "test_row_program.py"} <= sources
            or any(path.is_file() for path in artifacts.values())):
        artifacts = {}
    optional_checks = {
        "row_tile_checks": verify_row_tile_checks,
        "dynamic_row_checks": verify_dynamic_row_checks,
        "multi_row_outputs": verify_multi_row_outputs,
    }
    # The producer scripts may already have been archived by earlier runners.
    for name in optional_checks:
        path = root / f"{name}.json"
        if path.is_file():
            artifacts[name] = path
    if not artifacts:
        return {}
    environment = load(root / "environment.json")
    metrics = {}
    for name, path in artifacts.items():
        require(path.is_file(), f"Missing compiler smoke artifact {path}")
        data = load(path)
        check_device(data["gpu_uuid"], gpu, path)
        require(data["gpu"] == gpu["name"] and data["torch"] == environment["torch"],
                f"Compiler environment mismatch in {path}")
        # The mixed-output producer only records the PyTorch and device versions.
        if name != "multi_row_outputs":
            require(data["triton"] == environment["triton"], f"Triton version mismatch in {path}")
        if name in optional_checks:
            metrics[name] = optional_checks[name](path, data)
        elif name == "row_program":
            metrics[name] = verify_row_program(path, data)
        else:
            metrics[name] = verify_layout(path, data, gapped=name == "gapped_layout")
    return metrics


def verify_smoke(root, *, gpu=None):
    metrics = {
        "compile_cost": verify_compile(root / "compile_cost.json", repeats=1, gpu=gpu),
        "dynamic": verify_dynamic(root, "dynamic_", repeats=1, gpu=gpu, legacy_smoke=True),
        "decoder_projection_smoke": verify_decoder(
            root / "decoder_projection.json", repeats=1, require_full=False, gpu=gpu,
        ),
        "generation_smoke": verify_smoke_generation(root / "generation_smoke.json", gpu=gpu),
    }
    norm_path = root / "decoder_norm.json"
    if gpu is not None or norm_path.is_file():
        metrics["decoder_norm_smoke"] = verify_decoder(norm_path, repeats=1, require_full=False, gpu=gpu)
    shared_path = root / "projection_shared_storage.json"
    if gpu is not None or shared_path.is_file():
        metrics["projection_shared_storage_smoke"] = verify_shared_storage(shared_path, gpu=gpu)
    return metrics


def verify_single_card_full(root, index, gpu, *, require_policy=False):
    dynamic = verify_dynamic(root, "dynamic_", gpu=gpu)
    dynamic_bucket = verify_dynamic(root, "dynamic_bucket_", DYNAMIC_MODES + BUCKET_MODES, gpu=gpu)
    decoder_gemv = verify_decoder(root / f"decoder_gemv_gpu{index}.json", gpu=gpu,
                                  expected_modes={"eager", "inductor", "gemv_policy"})
    repeat_path = root / "generation_same_card_repeat.json"
    if not repeat_path.is_file():
        repeat_path = root / "generation_holdout.json"
    generation = verify_generation([root / f"generation_{index}.json" for index in range(3)],
                                   repeat_path, gpu=gpu)
    metrics = {
        "compile_cost": verify_compile(root / "compile_cost.json", gpu=gpu),
        "dynamic": dynamic,
        "dynamic_bucket": dynamic_bucket,
        "dynamic_thresholds": {"default": dynamic_thresholds(dynamic),
                               "bucket": dynamic_thresholds(dynamic_bucket)},
        "decoder_norm": verify_decoder(root / "decoder_norm.json", gpu=gpu,
                                       expected_modes={"eager", "inductor", "mini"}),
        "decoder_projection": verify_decoder(root / "decoder_projection.json", gpu=gpu,
                                             expected_modes={"eager", "inductor", "qkv", "gate_up", "both", "phase_policy"}),
        "decoder_gemv": decoder_gemv,
        "decoder_gemv_thresholds": decoder_thresholds(decoder_gemv, "gemv_policy"),
        "generation": generation,
        "generation_gemv": verify_generation_gemv(
            [root / f"generation_gemv_{group}.json" for group in range(3)],
            root / "generation_gemv_0_ttft20.json", gpu=gpu,
        ),
        "projection_shared_storage": verify_shared_storage(root / "projection_shared_storage.json", gpu=gpu),
    }
    policy_paths = [root / f"generation_policy_{group}.json" for group in range(3)]
    policy_diagnostic = root / "generation_policy_ttft20.json"
    if require_policy or any(path.is_file() for path in [*policy_paths, policy_diagnostic]):
        metrics["generation_policy"] = verify_generation_policy(policy_paths, policy_diagnostic, gpu=gpu)
    return metrics


def verify_legacy(root, reproduction):
    if reproduction:
        compile_file, dynamic_prefix, norm_file, projection_file, generation_prefix, holdout_file = (
            "compile_cost.json", "dynamic_", "decoder_norm.json", "decoder_projection.json",
            "generation_", "generation_holdout.json",
        )
    else:
        compile_file, dynamic_prefix, norm_file, projection_file, generation_prefix, holdout_file = (
            "compile_cost_gpu2_8x1536.json", "dynamic_lazy_gpu3_run", "decoder_gpu1.json",
            "qwen_projection_gpu3.json", "projection_generation_gpu", "projection_generation_gpu3_holdout.json",
        )
    metrics = {
        "compile_cost": verify_compile(root / compile_file),
        "dynamic": verify_dynamic(root, dynamic_prefix),
        "decoder_norm": verify_decoder(root / norm_file),
        "decoder_projection": verify_decoder(root / projection_file),
        "generation": verify_generation(
            [root / f"{generation_prefix}{gpu}.json" for gpu in range(3)], root / holdout_file,
        ),
    }
    gemv_prefix = "generation_gemv_" if reproduction else "projection_gemv_generation_gpu"
    gemv_paths = [root / f"{gemv_prefix}{index}.json" for index in range(3)]
    if any(path.is_file() for path in gemv_paths):
        diagnostic_path = root / f"{gemv_prefix}0_ttft20.json"
        metrics["generation_gemv"] = verify_generation_gemv(
            gemv_paths, diagnostic_path if diagnostic_path.is_file() else None,
        )
    oblivious_prefix = "dynamic_oblivious_" if reproduction else "dynamic_oblivious_gpu2_run"
    if any(root.glob(f"{oblivious_prefix}*.json")):
        metrics["dynamic_size_oblivious"] = verify_dynamic(
            root, oblivious_prefix, DYNAMIC_MODES + SIZE_OBLIVIOUS_MODES,
        )
    if not reproduction:
        policy_files = sorted(root.glob("decoder_policy_gpu*.json"))
        if policy_files:
            metrics["decoder_phase_policy"] = {path.stem: verify_decoder(path) for path in policy_files}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--reproduction", action="store_true", help="use historical reproduction output names")
    single_card = parser.add_mutually_exclusive_group()
    single_card.add_argument("--single-card-smoke", action="store_true", help="verify a smoke run on one L40")
    single_card.add_argument("--single-card-full", action="store_true", help="verify all matrices on one L40")
    single_card.add_argument("--reduction-cse-ablation", action="store_true",
                             help="verify the archived two-round reduction CSE ablation")
    parser.add_argument("--require-policy", action="store_true",
                        help="require projection-policy matrix and diagnostic in a full single-card run")
    parser.add_argument("--out", type=Path, help="write the recomputed metrics to this JSON file")
    args = parser.parse_args()
    if args.require_policy and not args.single_card_full:
        parser.error("--require-policy requires --single-card-full")
    root = args.results
    if args.reduction_cse_ablation:
        metrics = verify_reduction_cse_ablation(root)
    elif args.single_card_full or args.single_card_smoke:
        index, gpu = single_card_environment(root)
        if args.single_card_full:
            metrics = verify_single_card_full(root, index, gpu, require_policy=args.require_policy)
        else:
            metrics = verify_smoke(root, gpu=gpu)
        compiler_smoke = verify_compiler_smoke(root, gpu)
        if compiler_smoke:
            metrics["compiler_smoke"] = compiler_smoke
        metrics["device"] = {"index": index, **gpu}
    elif (root / "generation_smoke.json").is_file() and (root / "dynamic_1.json").is_file():
        metrics = verify_smoke(root)
    else:
        metrics = verify_legacy(root, args.reproduction)
    output = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
