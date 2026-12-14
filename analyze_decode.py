"""Recompute the L40 decode experiment from the archived timing samples."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


MODES = ("inductor", "mini", "inductor_graph", "mini_graph")
METRICS = ("ttft_ms", "tpot_ms", "output_tokens_per_s", "peak_allocated_bytes")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recompute(samples, reported, repeats, output_tokens, decode_steps):
    if len(samples) != repeats:
        raise ValueError(f"Expected {repeats} samples, got {len(samples)}")
    for sample in samples:
        if any(not math.isfinite(sample[key]) or sample[key] <= 0 for key in METRICS):
            raise ValueError("Invalid timing or memory measurement")
        request_ms = sample["ttft_ms"] + decode_steps * sample["tpot_ms"]
        if not math.isclose(sample["output_tokens_per_s"], output_tokens * 1000 / request_ms):
            raise ValueError("Throughput does not agree with the timing sample")
    result = {key: median(sample[key] for sample in samples) for key in METRICS}
    if any(not math.isclose(value, reported[key]) for key, value in result.items()):
        raise ValueError("Reported medians do not agree with the samples")
    return result


def summarize_run(data, expected_cases):
    if {(row["batch"], row["prompt_tokens"]) for row in data["cases"]} != expected_cases or (
        len(data["cases"]) != len(expected_cases)
    ):
        raise ValueError("Unexpected decode experiment matrix")
    if data["repeats"] != 6 or not data["shared_inductor_prefill"]:
        raise ValueError("Expected six rounds and shared Inductor prefill")

    cases = {}
    for row in data["cases"]:
        batch, prompt = row["batch"], row["prompt_tokens"]
        generated = row["generated_tokens"]
        if generated != 128:
            raise ValueError("Expected 128 generated tokens")
        graph = row["cuda_graph"]
        medians = {}
        for mode in ("inductor", "mini"):
            exact = graph["exactness_against_uncaptured"][mode]
            if (exact["greedy_tokens_exact_to_uncaptured"] is not True
                    or exact["teacher_forced_logits_exact_to_uncaptured"] is not True):
                raise ValueError(f"Replay differs from uncaptured {mode} at {batch}x{prompt}")
            medians[mode] = recompute(row["samples"][mode], row["median"][mode],
                                     data["repeats"], batch * generated, generated - 1)
            medians[f"{mode}_graph"] = recompute(graph["samples"][mode], graph["median"][mode],
                                                data["repeats"], batch * generated, generated - 1)
        profiling = {}
        for mode in MODES:
            profile = row["decode_profile"][mode]
            steps = profile["decode_steps"]
            if steps != 12:
                raise ValueError("Expected twelve profiled steps")
            attention = profile["name_based_cuda_families"].get("attention_or_softmax", {})
            profiling[mode] = {
                "kernels_per_step": profile["kernel_count"] / steps,
                "attention_or_softmax_ms_per_step": attention.get("total_us", 0) / steps / 1000,
                "gpu_active_ms_per_step": profile["gpu_active_us_per_token"] / 1000,
                "gpu_internal_gap_ms_per_step": profile["gpu_internal_gap_us_per_token"] / 1000,
            }
        cases[f"{batch}x{prompt}"] = {
            "medians": medians,
            "capture": graph["capture"],
            "profiling": profiling,
            "projection_rewrites": row["rewrites_per_graph"],
            "grouped_attention_rewrites": row["grouped_attention_per_graph"],
            "correctness_against_inductor": row["correctness_against_inductor"],
            "graph_tpot_reduction_pct": (
                100 * (1 - medians["mini_graph"]["tpot_ms"] / medians["inductor_graph"]["tpot_ms"])
            ),
            "total_tpot_reduction_pct": (
                100 * (1 - medians["mini_graph"]["tpot_ms"] / medians["inductor"]["tpot_ms"])
            ),
        }
    return cases


def summarize_parity(data):
    if (data["batch"], data["prompt_tokens"], data["generated_tokens"]) != (32, 128, 128):
        raise ValueError("Unexpected parity workload")
    result = {}
    for name, variant in data["variants"].items():
        comparisons = {}
        for reference in ("vs_eager", "vs_inductor"):
            if reference not in variant:
                continue
            row = variant[reference]
            divergence = row["greedy_divergence"]
            if (row["greedy_total_tokens"] != 4096
                    or sum(item["mismatched_tokens"] for item in divergence) != row["greedy_mismatched_tokens"]):
                raise ValueError(f"Inconsistent mismatch counts for {name} {reference}")
            comparisons[reference] = {
                "greedy_mismatched_tokens": row["greedy_mismatched_tokens"],
                "greedy_divergence": divergence,
                "teacher_forced_margins": [
                    item["reference_top1_top2_margin"] for item in row["teacher_forced_top1_mismatches"]
                ],
                "teacher_forced_logit_error": row["teacher_forced_logit_error"],
            }
        if "warm_tpot_ms_samples" in variant:
            samples = variant["warm_tpot_ms_samples"]
            if len(samples) != 6 or not math.isclose(median(samples), variant["median_warm_tpot_ms"]):
                raise ValueError(f"Inconsistent parity timing for {name}")
            comparisons["median_warm_tpot_ms"] = median(samples)
        result[name] = comparisons
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive
    parity = load(archive / "parity.json")
    case_sets = {
        "graph.json": {(1, 128), (1, 2048), (32, 128), (32, 512)},
        "ablation/full-policy.json": {(32, 128), (32, 512), (1, 2048)},
        "ablation/no-grouped.json": {(32, 512), (1, 2048)},
        "ablation/no-qkv.json": {(32, 128), (1, 128)},
    }
    fields = ("gpu", "gpu_uuid", "torch", "model", "revision", "dtype")
    environment = {key: parity[key] for key in fields}
    if environment["gpu"] != "NVIDIA L40" or environment["dtype"] != "BF16":
        raise ValueError("Expected BF16 on NVIDIA L40")
    reports = {}
    for filename, cases in case_sets.items():
        data = load(archive / filename)
        if any(data[key] != value for key, value in environment.items()):
            raise ValueError(f"Environment differs in {filename}")
        reports[filename] = summarize_run(data, cases)
    print(json.dumps({"environment": environment, "runs": reports, "parity": summarize_parity(parity)},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
