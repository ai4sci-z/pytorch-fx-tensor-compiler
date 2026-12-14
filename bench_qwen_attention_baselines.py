"""Compare masked static-cache decode with fixed-prefix SDPA on a single GPU."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench_qwen_split_attention import check_outputs, describe_inputs, make_inputs, time_graphs
from qwen_grouped_attention import grouped_decode_sdpa
from qwen_split_attention import split_gqa_attention


def padded_mask_sdpa(query, key, value, mask, scale, *, aligned_mask):
    return grouped_decode_sdpa(query, key, value, aligned_mask, scale)


def grouped_prefix_sdpa(query, key, value, mask, scale, *, length):
    return grouped_decode_sdpa(query, key[:, :, :length], value[:, :, :length], None, scale)


def flash_prefix_gqa(query, key, value, mask, scale, *, length):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(
            query, key[:, :, :length], value[:, :, :length], scale=scale, enable_gqa=True,
        )


def selected_ops(method, args):
    method(*args)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
        method(*args)
    return sorted(event.key for event in profiler.key_averages() if "scaled_dot_product" in event.key)


@torch.inference_mode()
def run(capacities, samples, graph_calls):
    torch.set_float32_matmul_precision("highest")
    cases = []
    for capacity in capacities:
        args = make_inputs(capacity, "prefix")
        inputs = describe_inputs(args)
        length = inputs["valid_positions"]
        padded_width = triton.cdiv(capacity, 8) * 8
        aligned_mask = torch.empty((1, 1, 1, padded_width), device="cuda", dtype=torch.bool)[..., :capacity]
        aligned_mask.copy_(args[3])
        methods = {
            "grouped_sdpa": grouped_decode_sdpa,
            "grouped_sdpa_aligned_mask": partial(padded_mask_sdpa, aligned_mask=aligned_mask),
            "grouped_sdpa_fixed_prefix": partial(grouped_prefix_sdpa, length=length),
            "flash_gqa_fixed_prefix": partial(flash_prefix_gqa, length=length),
            "split_kv_64": partial(split_gqa_attention, split_size=64),
        }
        errors = check_outputs(methods, args)
        latency, order = time_graphs(methods, args, samples=samples, calls=graph_calls)
        cases.append({
            **inputs,
            "mask_stride": list(args[3].stride()),
            "aligned_mask_stride": list(aligned_mask.stride()),
            "errors": errors,
            "latency": latency,
            "sample_orders": order,
            "sdpa_ops": {name: selected_ops(method, args) for name, method in methods.items()},
        })

    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "seed": 8341,
        "samples_per_method": samples,
        "calls_per_cuda_graph": graph_calls,
        "fixed_prefix_assumption": "Host knows the valid prefix length before CUDA Graph capture",
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[512, 2175, 4223, 8319, 16511])
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--graph-calls", type=int, default=24)
    args = parser.parse_args()
    if min(*args.capacities, args.samples, args.graph_calls) < 1:
        parser.error("Capacities, samples and graph calls must be positive")
    result = run(args.capacities, args.samples, args.graph_calls)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
