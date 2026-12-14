"""Check Qwen decode attention against FP32 and time warmed CUDA Graphs."""

import argparse
import json
import statistics
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from qwen_grouped_attention import grouped_decode_sdpa
from qwen_split_attention import split_gqa_attention


SCALE = 128 ** -0.5


def repeated_decode_sdpa(query, key, value, mask, scale):
    batch, _, capacity, width = key.shape
    key = key[:, :, None].expand(batch, 2, 6, capacity, width).reshape(batch, 12, capacity, width)
    value = value[:, :, None].expand(batch, 2, 6, capacity, width).reshape(batch, 12, capacity, width)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scale)


def fp32_attention(query, key, value, mask, scale):
    queries = query.float().reshape(1, 2, 6, 128)
    scores = (queries @ key.float().transpose(-1, -2)) * scale
    valid = mask.reshape(1, 1, 1, -1)
    scores = scores.masked_fill(~valid, -float("inf"))
    # Give empty rows a finite softmax input, then set all their weights to zero.
    scores = torch.where(valid.any(dim=-1, keepdim=True), scores, 0.0)
    weights = scores.softmax(dim=-1).masked_fill(~valid, 0.0)
    return (weights @ value.float()).reshape_as(query)


def make_inputs(capacity, mask_kind, *, strided=False, logit_scale=1.0, seed=8341):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def random_tensor(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    if strided:
        query = random_tensor(1, 1, 12, 144)[..., 8:136].transpose(1, 2)
        key = random_tensor(1, capacity + 9, 2, 144)[:, 3:capacity + 3, :, 8:136].transpose(1, 2)
        value = random_tensor(1, 2, capacity + 7, 136)[:, :, 5:capacity + 5, 4:132]
    else:
        query = random_tensor(1, 12, 1, 128)
        key = random_tensor(1, 2, capacity, 128)
        value = random_tensor(1, 2, capacity, 128)
    query.mul_(logit_scale)

    positions = torch.arange(capacity, device="cuda")
    if mask_kind == "prefix":
        mask = positions < capacity - min(127, capacity // 4)
    elif mask_kind == "scattered":
        mask = positions % 5 == 3
    elif mask_kind == "last":
        mask = positions == capacity - 1
    elif mask_kind == "empty":
        mask = positions < 0
    else:
        raise ValueError(f"Unknown mask kind {mask_kind}")
    return query, key, value, mask.view(1, 1, 1, capacity), SCALE


def check_outputs(methods, args):
    reference = fp32_attention(*args)
    statistics_by_method = {}
    for name, method in methods.items():
        output = method(*args)
        if output.dtype != torch.bfloat16:
            raise AssertionError(f"{name} returned {output.dtype}, expected torch.bfloat16")
        torch.testing.assert_close(output.float(), reference, rtol=8e-3, atol=1e-3, msg=name)
        if not bool(args[3].any()):
            torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0, msg=name)
        error = (output.float() - reference).abs()
        statistics_by_method[name] = {
            "max_abs_error": error.max().item(),
            "mean_abs_error": error.mean().item(),
            "mismatched_after_bf16_rounding": int((output != reference.bfloat16()).sum()),
        }
    return statistics_by_method


def capture(method, args, calls):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            output = method(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(calls):
            output = method(*args)
    return graph, output


def time_graphs(methods, args, *, samples, calls):
    graphs = {name: capture(method, args, calls) for name, method in methods.items()}
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for graph, _ in graphs.values():
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()

    # Rotations and reversals spread the fixed inputs and warm-cache effects across methods.
    names = list(graphs)
    sample_orders = []
    raw_us = {name: [] for name in names}
    for index in range(samples):
        offset = (index // 2) % len(names)
        order = names[offset:] + names[:offset]
        if index % 2:
            order.reverse()
        sample_orders.append(order)
        for name in order:
            begin.record()
            graphs[name][0].replay()
            end.record()
            end.synchronize()
            raw_us[name].append(begin.elapsed_time(end) * 1000 / calls)

    latency = {name: {"samples_us": values, "median_us": statistics.median(values)}
               for name, values in raw_us.items()}
    return latency, sample_orders


def describe_inputs(args):
    query, key, value, mask, scale = args
    return {
        "capacity": key.shape[-2],
        "valid_positions": mask.count_nonzero().item(),
        "scale": scale,
        "query_stride": list(query.stride()),
        "key_stride": list(key.stride()),
        "value_stride": list(value.stride()),
    }


@torch.inference_mode()
def run(capacities, split_sizes, samples, graph_calls, correctness_only):
    torch.set_float32_matmul_precision("highest")
    methods = {
        "repeated_sdpa": repeated_decode_sdpa,
        "grouped_sdpa": grouped_decode_sdpa,
        **{f"split_kv_{size}": partial(split_gqa_attention, split_size=size) for size in split_sizes},
    }
    edge_cases = (
        (2049, "prefix", False, 1.0),
        (2049, "scattered", True, 1.0),
        (2051, "last", True, 16.0),
        (2051, "empty", False, 1.0),
        (4097, "scattered", False, 16.0),
    )
    correctness = []
    for capacity, mask_kind, strided, logit_scale in edge_cases:
        args = make_inputs(capacity, mask_kind, strided=strided, logit_scale=logit_scale)
        correctness.append({**describe_inputs(args), "mask": mask_kind, "strided": strided,
                            "query_multiplier": logit_scale, "errors": check_outputs(methods, args)})

    timings = []
    if not correctness_only:
        for capacity in capacities:
            args = make_inputs(capacity, "prefix")
            errors = check_outputs(methods, args)
            latency, order = time_graphs(methods, args, samples=samples, calls=graph_calls)
            timings.append({**describe_inputs(args), "mask": "prefix", "errors": errors,
                            "latency": latency, "sample_orders": order})

    return {
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "seed": 8341,
        "fp32_reference_tolerance": {"rtol": 8e-3, "atol": 1e-3},
        "samples_per_method": samples,
        "calls_per_cuda_graph": graph_calls,
        "correctness": correctness,
        "timings": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[512, 1024, 2048, 2175, 4223, 8319, 16511])
    parser.add_argument("--split-sizes", type=int, nargs="+", choices=(64, 128, 256), default=[64, 128, 256])
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--graph-calls", type=int, default=24)
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()
    if min(*args.capacities, args.samples, args.graph_calls) < 1:
        parser.error("Capacities, samples and graph calls must be positive")
    result = run(args.capacities, args.split_sizes, args.samples, args.graph_calls, args.correctness_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
