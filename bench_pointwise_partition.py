"""Measure the cost of extracting legal pointwise regions from mixed FX graphs."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from bench_qwen_split_attention import time_graphs
from pointwise_partition import PointwisePartitionBackend
from qwen_profile import profile_decode
from test_pointwise_partition import around_broadcast_matmul, around_matmul, integer_tensor


def matmul_reduction(x, y):
    a = torch.relu((x + y) * 2.0)
    product = a @ y
    return torch.relu((product + x) * 0.5).sum(dim=-1)


def reduction_epilogue(x, y):
    a = torch.relu((x + y) * 2.0)
    total = a.sum(dim=-1)
    return torch.relu(total * 0.5 + 2.0)


CASES = {
    "matmul_live_output": around_matmul,
    "matmul_reduction": matmul_reduction,
    "reduction_epilogue": reduction_epilogue,
}
SELECTIONS = {"no_extraction": (), "first_region": (0,), "second_region": (1,), "all_regions": None}
POLICY_REGIONS = {"matmul_live_output": (0, 1), "matmul_reduction": (0,), "reduction_epilogue": ()}


def measure(fn, size, samples, graph_calls, expected_policy):
    static_broadcast = fn is around_broadcast_matmul
    args = (integer_tensor((size, size)), integer_tensor((size, size)))
    if static_broadcast:
        args += (integer_tensor((size,)),)
    reference = fn(*args)
    methods = {"inductor": torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)}
    backends = {
        name: PointwisePartitionBackend(region_indices=indices, preserve_reduction_fusion=False,
                                        static_broadcast=static_broadcast)
        for name, indices in SELECTIONS.items()
    }
    backends["preserve_sum_fusion"] = PointwisePartitionBackend(static_broadcast=static_broadcast)
    if static_broadcast:
        backends["same_shape_only"] = PointwisePartitionBackend()
    for label, backend in backends.items():
        methods[label] = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    for name, method in methods.items():
        torch.testing.assert_close(method(*args), reference, rtol=0, atol=0, msg=name)

    decisions = {}
    def candidate_metadata(decision):
        return [{key: value for key, value in item.items() if key != "decision"}
                for item in decision["candidates"]]

    candidates = candidate_metadata(backends["no_extraction"].decisions[0])
    assert len(candidates) == 2, candidates
    for name, backend in backends.items():
        decision, = backend.decisions
        if name == "same_shape_only":
            assert all(len(region["nodes"]) == 2 for region in decision["regions"]), decision
            assert len(decision["regions"]) == 2, decision
            decisions[name] = decision
            continue
        assert candidate_metadata(decision) == candidates, decision
        selected = SELECTIONS.get(name, expected_policy)
        if selected is None:
            selected = range(len(candidates))
        assert tuple(region["index"] for region in decision["regions"]) == tuple(selected), decision
        decisions[name] = decision

    latency, orders = time_graphs(methods, args, samples=samples, calls=graph_calls)
    baseline = latency["no_extraction"]["samples_us"]
    paired_delta = {}
    for name, latency_record in latency.items():
        values = [value - control for value, control in zip(latency_record["samples_us"], baseline, strict=True)]
        paired_delta[name] = {"samples_us": values, "median_us": statistics.median(values)}

    profiles = {}
    for name, method in methods.items():
        profiles[name] = profile_decode(lambda _: method(*args), steps=3)
    return {"size": size, "latency": latency, "sample_orders": orders,
            "paired_delta_vs_no_extraction": paired_delta, "profiles": profiles,
            "decisions": decisions, "sources": backends["all_regions"].sources}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[64, 256, 1024])
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--graph-calls", type=int, default=16)
    parser.add_argument("--cases", nargs="+", choices=(*CASES, "broadcast_matmul"), default=tuple(CASES))
    args = parser.parse_args()
    if min(*args.sizes, args.samples, args.graph_calls) < 1:
        parser.error("sizes, samples, and graph calls must be positive")
    torch.manual_seed(889)
    torch.set_float32_matmul_precision("highest")
    torch._inductor.config.triton.cudagraphs = False
    props = torch.cuda.get_device_properties(0)
    report = {"gpu": props.name, "gpu_uuid": str(props.uuid), "torch": torch.__version__, "seed": 889,
              "samples": args.samples, "graph_calls": args.graph_calls, "cases": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.cases:
        report["cases"][name] = []
        if name == "broadcast_matmul":
            fn, expected_policy = around_broadcast_matmul, (0, 1)
        else:
            fn, expected_policy = CASES[name], POLICY_REGIONS[name]
        for size in args.sizes:
            torch._dynamo.reset()
            measurement = measure(fn, size, args.samples, args.graph_calls, expected_policy)
            report["cases"][name].append(measurement)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(name, size, {label: round(result["median_us"], 3)
                               for label, result in measurement["latency"].items()}, flush=True)


if __name__ == "__main__":
    main()
