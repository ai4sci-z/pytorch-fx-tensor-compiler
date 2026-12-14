"""Isolate the effect of warp count on two generated softmax graphs."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import triton

from bench_pointwise_schedule import kernel_record
from bench_qwen_split_attention import time_graphs
from pointwise_codegen import PointwiseCodegenBackend, PointwiseSchedule
from qwen_profile import profile_decode
from test_row_program import affine_softmax, check_reference, stable_softmax


SHAPES = ((64, 4096), (1024, 1536))
WARP_COUNTS = (2, 4, 8)


def measured_launch(method, args, trace_path):
    profile = profile_decode(lambda _: method(*args), steps=1, trace_path=trace_path)
    assert profile["kernel_count"] == 1, profile
    events = json.loads(trace_path.read_text())["traceEvents"]
    launch, = (event for event in events if event.get("cat") == "kernel" and event.get("ph") == "X")
    return {"kernel": launch["name"], "grid": launch["args"]["grid"], "threads": launch["args"]["block"]}


def measure(fn, inputs, reference, *, output, samples, graph_calls):
    torch._dynamo.reset()
    rows, width = inputs[0].shape
    probabilities = fn is stable_softmax
    expected_stride = fn(*inputs).stride()
    methods = {"inductor": torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)}
    errors = {"inductor": check_reference(methods["inductor"](*inputs), reference,
                                         check_probabilities=probabilities)}
    kernels = {}
    for warps in WARP_COUNTS:
        name = f"warps_{warps}"
        schedule = PointwiseSchedule(num_warps=warps)
        backend = PointwiseCodegenBackend(row_program=True, schedule=schedule, capture_compiled=True)
        method = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
        actual = method(*inputs)
        assert actual.stride() == expected_stride, (name, actual.stride(), expected_stride)
        errors[name] = check_reference(actual, reference, check_probabilities=probabilities)
        assert backend.triton_calls == backend.generated == 1, backend.decisions
        assert not backend.fallback and not backend.runtime_fallback, backend.decisions
        decision, = backend.decisions
        launch = decision["schedule"]
        assert launch["num_warps"] == warps and launch["block"] == triton.next_power_of_2(width), launch
        kernels[name] = {**kernel_record(backend, schedule, output / "ptx"), "schedule": launch}
        methods[name] = method

    assert len({entry["source_sha256"] for entry in kernels.values()}) == 1, kernels
    assert len({entry["ptx_sha256"] for entry in kernels.values()}) == len(WARP_COUNTS), kernels
    latency, order = time_graphs(methods, inputs, samples=samples, calls=graph_calls)
    for warps in WARP_COUNTS:
        name = f"warps_{warps}"
        trace = output / "traces" / f"{fn.__name__}-{rows}x{width}-{warps}.json"
        launch = measured_launch(methods[name], inputs, trace)
        assert launch["grid"] == [rows, 1, 1] and launch["threads"] == [32 * warps, 1, 1], launch
        kernels[name].update(actual_launch=launch, trace=str(trace.relative_to(output)))

    ratios = {
        baseline: {
            name: statistics.median(value / ref for value, ref in zip(
                entry["samples_us"], latency[baseline]["samples_us"], strict=True,
            ))
            for name, entry in latency.items() if name != baseline
        }
        for baseline in ("warps_4", "inductor")
    }
    return {"shape": [rows, width], "latency": latency, "sample_orders": order,
            "paired_ratios": ratios, "kernels": kernels, "errors_vs_fp64": errors}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3289)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--graph-calls", type=int, default=16)
    args = parser.parse_args()
    if min(args.samples, args.graph_calls) < 1:
        parser.error("Sample count and calls per graph must be positive")
    output = args.out.parent
    (output / "ptx").mkdir(parents=True, exist_ok=True)
    (output / "traces").mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    torch._inductor.config.triton.cudagraphs = False
    device = torch.cuda.get_device_properties(0)
    report = {"gpu": device.name, "gpu_uuid": str(device.uuid), "torch": torch.__version__,
              "triton": triton.__version__, "seed": args.seed, "samples": args.samples,
              "graph_calls": args.graph_calls, "cases": {}}
    for rows, width in SHAPES:
        x = torch.randn((rows, width), device="cuda") * 3
        column_bias = torch.randn((width,), device="cuda")
        row_scale = torch.rand((rows, 1), device="cuda") + 0.5
        logits = (x * 0.5 + column_bias).double()
        cases = (
            (stable_softmax, (x,), torch.softmax(x.double(), dim=-1)),
            (affine_softmax, (x, column_bias, row_scale), torch.softmax(logits, dim=-1) * row_scale + 0.125),
        )
        for fn, inputs, reference in cases:
            record = measure(fn, inputs, reference, output=output, samples=args.samples, graph_calls=args.graph_calls)
            report["cases"].setdefault(fn.__name__, []).append(record)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            medians = {name: round(entry["median_us"], 3) for name, entry in record["latency"].items()}
            print(f"{fn.__name__} {rows}x{width}: {medians}", flush=True)


if __name__ == "__main__":
    main()
