"""Compare compiler-generated multi-row tiles at fixed warp count on CUDA."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import triton

from bench_pointwise_schedule import kernel_record
from bench_qwen_split_attention import time_graphs
from bench_row_program_schedule import measured_launch
from pointwise_codegen import PointwiseCodegenBackend, PointwiseSchedule
from qwen_profile import profile_decode
from test_row_program import (
    affine_softmax,
    centered_square_sum,
    check_reference,
    maximum_exponential,
    nonfinite_row_input,
    stable_softmax,
)


ROW_TILES = (1, 2, 4, 8)
NUM_WARPS = 4
MAX_TILE_ELEMENTS = 4096
MIN_TRAINING_REDUCTION = 0.03
SHAPES = {
    "calibration": ((2048, 64), (4096, 256)),
    "held_out": ((1027, 95), (4093, 127), (8191, 257)),
    "wide_control": ((257, 1536), (65, 4096)),
}


def width_bucket(width):
    if width <= 128:
        return "width_le_128"
    if width <= 512:
        return "width_129_to_512"
    return "wide"


def tile_name(rows_per_program):
    return f"rows_{rows_per_program}"


def eligible_tiles(width):
    block = triton.next_power_of_2(width)
    return tuple(tile for tile in ROW_TILES if tile * block <= MAX_TILE_ELEMENTS)


def tile_backend(rows_per_program, *, capture_compiled=False):
    schedule = PointwiseSchedule(num_warps=NUM_WARPS, rows_per_program=rows_per_program)
    return PointwiseCodegenBackend(row_program=True, schedule=schedule, capture_compiled=capture_compiled)


def checked_result(fn, actual, reference, expected_stride):
    assert actual.stride() == expected_stride, (fn.__name__, actual.stride(), expected_stride)
    return check_reference(actual, reference, check_probabilities=fn is stable_softmax)


def checked_tile(fn, inputs, reference, expected_stride, rows_per_program, *, capture_compiled=False):
    rows, width = inputs[0].shape
    backend = tile_backend(rows_per_program, capture_compiled=capture_compiled)
    method = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    errors = checked_result(fn, method(*inputs), reference, expected_stride)
    assert backend.generated == backend.triton_calls == 1, backend.decisions
    assert backend.fallback == backend.runtime_fallback == 0, backend.decisions
    decision, = backend.decisions
    assert decision["accepted"], decision
    schedule = decision["schedule"]
    assert schedule["block"] == triton.next_power_of_2(width), schedule
    assert schedule["num_warps"] == NUM_WARPS, schedule
    assert schedule.get("rows_per_program", 1) == rows_per_program, schedule
    if rows_per_program > 1:
        assert schedule["grid"] == triton.cdiv(rows, rows_per_program), schedule
    return backend, method, errors


def measure(fn, inputs, reference, *, output, samples, graph_calls):
    torch._dynamo.reset()
    rows, width = inputs[0].shape
    eager = fn(*inputs)
    expected_stride = eager.stride()
    errors = {"eager": checked_result(fn, eager, reference, expected_stride)}
    methods = {}
    kernels = {}
    for rows_per_program in eligible_tiles(width):
        name = tile_name(rows_per_program)
        backend, methods[name], errors[name] = checked_tile(
            fn, inputs, reference, expected_stride, rows_per_program, capture_compiled=True,
        )
        decision, = backend.decisions
        kernels[name] = {
            **kernel_record(backend, backend.schedule, output / "ptx"),
            "decision": decision,
            "sources": backend.sources,
        }
        assert decision["value_ir"] == kernels["rows_1"]["decision"]["value_ir"], decision

    inductor = torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)
    methods["inductor"] = inductor
    errors["inductor"] = checked_result(fn, inductor(*inputs), reference, expected_stride)
    latency, orders = time_graphs(methods, inputs, samples=samples, calls=graph_calls)
    for rows_per_program in eligible_tiles(width):
        name = tile_name(rows_per_program)
        trace = output / "traces" / f"{fn.__name__}-{rows}x{width}-{name}.json"
        launch = measured_launch(methods[name], inputs, trace)
        assert launch["grid"] == [triton.cdiv(rows, rows_per_program), 1, 1], launch
        assert launch["threads"] == [32 * NUM_WARPS, 1, 1], launch
        kernels[name].update(actual_launch=launch, trace=str(trace.relative_to(output)))

    inductor_trace = output / "traces" / f"{fn.__name__}-{rows}x{width}-inductor.json"
    inductor_profile = profile_decode(lambda _: inductor(*inputs), steps=1, trace_path=inductor_trace)
    inductor_profile["trace"] = str(inductor_trace.relative_to(output))
    ratios = {
        baseline: {
            method: statistics.median(value / base for value, base in zip(
                entry["samples_us"], latency[baseline]["samples_us"], strict=True,
            ))
            for method, entry in latency.items()
        }
        for baseline in ("rows_1", "inductor")
    }
    return {
        "graph": fn.__name__, "shape": [rows, width], "input_shapes": [list(x.shape) for x in inputs],
        "output_shape": list(eager.shape), "output_stride": list(expected_stride), "latency": latency,
        "sample_orders": orders, "paired_ratios": ratios, "kernels": kernels,
        "inductor_profile": inductor_profile, "errors_vs_fp64": errors,
    }


def select_schedule(calibration):
    selections = {}
    for bucket in ("width_le_128", "width_129_to_512"):
        cases = [case for case in calibration if width_bucket(case["shape"][1]) == bucket]
        scores = {
            name: math.exp(statistics.mean(math.log(case["paired_ratios"]["rows_1"][name]) for case in cases))
            for name in cases[0]["kernels"]
        }
        winner = min(scores, key=scores.__getitem__)
        selected = winner if scores[winner] <= 1 - MIN_TRAINING_REDUCTION else "rows_1"
        selections[bucket] = {"schedule": selected, "calibration_geometric_mean_vs_rows_1": scores}
    return selections


def correctness_controls():
    inputs = nonfinite_row_input()
    results = {}
    for fn, reference in (
        (stable_softmax, torch.softmax(inputs.double(), dim=-1)),
        (maximum_exponential, inputs.double().amax(dim=-1).exp()),
    ):
        torch._dynamo.reset()
        stride = fn(inputs).stride()
        cases = {}
        for rows_per_program in ROW_TILES:
            backend, _, errors = checked_tile(fn, (inputs,), reference, stride, rows_per_program)
            cases[tile_name(rows_per_program)] = {
                "errors_vs_fp64": errors, "decision": backend.decisions[0], "sources": backend.sources,
            }
        results[fn.__name__] = {"shape": list(inputs.shape), "output_stride": list(stride), "cases": cases}

    torch._dynamo.reset()
    wide = torch.randn((9, 1024), device="cuda")
    too_large = tile_backend(8)
    compiled = torch.compile(stable_softmax, backend=too_large, dynamic=False, fullgraph=True)
    torch.testing.assert_close(compiled(wide), stable_softmax(wide), rtol=0, atol=0)
    assert too_large.generated == too_large.triton_calls == too_large.runtime_fallback == 0, too_large.decisions
    assert too_large.fallback == 1, too_large.decisions
    decision, = too_large.decisions
    assert not decision["accepted"] and "row tile" in decision["reason"], decision
    results["tile_limit"] = {"shape": list(wide.shape), "rows_per_program": 8, "decision": decision}
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5561)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--graph-calls", type=int, default=24)
    parser.add_argument("--check-only", action="store_true", help="run nonfinite and tile-limit controls")
    args = parser.parse_args()
    if min(args.samples, args.graph_calls) < 1:
        parser.error("Samples and graph calls must be positive")
    torch.manual_seed(args.seed)
    torch._inductor.config.triton.cudagraphs = False
    output = args.out.parent
    output.mkdir(parents=True, exist_ok=True)
    if not args.check_only:
        (output / "ptx").mkdir(exist_ok=True)
        (output / "traces").mkdir(exist_ok=True)

    device = torch.cuda.get_device_properties(0)
    report = {
        "gpu": device.name, "gpu_uuid": str(device.uuid), "torch": torch.__version__, "triton": triton.__version__,
        "seed": args.seed, "samples": args.samples, "graph_calls": args.graph_calls, "num_warps": NUM_WARPS,
        "rows_per_program": ROW_TILES, "max_tile_elements": MAX_TILE_ELEMENTS, "shapes": SHAPES,
        "min_training_reduction": MIN_TRAINING_REDUCTION, "checks": correctness_controls(), "cases": {},
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Nonfinite rows, rank-1 tails and tile element limit verified", flush=True)
    if args.check_only:
        return

    for split, shapes in SHAPES.items():
        report["cases"][split] = []
        for rows, width in shapes:
            x = torch.randn((rows, width), device="cuda") * 3
            column_bias = torch.randn((width,), device="cuda")
            row_scale = torch.rand((rows, 1), device="cuda") + 0.5
            sum_input = x * 0.0625
            logits = (x * 0.5 + column_bias).double()
            cases = (
                (stable_softmax, (x,), torch.softmax(x.double(), dim=-1)),
                (affine_softmax, (x, column_bias, row_scale), torch.softmax(logits, dim=-1) * row_scale + 0.125),
                (centered_square_sum, (sum_input,), centered_square_sum(sum_input.double())),
            )
            for fn, inputs, reference in cases:
                record = measure(fn, inputs, reference, output=output, samples=args.samples, graph_calls=args.graph_calls)
                if split != "calibration":
                    bucket = width_bucket(width)
                    selection = report["selections"].get(bucket, {"schedule": "rows_1"})
                    record["selected_schedule"] = selection["schedule"]
                report["cases"][split].append(record)
                args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                ratios = {name: round(ratio, 4) for name, ratio in record["paired_ratios"]["rows_1"].items()}
                print(f"{split} {fn.__name__} {rows}x{width}, paired ratios vs rows_1: {ratios}", flush=True)
        if split == "calibration":
            report["selections"] = select_schedule(report["cases"]["calibration"])
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
