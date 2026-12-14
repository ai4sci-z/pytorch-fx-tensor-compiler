"""Compare warp counts for generated row reductions on a single CUDA device."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import triton

from bench_pointwise_schedule import kernel_record
from bench_qwen_split_attention import time_graphs
from pointwise_codegen import PointwiseCodegenBackend, PointwiseSchedule
from test_row_sum_codegen import affine, affine_sum, residual, residual_sum_epilogue, row_epilogue


WARP_COUNTS = (4, 1, 2, 8)
CASES = ((32, 4096), (64, 4096), (128, 4096), (256, 4096), (64, 2048),
         (64, 3073), (64, 1536), (1024, 1536))


def measure(fn, prefix, epilogue, rows, width, *, samples, calls, ptx_dir, compare_static_width):
    torch._dynamo.reset()
    if epilogue is None:
        x = torch.randn((rows, width), device="cuda")
        bias = torch.randn((width,), device="cuda")
    else:
        x = torch.rand((rows, width), device="cuda").mul_(0.5).add_(0.25)
        x[1::2].add_(2.0)
        bias = torch.full((width,), 1.5, device="cuda")
    args = (x, bias)
    values = prefix(*args).double()
    reference = values.sum(-1, keepdim=epilogue is not None)
    bound = 2e-6 * values.abs().sum(-1, keepdim=epilogue is not None) + 1e-7
    if epilogue is not None:
        reference = epilogue(reference)
        assert int(reference.count_nonzero()) == (rows + 1) // 2
    methods = {"inductor": torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)}
    torch.testing.assert_close(methods["inductor"](*args), fn(*args), rtol=2e-4, atol=1e-3)
    variants = {}
    errors = {}
    configurations = [(f"warps_{warps}", warps, False) for warps in WARP_COUNTS]
    if compare_static_width:
        configurations.extend((f"static_width_{warps}", warps, True) for warps in (4, 8))
    for name, warps, specialize_width in configurations:
        schedule = PointwiseSchedule(num_warps=warps)
        backend = PointwiseCodegenBackend(row_sum=True, schedule=schedule, capture_compiled=True,
                                         specialize_row_width=specialize_width)
        method = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
        actual = method(*args)
        assert actual.shape == reference.shape and actual.dtype == torch.float32
        fraction = ((actual.double() - reference).abs() / bound).max().item()
        assert fraction <= 1.0 and backend.triton_calls == 1, (rows, width, name, fraction, backend.decisions)
        methods[name] = method
        variants[name] = {**kernel_record(backend, schedule, ptx_dir), "schedule": backend.decisions[0]["schedule"]}
        errors[name] = fraction

    latency, order = time_graphs(methods, args, samples=samples, calls=calls)
    default = latency["warps_4"]["samples_us"]
    ratios = {
        name: statistics.median(value / baseline for value, baseline in zip(
            record["samples_us"], default, strict=True,
        ))
        for name, record in latency.items()
    }
    return {
        "shape": [rows, width], "latency": latency, "sample_orders": order,
        "paired_ratio_vs_four_warps": ratios, "kernels": variants, "max_error_bound_fraction": errors,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1409)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--compare-static-width", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.calls) < 1:
        parser.error("Sample count and calls per graph must be positive")
    torch.manual_seed(args.seed)
    torch._inductor.config.triton.cudagraphs = False
    ptx_dir = args.out.parent / "ptx"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_properties(0)
    report = {"gpu": device.name, "gpu_uuid": str(device.uuid), "torch": torch.__version__,
              "triton": triton.__version__, "seed": args.seed, "samples": args.samples,
              "calls": args.calls, "compare_static_width": args.compare_static_width, "cases": {}}
    for fn, prefix, epilogue in ((affine_sum, affine, None), (residual_sum_epilogue, residual, row_epilogue)):
        records = report["cases"][fn.__name__] = []
        for rows, width in CASES:
            record = measure(fn, prefix, epilogue, rows, width, samples=args.samples, calls=args.calls,
                             ptx_dir=ptx_dir, compare_static_width=args.compare_static_width)
            records.append(record)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            medians = {name: round(entry["median_us"], 3) for name, entry in record["latency"].items()}
            print(f"{fn.__name__} {rows}x{width}: {medians}", flush=True)


if __name__ == "__main__":
    main()
