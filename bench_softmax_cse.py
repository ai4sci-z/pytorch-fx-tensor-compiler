"""Measure softmax CSE against the frozen generator before the optimization."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import statistics
import sys

import torch
import triton

import pointwise_codegen
from bench_pointwise_schedule import kernel_record
from bench_qwen_split_attention import time_graphs
from bench_row_program_schedule import measured_launch
from test_row_program import check_reference


SHAPES = ((257, 513), (1024, 1536), (64, 4096))


def same_input(left, right):
    return torch.softmax(left, -1) + left.softmax(dim=1)


def distinct_inputs(left, right):
    return torch.softmax(left, -1) + right.softmax(dim=1)


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("pointwise_codegen_before_cse", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def measure(fn, inputs, reference, modules, *, output, samples, graph_calls):
    torch._dynamo.reset()
    rows, width = inputs[0].shape
    methods, kernels, errors = {}, {}, {}
    for name, module in modules.items():
        schedule = module.PointwiseSchedule()
        backend = module.PointwiseCodegenBackend(row_program=True, schedule=schedule, capture_compiled=True)
        method = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
        result = method(*inputs)
        errors[name] = check_reference(result, reference)
        assert result.stride() == inputs[0].stride(), result.stride()
        assert backend.generated == backend.triton_calls == 1, backend.decisions
        assert backend.fallback == backend.runtime_fallback == 0, backend.decisions
        decision, = backend.decisions
        elided = int(name == "cse" and fn is same_input)
        assert decision["value_ir"]["cse_eliminated"] == elided, decision
        assert decision["operations"].count("row_amax") == 2 - elided, decision
        assert decision["operations"].count("row_sum") == 2 - elided, decision
        kernels[name] = {**kernel_record(backend, schedule, output / "ptx"),
                         "decision": decision, "sources": backend.sources}
        methods[name] = method

    for artifact in ("source_sha256", "ptx_sha256"):
        assert (kernels["baseline"][artifact] == kernels["cse"][artifact]) == (fn is distinct_inputs), kernels
    torch.testing.assert_close(methods["baseline"](*inputs), methods["cse"](*inputs), rtol=0, atol=0)
    latency, orders = time_graphs(methods, inputs, samples=samples, calls=graph_calls)
    for name, method in methods.items():
        trace = output / "traces" / f"{fn.__name__}-{rows}x{width}-{name}.json"
        kernels[name].update(actual_launch=measured_launch(method, inputs, trace),
                             trace=str(trace.relative_to(output)))
    paired = statistics.median(value / baseline for value, baseline in zip(
        latency["cse"]["samples_us"], latency["baseline"]["samples_us"], strict=True,
    ))
    return {"shape": [rows, width], "latency": latency, "sample_orders": orders,
            "paired_ratio_vs_baseline": paired, "kernels": kernels, "errors_vs_fp64": errors}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="frozen pre-CSE pointwise_codegen.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7711)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--graph-calls", type=int, default=32)
    args = parser.parse_args()
    if min(args.samples, args.graph_calls) < 1:
        parser.error("Samples and graph calls must be positive")
    torch.manual_seed(args.seed)
    output = args.out.parent
    (output / "ptx").mkdir(parents=True, exist_ok=True)
    (output / "traces").mkdir(exist_ok=True)
    modules = {"baseline": load_baseline(args.baseline), "cse": pointwise_codegen}
    device = torch.cuda.get_device_properties(0)
    report = {"gpu": device.name, "gpu_uuid": str(device.uuid), "torch": torch.__version__,
              "triton": triton.__version__, "seed": args.seed, "samples": args.samples,
              "graph_calls": args.graph_calls,
              "generator_sha256": {name: sha256(Path(module.__file__).read_bytes()).hexdigest()
                                   for name, module in modules.items()},
              "cases": {}}
    for shape in SHAPES:
        left, right = (torch.randn(shape, device="cuda") * 3 for _ in range(2))
        left_ref, right_ref = (torch.softmax(value.double(), dim=-1) for value in (left, right))
        cases = ((same_input, left_ref + left_ref), (distinct_inputs, left_ref + right_ref))
        for fn, reference in cases:
            record = measure(fn, (left, right), reference, modules, output=output,
                             samples=args.samples, graph_calls=args.graph_calls)
            report["cases"].setdefault(fn.__name__, []).append(record)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"{fn.__name__} {shape}: CSE/baseline {record['paired_ratio_vs_baseline']:.4f}", flush=True)


if __name__ == "__main__":
    main()
