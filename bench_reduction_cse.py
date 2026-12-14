"""Measure explicit row-reduction CSE against the frozen pre-pass generator."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics

import torch
import triton

import pointwise_codegen
from bench_pointwise_schedule import kernel_record
from bench_qwen_split_attention import time_graphs
from bench_row_program_schedule import measured_launch
from bench_softmax_cse import SHAPES, load_baseline
from test_row_program import check_reference


def same_input(left, right):
    first_sum = torch.sum(left, dim=-1)
    second_sum = left.sum(dim=1)
    first_max = torch.amax(left, dim=-1)
    second_max = left.amax(dim=1)
    return first_sum * second_sum + first_max.exp() + (0.0 - second_max).exp()


def distinct_inputs(left, right):
    first_sum = torch.sum(left, dim=-1)
    second_sum = right.sum(dim=1)
    first_max = torch.amax(left, dim=-1)
    second_max = right.amax(dim=1)
    return first_sum * second_sum + first_max.exp() + (0.0 - second_max).exp()


def ptx_instruction_counts(path):
    counts = Counter()
    for line in path.read_text().splitlines():
        match = re.match(r"^\s*(?:@!?%\w+\s+)?([a-z][\w.]*)\b[^;]*;", line.split("//", 1)[0])
        if match:
            counts[match[1]] += 1
    assert counts, path
    return dict(sorted(counts.items()))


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
        assert result.stride() == (1,), result.stride()
        assert backend.generated == backend.triton_calls == 1, backend.decisions
        assert backend.fallback == backend.runtime_fallback == 0, backend.decisions
        decision, = backend.decisions
        elided = int(name == "cse" and fn is same_input)
        assert decision["value_ir"]["cse_eliminated"] == 2 * elided, decision
        assert decision["operations"].count("row_amax") == 2 - elided, decision
        assert decision["operations"].count("row_sum") == 2 - elided, decision
        source, = backend.sources.values()
        assert source.count("tl.reduce(") == source.count("tl.sum(") == 2 - elided, source
        kernel = kernel_record(backend, schedule, output / "ptx")
        kernels[name] = {**kernel, "decision": decision, "sources": backend.sources,
                         "ptx_instruction_counts": ptx_instruction_counts(output / kernel["ptx"])}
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
    parser.add_argument("--baseline", type=Path, required=True, help="frozen pre-pass pointwise_codegen.py")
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
        inputs = tuple(torch.randint(-13, 14, shape, device="cuda").float() * 0.125 for _ in range(2))
        reference_inputs = tuple(value.double() for value in inputs)
        for fn in (same_input, distinct_inputs):
            record = measure(fn, inputs, fn(*reference_inputs), modules, output=output,
                             samples=args.samples, graph_calls=args.graph_calls)
            report["cases"].setdefault(fn.__name__, []).append(record)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"{fn.__name__} {shape}: CSE/baseline {record['paired_ratio_vs_baseline']:.4f}", flush=True)


if __name__ == "__main__":
    main()
