"""Select Triton launch schedules on training lengths and test unseen lengths."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
import triton

from bench_pointwise_codegen import GRAPHS, inputs
from bench_qwen_split_attention import time_graphs
from pointwise_codegen import PointwiseCodegenBackend, PointwiseSchedule


SCHEDULES = tuple(PointwiseSchedule(*pair) for pair in (
    (256, 4), (128, 4), (512, 4), (1024, 4), (256, 8), (1024, 8),
))
DEFAULT = "256x4"
SIZE_BOUNDARY = 262144
TRAIN_LENGTHS = (16387, 65539, 1048583, 4194311)
HELD_OUT_LENGTHS = (32771, 131077, 2097159, 8388617)


def label(schedule):
    return f"{schedule.block}x{schedule.num_warps}"


def measure(fn, methods, backends, length, samples, graph_calls):
    args = inputs(length)
    reference = fn(*args).view(torch.int32)
    for name, method in methods.items():
        backend = backends[name]
        calls_before = backend.triton_calls
        actual = method(*args).view(torch.int32)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0, msg=name)
        assert backend.triton_calls == calls_before + 1 and len(backend.sources) == 1, backend.decisions
    latency, order = time_graphs(methods, args, samples=samples, calls=graph_calls)
    baseline = latency[DEFAULT]["samples_us"]
    ratios = {
        name: statistics.median(value / reference for value, reference in zip(
            record["samples_us"], baseline, strict=True,
        ))
        for name, record in latency.items()
    }
    return {"length": length, "latency": latency, "sample_orders": order, "paired_ratio_vs_default": ratios}


def size_bucket(length):
    return "small" if length < SIZE_BOUNDARY else "large"


def select_schedule(training):
    selections = {}
    for bucket in ("small", "large"):
        cases = [case for case in training if size_bucket(case["length"]) == bucket]
        scores = {
            name: math.exp(statistics.mean(math.log(case["paired_ratio_vs_default"][name]) for case in cases))
            for name in cases[0]["latency"]
        }
        winner = min(scores, key=scores.__getitem__)
        selected = winner if scores[winner] <= 0.97 else DEFAULT
        selections[bucket] = {"schedule": selected, "training_ratios_vs_default": scores}
    return selections


def kernel_record(backend, schedule, artifact_dir):
    (kernel_name, source), = backend.sources.items()
    compiled = backend.compiled_kernels[kernel_name, schedule]
    launch_schedule = next(decision["schedule"] for decision in backend.decisions
                           if decision.get("name") == kernel_name)
    ptx = compiled.asm["ptx"].encode()
    digest = hashlib.sha256(ptx).hexdigest()
    ptx_file = f"{kernel_name}-{launch_schedule['block']}x{launch_schedule['num_warps']}-{digest[:12]}.ptx"
    (artifact_dir / ptx_file).write_bytes(ptx)
    return {
        "kernel": kernel_name,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "ptx": f"ptx/{ptx_file}",
        "ptx_sha256": digest,
        "ptx_target": next(line.strip() for line in ptx.decode().splitlines() if line.startswith(".target")),
        "registers_per_thread": compiled.n_regs,
        "spills": compiled.n_spills,
        "shared_memory_bytes": compiled.metadata.shared,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--graph-calls", type=int, default=8)
    parser.add_argument("--graphs", nargs="+", choices=[fn.__name__ for fn in GRAPHS])
    args = parser.parse_args()
    if min(args.samples, args.graph_calls) < 1:
        parser.error("Sample count and calls per graph must be positive")
    torch.manual_seed(13540)
    artifact_dir = args.out.parent / "ptx"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    props = torch.cuda.get_device_properties(0)
    report = {"gpu": props.name, "gpu_uuid": str(props.uuid), "torch": torch.__version__, "triton": triton.__version__,
              "seed": 13540, "samples": args.samples, "graph_calls": args.graph_calls, "default": DEFAULT,
              "selection_size_boundary": SIZE_BOUNDARY, "required_training_reduction": 0.03,
              "training_lengths": TRAIN_LENGTHS, "held_out_lengths": HELD_OUT_LENGTHS, "graphs": {}}
    for fn in GRAPHS:
        if args.graphs and fn.__name__ not in args.graphs:
            continue
        torch._dynamo.reset()
        backends = {label(schedule): PointwiseCodegenBackend(schedule=schedule, capture_compiled=True)
                    for schedule in SCHEDULES}
        methods = {name: torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
                   for name, backend in backends.items()}
        training = [measure(fn, methods, backends, size, args.samples, args.graph_calls) for size in TRAIN_LENGTHS]
        selected = select_schedule(training)
        validation = []
        for size in HELD_OUT_LENGTHS:
            result = measure(fn, methods, backends, size, args.samples, args.graph_calls)
            result["selected"] = selected[size_bucket(size)]["schedule"]
            validation.append(result)
        assert all(backend.generated == 1 for backend in backends.values()), fn.__name__
        machine_code = {label(schedule): kernel_record(backends[label(schedule)], schedule, artifact_dir)
                        for schedule in SCHEDULES}
        assert len({record["source_sha256"] for record in machine_code.values()}) == 1, machine_code
        assert len({record["ptx_sha256"] for record in machine_code.values()}) > 1, machine_code
        baseline = backends[DEFAULT]
        report["graphs"][fn.__name__] = {"source": next(iter(baseline.sources.values())),
                                         "decision": baseline.decisions[0], "training": training,
                                         "selections": selected, "held_out": validation, "kernel_records": machine_code}
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(fn.__name__, {case["length"]: (case["selected"], round(
            case["paired_ratio_vs_default"][case["selected"]], 3,
        )) for case in validation}, flush=True)


if __name__ == "__main__":
    main()
