"""Compare fixed-width row programs across changing leading dimensions on CUDA."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch
import triton

from bench_qwen_split_attention import time_graphs
from bench_symbolic_broadcast import InductorBackend, codegen_artifacts, compile_counts
from pointwise_codegen import PointwiseCodegenBackend, PointwiseSchedule, _runtime_supported, _StaticLayout
from test_row_program import affine_softmax, centered_square_sum, check_reference, stable_softmax


METHODS = ("static_project5", "dynamic_project5", "dynamic_inductor")
ROWS = (17, 129, 1027, 257, 17, 4093, 129)
WIDTHS = {affine_softmax: 127, centered_square_sum: 513}
TILED_CONTROL_ROWS = (17, 39, 257, 1027)


def make_cases(fn, row_sequence=ROWS):
    width = WIDTHS[fn]
    bias = torch.randn(width, device="cuda")
    cases = []
    for rows in row_sequence:
        x = torch.randn((rows, width), device="cuda")
        if fn is affine_softmax:
            x *= 3
            scale = torch.rand((rows, 1), device="cuda") + 0.5
            args = (x, bias, scale)
            reference = torch.softmax((x * 0.5 + bias).double(), dim=-1) * scale + 0.125
        else:
            x *= 0.1875
            args = (x,)
            reference = centered_square_sum(x.double())
        cases.append((args, reference, fn(*args).stride()))
    return cases


def mark_rows(inputs):
    x = inputs[0]
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.mark_static(x, 1)
    if len(inputs) == 3:
        column_bias, row_scale = inputs[1:]
        torch._dynamo.mark_static(column_bias, 0)
        torch._dynamo.mark_dynamic(row_scale, 0)
        torch._dynamo.mark_static(row_scale, 1)


def compile_method(fn, mode, *, rows_per_program=1):
    if mode == "dynamic_inductor":
        backend = InductorBackend()
    else:
        schedule = PointwiseSchedule(rows_per_program=rows_per_program)
        backend = PointwiseCodegenBackend(row_program=True, dynamic_rows=mode == "dynamic_project5",
                                          capture_compiled=True, schedule=schedule)
    # Explicit tensor marks control which dimensions are dynamic.
    setting = False if mode == "static_project5" else None
    return backend, torch.compile(fn, backend=backend, dynamic=setting, fullgraph=True)


def check_result(result, reference, stride, *, probabilities=False):
    assert result.stride() == stride, (result.stride(), stride)
    return check_reference(result, reference, check_probabilities=probabilities)


def timed_call(method, args):
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = method(*args)
    torch.cuda.synchronize()
    return result, (time.perf_counter() - started) * 1000


def row_call_sequence(method, backend, cases, *, verify):
    calls = []
    for tensors, reference, stride in cases:
        before = compile_counts(backend)
        actual, elapsed_ms = timed_call(method, tensors)
        after = compile_counts(backend)
        calls.append({
            "rows": tensors[0].shape[0], "width": tensors[0].shape[1],
            "input_shapes": [list(tensor.shape) for tensor in tensors],
            "output_shape": list(actual.shape), "output_stride": list(actual.stride()),
            "call_ms": elapsed_ms, "counter_deltas": {key: after[key] - value for key, value in before.items()},
        })
        if verify:
            calls[-1]["errors_vs_fp64"] = check_result(actual, reference, stride)
    return {"total_ms": sum(call["call_ms"] for call in calls), "calls": calls}


def run_sequence(fn, mode, warm_repeats, ptx_dir):
    torch._dynamo.reset()
    cases = make_cases(fn)
    if mode != "static_project5":
        for tensors, _, _ in cases:
            mark_rows(tensors)
    backend, method = compile_method(fn, mode)
    first_pass = row_call_sequence(method, backend, cases, verify=True)
    counts = compile_counts(backend)
    warm = [row_call_sequence(method, backend, cases, verify=False) for _ in range(warm_repeats)]
    assert counts == compile_counts(backend), (mode, counts, compile_counts(backend))
    result = {
        "cold_process_sequence": first_pass, "warm_in_process_sequences": warm, "counts": counts,
        "warm_sequence_median_ms": statistics.median(entry["total_ms"] for entry in warm),
    }
    if isinstance(backend, InductorBackend):
        result["fx"] = backend.graphs
    else:
        assert backend.fallback == backend.runtime_fallback == 0, backend.decisions
        assert backend.triton_calls == len(cases) * (1 + warm_repeats), backend.decisions
        if mode == "dynamic_project5":
            assert backend.generated == len(backend.sources) == 1, backend.decisions
        else:
            assert backend.generated == len(set(ROWS)), backend.decisions
        result["codegen"] = codegen_artifacts(backend, ptx_dir)
        result["source_sha256"] = {name: sha256(source.encode()).hexdigest()
                                   for name, source in backend.sources.items()}
    return result


def correctness_controls():
    results = {}
    for label, rows in (("singleton", 1), ("symbolic_width", 17)):
        torch._dynamo.reset()
        x = torch.randn((rows, 127), device="cuda") * 3
        if label == "symbolic_width":
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(x, 1)
        else:
            torch._dynamo.mark_static(x, 1)
        backend, method = compile_method(stable_softmax, "dynamic_project5")
        expected = stable_softmax(x)
        actual = method(x)
        errors = check_result(actual, torch.softmax(x.double(), dim=-1), expected.stride(), probabilities=True)
        if label == "symbolic_width":
            assert backend.fallback == 1 and backend.triton_calls == backend.runtime_fallback == 0, backend.decisions
            assert backend.decisions[0]["accepted"] is False, backend.decisions
        else:
            assert backend.triton_calls + backend.fallback + backend.runtime_fallback == 1, backend.decisions
        route = "triton" if backend.triton_calls else "fallback"
        results[label] = {"shape": list(x.shape), "route": route, "errors_vs_fp64": errors,
                          "counts": compile_counts(backend), "decisions": backend.decisions}
    return results


def check_runtime_shapes(dynamic_row, inputs):
    x, bias, scale = inputs
    rows, width = x.shape
    args_by_shape = {(None, width): x, (width,): bias, (None, 1): scale}
    layout = _StaticLayout(dynamic_row["input_shapes"], dynamic_row["iteration_shape"])

    def supported(replacements):
        tensors = tuple(replacements.get(shape, args_by_shape[shape]) for shape in layout.input_shapes)
        return _runtime_supported(tensors, layout=layout, dynamic_row_input=dynamic_row["input"])

    cases = {
        "matches_reified_shapes": (True, {}),
        "wrong_static_width": (False, {(width,): torch.empty(width + 1, device=bias.device)}),
        "mismatched_dynamic_rows": (False, {(None, 1): torch.empty((rows + 1, 1), device=scale.device)}),
        "noncontiguous_input": (False, {(None, width): torch.empty((width, rows), device=x.device).T}),
    }
    results = {}
    for name, (expected, replacements) in cases.items():
        accepted = supported(replacements)
        assert accepted == expected, (name, accepted, expected, dynamic_row)
        results[name] = accepted
    return results


def check_dynamic_tiles(ptx_dir):
    results = {}
    for fn in WIDTHS:
        torch._dynamo.reset()
        cases = make_cases(fn, TILED_CONTROL_ROWS)
        for tensors, _, _ in cases:
            mark_rows(tensors)
        backend, method = compile_method(fn, "dynamic_project5", rows_per_program=4)
        calls = row_call_sequence(method, backend, cases, verify=True)["calls"]
        counts = compile_counts(backend)
        assert counts["fx_captures"] == counts["lowered_graphs"] == counts["generated_sources"] == 1, counts
        assert counts["triton_specializations"] == 1, counts
        assert counts["compile_fallbacks"] == counts["runtime_fallbacks"] == 0, backend.decisions
        assert backend.triton_calls == len(TILED_CONTROL_ROWS), backend.decisions
        decision, = backend.decisions
        schedule = decision["schedule"]
        assert schedule["dynamic_grid"] and schedule["rows_per_program"] == 4, decision
        assert schedule["grid"] is None and schedule["block"] == triton.next_power_of_2(WIDTHS[fn]), decision
        ir = decision["value_ir"]
        result_shape = (None, WIDTHS[fn]) if fn is affine_softmax else (None,)
        assert ir["row_program"]["result_shape"] == result_shape, ir
        for call in calls:
            assert call["output_shape"] == [call["rows"], *result_shape[1:]], call
        record = {"calls": calls, "counts": counts, "codegen": codegen_artifacts(backend, ptx_dir)}
        if fn is affine_softmax:
            record["runtime_guard_accepts"] = check_runtime_shapes(ir["dynamic_row"], cases[-1][0])
        results[fn.__name__] = record
    return results


def paired_replay(fn, samples, graph_calls):
    torch._dynamo.reset()
    backends_and_methods = {mode: compile_method(fn, mode) for mode in METHODS}
    results = []
    cases = make_cases(fn)
    for index in (0, 2, 5):
        tensors, reference, stride = cases[index]
        # Marks are attached to a separate Tensor object over the same memory.
        static_tensors = tuple(tensor.detach() for tensor in tensors)
        mark_rows(tensors)
        methods = {}
        for mode, (_, method) in backends_and_methods.items():
            args = static_tensors if mode == "static_project5" else tensors

            def replay_method(*_, method=method, args=args):
                return method(*args)

            check_result(replay_method(), reference, stride)
            methods[mode] = replay_method
        timing, order = time_graphs(methods, (), samples=samples, calls=graph_calls)
        candidate = timing["dynamic_project5"]["samples_us"]
        ratios = {
            baseline: statistics.median(value / control for value, control in zip(
                candidate, timing[baseline]["samples_us"], strict=True,
            ))
            for baseline in ("static_project5", "dynamic_inductor")
        }
        results.append({"shape": list(tensors[0].shape), "latency": timing, "sample_orders": order,
                        "dynamic_project5_paired_ratios": ratios})
    return results


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def run_worker(args):
    torch._dynamo.config.recompile_limit = 64
    torch._inductor.config.triton.cudagraphs = False
    properties = torch.cuda.get_device_properties(0)
    data = {"gpu": properties.name, "gpu_uuid": str(properties.uuid), "torch": torch.__version__,
            "triton": triton.__version__, "graphs": {}}
    ptx = args.out.parent / "ptx"
    ptx.mkdir(exist_ok=True)
    if args.check_only:
        torch.manual_seed(args.seed)
        data["seed"] = args.seed
        data["controls"] = correctness_controls()
        data["graphs"] = check_dynamic_tiles(ptx)
        write_json(args.out, data)
        print("Dynamic four-row tiles and runtime guards verified", flush=True)
        return
    for fn in WIDTHS:
        torch.manual_seed(args.seed)
        if args.worker == "paired":
            result = paired_replay(fn, args.samples, args.graph_calls)
        else:
            result = run_sequence(fn, args.worker, args.warm_repeats, ptx)
        data["graphs"][fn.__name__] = result
        write_json(args.out, data)
        if args.worker != "paired":
            print(f"{args.worker} {fn.__name__} {result['counts']}", flush=True)
    if args.worker == "dynamic_project5":
        data["controls"] = correctness_controls()
        write_json(args.out, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1529)
    parser.add_argument("--warm-repeats", type=int, default=3)
    parser.add_argument("--samples", type=int, default=0, help="optional CUDA Graph samples per selected shape")
    parser.add_argument("--graph-calls", type=int, default=12)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="verify dynamic four-row tiles in one process")
    parser.add_argument("--worker", choices=(*METHODS, "paired"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warm_repeats < 1 or args.samples < 0 or args.graph_calls < 1:
        parser.error("Warm repeats and graph calls must be positive. Samples must be nonnegative.")
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.worker or args.check_only:
        run_worker(args)
        return

    order = METHODS[::-1] if args.reverse else METHODS
    if args.samples:
        order = (*order, "paired")
    report = {"seed": args.seed, "row_sequence": ROWS, "widths": {fn.__name__: width for fn, width in WIDTHS.items()},
              "method_order": order, "warm_repeats": args.warm_repeats, "graph_samples": args.samples,
              "graph_calls": args.graph_calls, "first_pass_caches": "fresh process and empty local disk caches",
              "warm_sequence_timing": "synchronized wall time with warmed in-process compiled functions",
              "results": {}}
    with TemporaryDirectory(prefix="project5-dynamic-rows-") as temporary:
        for mode in order:
            cache = Path(temporary) / mode
            result_path = args.out.with_name(f"{args.out.stem}-{mode}.json")
            env = dict(os.environ, TRITON_CACHE_DIR=str(cache / "triton"),
                       TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), CUDA_CACHE_PATH=str(cache / "cuda"),
                       TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0", TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE="0")
            command = [sys.executable, __file__, "--worker", mode, "--out", str(result_path),
                       "--seed", str(args.seed), "--warm-repeats", str(args.warm_repeats),
                       "--samples", str(args.samples), "--graph-calls", str(args.graph_calls)]
            subprocess.run(command, env=env, check=True)
            data = json.loads(result_path.read_text(encoding="utf-8"))
            if "gpu_uuid" in report:
                assert data["gpu_uuid"] == report["gpu_uuid"], data["gpu_uuid"]
            report.update({key: data[key] for key in ("gpu", "gpu_uuid", "torch", "triton")})
            report["results"][mode] = data
            write_json(args.out, report)


if __name__ == "__main__":
    main()
