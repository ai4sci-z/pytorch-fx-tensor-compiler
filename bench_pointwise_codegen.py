"""Verify generated pointwise kernels and compare warm CUDA Graph latency."""

import argparse
import json
import time
from pathlib import Path

import torch
import triton

from bench_qwen_split_attention import time_graphs
from pointwise_codegen import PointwiseCodegenBackend
from qwen_profile import profile_decode


def affine_relu(x, y, z):
    return torch.relu((x + y) * 2.0)


def residual_product(x, y, z):
    product = torch.mul(x, y)
    return torch.sub(product, z) + x


def branched(x, y, z):
    total = x.add(y)
    left = total.relu()
    right = (total - z) * y
    return left + right


GRAPHS = (affine_relu, residual_product, branched)
SIZES = (257, 2049, 16387, 1048583, 8388617)


def inputs(size):
    return tuple(torch.randn(size, device="cuda") for _ in range(3))


def check_fallbacks():
    cases = (
        ("broadcast", affine_relu, (*inputs(257)[:1], torch.ones(1, device="cuda"), inputs(257)[2])),
        ("layout", residual_product, tuple(t.reshape(17, 7).T for t in inputs(119))),
        ("unsupported_op", lambda x, y, z: (x + y).sum(), inputs(257)),
        ("input_alias", lambda x, y, z: x, inputs(257)),
    )
    results = {}
    for label, fn, args in cases:
        backend = PointwiseCodegenBackend()
        compiled = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
        actual = compiled(*args)
        torch.testing.assert_close(actual, fn(*args), rtol=0, atol=0)
        assert backend.triton_calls == 0, (label, backend.decisions)
        if label == "input_alias":
            assert actual is args[0]
        results[label] = {
            "backend_fallbacks": backend.fallback,
            "runtime_fallbacks": backend.runtime_fallback,
            "decisions": backend.decisions,
        }
    return results


def check_fp32_boundaries():
    # Construct exact representations, including signed zero and subnormals.
    patterns = [0, -2147483648, 1, -2147483647, 0x00800000, 0x7f7fffff,
                0x7f800000, -0x00800000, 0x7fc00000, 0x3f800000, -0x40800000]
    x = torch.tensor(patterns, device="cuda", dtype=torch.int32).view(torch.float32)
    y = torch.tensor([-0.0, -0.0, 0.5, 0.5, 0.5, 2.0, 0.0, 1.0, 1.0, 2.0, -1.0],
                     device="cuda", dtype=torch.float32)
    cases = (
        ("relu", lambda x: torch.relu(x), (x,)),
        ("mul", lambda x, y: x * y, (x, y)),
        ("signed_scalar", lambda x: x + (-0.0), (x,)),
        ("add", lambda x, y: x + y, (x, y)),
        ("sub", lambda x, y: x - y, (x, y)),
    )
    delta = 2 ** -23
    fma_inputs = tuple(torch.full((17,), value, device="cuda", dtype=torch.float32)
                       for value in (1 + delta, 1 - delta, -1.0))
    cases += (("mul_add_rounding", lambda a, b, c: a * b + c, fma_inputs),)

    records = {}
    for label, fn, args in cases:
        backend = PointwiseCodegenBackend()
        compiled = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
        actual = compiled(*args)
        expected = fn(*args)
        assert backend.triton_calls == 1, (label, backend.decisions)
        nan_mask = expected.isnan()
        torch.testing.assert_close(actual.isnan(), nan_mask, msg=label)
        torch.testing.assert_close(actual.view(torch.int32)[~nan_mask],
                                   expected.view(torch.int32)[~nan_mask], rtol=0, atol=0, msg=label)
        records[label] = {"elements": expected.numel(), "nan_count": int(nan_mask.sum()),
                          "decisions": backend.decisions, "sources": backend.sources}
    return records


def dead_branch(x, y, unused):
    total = x + y
    dead_value = total * unused
    dead_value.relu()
    return total - y


def dead_result_with_mutation(x, y):
    x.add_(2.0)
    return x * y


def check_dead_computations():
    backend = PointwiseCodegenBackend()
    compiled = torch.compile(dead_branch, backend=backend, dynamic=True, fullgraph=True)
    calls = ((257, 0), (2049, 1), (8195, 3))
    for size, offset in calls:
        args = tuple(value[offset:] for value in inputs(size + offset))
        expected = dead_branch(*args)
        actual = compiled(*args)
        torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
    assert backend.triton_calls == len(calls), backend.decisions
    assert len(backend.sources) == 1, backend.decisions
    for decision in backend.decisions:
        assert "dead_value" in decision["fx"] and "call_method[target=relu]" in decision["fx"], decision
        assert decision["operations"] == ["add", "sub"] and decision["tensor_loads"] == 2, decision

    fallback = PointwiseCodegenBackend()
    compiled_mutation = torch.compile(dead_result_with_mutation, backend=fallback, fullgraph=True)
    x, y, _ = inputs(257)
    reference_x = x.clone()
    expected = dead_result_with_mutation(reference_x, y)
    actual = compiled_mutation(x, y)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x, reference_x, rtol=0, atol=0)
    assert fallback.fallback == 1 and fallback.triton_calls == 0, fallback.decisions
    return {"length_and_offset": calls, "decisions": backend.decisions, "sources": backend.sources,
            "mutation_fallback": fallback.decisions}


def repeated_expressions(x, y):
    left = x - y
    right = x - y
    reverse = y - x
    return left.relu() + right * reverse


def check_common_subexpressions():
    backend = PointwiseCodegenBackend()
    compiled = torch.compile(repeated_expressions, backend=backend, dynamic=True, fullgraph=True)
    x, y, _ = inputs(2051)
    torch.testing.assert_close(compiled(x, y).view(torch.int32),
                               repeated_expressions(x, y).view(torch.int32), rtol=0, atol=0)
    assert backend.triton_calls == 1, backend.decisions
    decision, = backend.decisions
    ir = decision["value_ir"]
    assert decision["fx"].count("target=operator.sub") == 3, decision
    assert ir["cse_eliminated"] == 1, ir
    subtraction = [inst for inst in ir["instructions"] if inst["opcode"] == "sub"]
    assert len(subtraction) == 2, ir
    assert subtraction[0]["operands"] == list(reversed(subtraction[1]["operands"])), ir
    source, = backend.sources.values()
    assert source.count(" - ") == 2, source
    return {"elements": x.numel(), "decision": decision, "sources": backend.sources}


def first_call(fn, args):
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = fn(*args)
    torch.cuda.synchronize()
    return result, (time.perf_counter() - started) * 1000


def run_graph(graph, *, samples, calls, check_only):
    backend = PointwiseCodegenBackend()
    compiled = torch.compile(graph, backend=backend, dynamic=True, fullgraph=True)
    for length in SIZES[:3]:
        args = inputs(length)
        torch.testing.assert_close(compiled(*args), graph(*args), rtol=0, atol=0)
    assert backend.generated == 1 and backend.triton_calls == 3, backend.decisions
    assert len(backend.sources) == 1, backend.sources

    checks = {"sizes": list(SIZES[:3]), "backend_compilations": backend.generated,
              "unique_generated_sources": len(backend.sources), "triton_calls": backend.triton_calls}
    sizes = ()
    if not check_only:
        sizes = SIZES[3:]
    native = torch.compile(graph, backend="inductor", dynamic=True, fullgraph=True)
    methods = {"eager": graph, "inductor": native, "generated": compiled}
    measurements = []
    for size in sizes:
        args = inputs(size)
        expected = graph(*args)
        actual, native_ms = first_call(native, args)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=3e-6)
        native_error = (actual - expected).abs().max().item()
        torch.testing.assert_close(compiled(*args), expected, rtol=0, atol=0)
        latency, order = time_graphs(methods, args, samples=samples, calls=calls)
        profiles = {name: profile_decode(lambda _: fn(*args), steps=3) for name, fn in methods.items()}
        assert profiles["generated"]["kernel_count"] == 3, profiles["generated"]
        measurements.append({
            "elements": size, "latency": latency, "sample_orders": order,
            "native_max_abs_error": native_error, "inductor_first_call_ms": native_ms,
            "kernels_per_call": {name: p["kernel_count"] / 3 for name, p in profiles.items()},
            "kernel_names": {name: [k["name"] for k in p["cuda_kernels"]] for name, p in profiles.items()},
        })
    return {"dynamic_exactness": checks, "decisions": backend.decisions, "sources": backend.sources,
            "measurements": measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=13)
    parser.add_argument("--graph-calls", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.graph_calls) < 1:
        parser.error("Sample count and calls per graph must be positive")
    torch.manual_seed(6941)
    torch._inductor.config.triton.cudagraphs = False
    props = torch.cuda.get_device_properties(0)
    results = {"gpu": props.name, "gpu_uuid": str(props.uuid), "torch": torch.__version__,
               "triton": triton.__version__, "seed": 6941,
               "samples": args.samples, "graph_calls": args.graph_calls, "graphs": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        results["fallbacks"] = check_fallbacks()
        results["fp32_boundaries"] = check_fp32_boundaries()
        results["dead_computations"] = check_dead_computations()
        results["common_subexpressions"] = check_common_subexpressions()
        for graph in GRAPHS:
            results["graphs"][graph.__name__] = run_graph(
                graph, samples=args.samples, calls=args.graph_calls, check_only=args.check_only,
            )
            args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"Verified {graph.__name__}", flush=True)


if __name__ == "__main__":
    main()
