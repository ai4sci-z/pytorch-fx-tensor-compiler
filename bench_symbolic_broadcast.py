"""Compare pointwise broadcast specialization across changing CUDA shapes."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
import triton
from torch._inductor import metrics

from bench_qwen_split_attention import time_graphs
from pointwise_codegen import PointwiseCodegenBackend


SEED = 532


def affine(x, y):
    return ((x + y) * 2.0).relu()


def growing_dag(x, y, z):
    partial = x - y
    return partial.relu() + partial * z


SHAPES = {
    affine: (
        ((13, 127), (127,)),
        ((129, 257), (257,)),
        ((1024, 1023), (1023,)),
        ((17, 131), (1,)),
        ((129, 513), (1,)),
        ((1024, 1027), (1,)),
        ((13, 127), (127,)),
        ((17, 131), (1,)),
    ),
    growing_dag: (
        ((3, 1, 5, 1), (7, 1, 1), (1, 1, 1, 11)),
        ((5, 1, 59, 1), (11, 1, 1), (1, 1, 1, 67)),
        ((7, 1, 113, 1), (13, 1, 1), (1, 1, 1, 107)),
        ((5, 1, 59, 1), (11, 1, 1), (1, 1, 1, 67)),
    ),
}


class InductorBackend:
    def __init__(self):
        self.graphs = []
        self.generated_kernel_count = 0

    def __call__(self, graph, inputs):
        self.graphs.append(str(graph.graph))
        generated_before = metrics.generated_kernel_count
        compiled = torch._inductor.compile(graph, inputs)
        self.generated_kernel_count += metrics.generated_kernel_count - generated_before
        return compiled


def compile_counts(backend):
    if isinstance(backend, InductorBackend):
        return {
            "fx_captures": len(backend.graphs),
            "inductor_generated_kernels": backend.generated_kernel_count,
        }
    return {
        "fx_captures": len(backend.decisions),
        "lowered_graphs": backend.generated,
        "generated_sources": len(backend.sources),
        "triton_specializations": len(backend.compiled_variants),
        "compile_fallbacks": backend.fallback,
        "runtime_fallbacks": backend.runtime_fallback,
    }


def measure_first_pass(fn, methods, backends, cases):
    records = []
    seen = set()
    names = list(methods)
    for index, (shapes, tensors) in enumerate(zip(SHAPES[fn], cases, strict=True)):
        reference = fn(*tensors)
        reference_bits = reference.view(torch.int32)
        record = {
            "input_shapes": shapes,
            "output_shape": tuple(reference.shape),
            "output_stride": reference.stride(),
            "new_shape": shapes not in seen,
            "order": names,
            "methods": {},
        }
        for name in names:
            backend = backends[name]
            before = compile_counts(backend)
            torch.cuda.synchronize()
            start = time.perf_counter()
            actual = methods[name](*tensors)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            after = compile_counts(backend)
            deltas = {key: after[key] - value for key, value in before.items()}

            assert actual.shape == reference.shape and actual.stride() == reference.stride(), (
                name, shapes, actual.shape, actual.stride(), reference.shape, reference.stride(),
            )
            actual_bits = actual.view(torch.int32)
            if isinstance(backend, InductorBackend):
                torch.testing.assert_close(actual, reference, rtol=2e-6, atol=1e-6, msg=name)
            else:
                assert deltas["compile_fallbacks"] == deltas["runtime_fallbacks"] == 0, backend.decisions
                torch.testing.assert_close(actual_bits, reference_bits, rtol=0, atol=0, msg=name)

            record["methods"][name] = {
                "call_ms": elapsed * 1000,
                "compile_deltas": deltas,
                "bitwise_mismatches": int((actual_bits != reference_bits).count_nonzero().item()),
                "max_abs_error": (actual - reference).abs().max().item(),
            }
        records.append(record)
        seen.add(shapes)
        offset = (index + 1) % len(methods)
        names = list(methods)[offset:] + list(methods)[:offset]
    return records


def measure_warm(methods, shapes, tensors, samples, graph_calls):
    latency, orders = time_graphs(methods, tensors, samples=samples, calls=graph_calls)

    def paired_ratios(candidate, baselines):
        samples = latency[candidate]["samples_us"]
        return {
            baseline: statistics.median(
                value / control
                for value, control in zip(samples, latency[baseline]["samples_us"], strict=True)
            )
            for baseline in baselines
        }

    return {
        "input_shapes": shapes,
        "latency": latency,
        "sample_orders": orders,
        "symbolic_paired_ratio": paired_ratios("symbolic", ("static", "inductor")),
        "reciprocal_paired_ratio": paired_ratios("reciprocal", ("symbolic", "static", "inductor")),
    }


def codegen_artifacts(backend, ptx_dir):
    specializations = []
    for (name, compiled_hash), compiled in backend.compiled_variants.items():
        ptx = compiled.asm["ptx"].encode()
        ptx_hash = hashlib.sha256(ptx).hexdigest()
        path = ptx_dir / f"{name}-{ptx_hash}.ptx"
        path.write_bytes(ptx)
        specializations.append({
            "name": name,
            "triton_hash": compiled_hash,
            "ptx": str(path.relative_to(ptx_dir.parent)),
            "ptx_sha256": ptx_hash,
            "registers_per_thread": compiled.n_regs,
            "spills": compiled.n_spills,
        })
    return {
        "decisions": backend.decisions,
        "sources": backend.sources,
        "specializations": specializations,
    }


def run_graph(fn, samples, graph_calls, ptx_dir):
    torch._dynamo.reset()
    backends = {
        "static": PointwiseCodegenBackend(static_broadcast=True, capture_compiled=True),
        "symbolic": PointwiseCodegenBackend(symbolic_broadcast=True, capture_compiled=True),
        "reciprocal": PointwiseCodegenBackend(
            symbolic_broadcast=True, reciprocal_indexing=True, capture_compiled=True,
        ),
        "inductor": InductorBackend(),
    }
    methods = {
        name: torch.compile(fn, backend=backend, dynamic=name != "static", fullgraph=True)
        for name, backend in backends.items()
    }
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    cases = [
        tuple(torch.randn(shape, device="cuda", dtype=torch.float32, generator=generator) for shape in shapes)
        for shapes in SHAPES[fn]
    ]
    first_pass = measure_first_pass(fn, methods, backends, cases)
    counts = {name: compile_counts(backend) for name, backend in backends.items()}
    graph_inputs = {}
    for shapes, tensors in zip(SHAPES[fn], cases, strict=True):
        graph_inputs.setdefault(shapes, tensors)
    warm = [
        measure_warm(methods, shapes, tensors, samples, graph_calls)
        for shapes, tensors in graph_inputs.items()
    ]
    assert all(counts[name] == compile_counts(backend) for name, backend in backends.items()), counts
    return {
        "first_pass_calls": first_pass,
        "first_pass_total_ms": {
            name: sum(record["methods"][name]["call_ms"] for record in first_pass)
            for name in methods
        },
        "counts": counts,
        "warm": warm,
        "inductor_fx": backends["inductor"].graphs,
        "codegen": {
            name: codegen_artifacts(backends[name], ptx_dir)
            for name in ("static", "symbolic", "reciprocal")
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--graph-calls", type=int, default=8)
    args = parser.parse_args()
    if min(args.samples, args.graph_calls) < 1:
        parser.error("sample count and calls per CUDA Graph must be positive")
    torch._dynamo.config.recompile_limit = 64
    torch._inductor.config.triton.cudagraphs = False
    props = torch.cuda.get_device_properties(0)
    report = {
        "gpu": props.name,
        "gpu_uuid": str(props.uuid),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "seed": SEED,
        "samples": args.samples,
        "graph_calls": args.graph_calls,
        "first_pass_timing": "synchronized per-call wall time with process environment caches",
        "inductor_kernel_counter": "torch._inductor.metrics.generated_kernel_count",
        "graphs": {},
    }
    ptx_dir = args.out.parent / "ptx"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    for fn in SHAPES:
        result = run_graph(fn, args.samples, args.graph_calls, ptx_dir)
        report["graphs"][fn.__name__] = result
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(fn.__name__, result["counts"], flush=True)


if __name__ == "__main__":
    main()
