"""Check pointwise layout lowering and measure warm CUDA Graph replay."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import triton

from bench_pointwise_codegen import branched
from bench_qwen_split_attention import time_graphs
from bench_symbolic_broadcast import InductorBackend, compile_counts
from pointwise_codegen import PointwiseCodegenBackend
from qwen_profile import profile_decode


SEED = 654
LAYOUTS = {
    "contiguous_offset": (
        (0, 1),
        ((19, 37), (129, 257), (1024, 1023)),
        (4, 8, 12),
    ),
    "transpose": (
        (1, 0),
        ((17, 31), (127, 257), (1024, 1023)),
        (0, 0, 0),
    ),
    "permute_offset": (
        (0, 3, 1, 2),
        ((3, 7, 13, 5), (7, 13, 17, 31), (13, 31, 47, 59)),
        (4, 8, 12),
    ),
}
GAPPED_LAYOUTS = {
    "gapped_row_major": ((0, 1), ((19, 37), (129, 257), (1024, 1023)), (4, 8, 12)),
    "gapped_transpose": ((1, 0), ((17, 31), (127, 257), (1024, 1023)), (4, 8, 12)),
    "gapped_permute": (
        (0, 3, 1, 2),
        ((3, 7, 13, 5), (7, 13, 17, 31), (13, 31, 47, 59)),
        (4, 8, 12),
    ),
}


def dense_inputs(base_shape, permutation, offset):
    elements = math.prod(base_shape)
    return tuple(
        torch.randn(elements + offset, device="cuda", dtype=torch.float32)[offset:]
        .reshape(base_shape)
        .permute(permutation)
        for _ in range(3)
    )


def gapped_inputs(base_shape, permutation, offset):
    inputs = []
    for step, padding in ((1, 3), (2, 5), (3, 7)):
        physical_shape = (*base_shape[:-1], base_shape[-1] * step + padding)
        elements = math.prod(physical_shape)
        base = torch.randn(elements + offset, device="cuda", dtype=torch.float32)[offset:]
        sliced = base.reshape(physical_shape)[..., :base_shape[-1] * step:step]
        inputs.append(sliced.permute(permutation))
    return tuple(inputs)


def assert_eager_parity(actual, expected):
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.stride() == expected.stride(), (actual.stride(), expected.stride())
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)


def check_fallbacks(*, gapped):
    inputs_for = gapped_inputs if gapped else dense_inputs
    transpose = inputs_for((17, 31), (1, 0), 0)
    other = torch.randn((31, 17), device="cuda")
    row = torch.randn((1, 17), device="cuda")
    cases = {
        "disabled_transpose": (False, transpose),
        "mixed_permutations": (True, (other, *transpose[1:])),
        "expanded_input": (True, (row.expand(31, 17), *transpose[1:])),
        "broadcast_shape_mismatch": (True, (row, *transpose[1:])),
        "noncanonical_singleton": (True, inputs_for((1, 17, 31), (2, 1, 0), 0)),
    }
    if gapped:
        storage = torch.randn((31 * 17,), device="cuda")
        overlapping = storage.as_strided((31, 17), (1, 7))
        cases["overlapping_slice"] = (True, (overlapping, *transpose[1:]))
    else:
        slices = tuple(value[:, ::2] for value in dense_inputs((31, 34), (0, 1), 0))
        cases["gapped_slices"] = (True, slices)
    records = {}
    for name, (enabled, inputs) in cases.items():
        torch._dynamo.reset()
        options = {"gapped_strides": enabled} if gapped else {"dense_permutation": enabled}
        backend = PointwiseCodegenBackend(**options)
        compiled = torch.compile(branched, backend=backend, dynamic=not gapped, fullgraph=True)
        assert_eager_parity(compiled(*inputs), branched(*inputs))
        assert backend.triton_calls == 0, (name, backend.decisions)
        assert backend.fallback + backend.runtime_fallback == 1, (name, backend.decisions)
        records[name] = {
            "input_shapes": [tuple(value.shape) for value in inputs],
            "input_strides": [value.stride() for value in inputs],
            "counts": compile_counts(backend),
            "decisions": backend.decisions,
        }
    return records


def benchmark_layout(base_shapes, permutation, offsets, *, options, samples, graph_calls, check_only):
    torch._dynamo.reset()
    gapped = options.get("gapped_strides", False)
    backend = PointwiseCodegenBackend(**options, capture_compiled=True)
    generated = torch.compile(branched, backend=backend, dynamic=not gapped, fullgraph=True)
    inductor_backend = InductorBackend()
    inductor = torch.compile(branched, backend=inductor_backend, dynamic=not gapped, fullgraph=True)
    methods = {"eager": branched, "inductor": inductor, "generated": generated}
    inputs_for = gapped_inputs if gapped else dense_inputs
    cases = [
        inputs_for(shape, permutation, offset)
        for shape, offset in zip(base_shapes, offsets, strict=True)
    ]
    records = []
    for inputs in cases:
        before = compile_counts(backend)
        expected = branched(*inputs)
        actual = generated(*inputs)
        assert_eager_parity(actual, expected)
        assert actual.storage_offset() == expected.storage_offset() == 0
        assert all(actual.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
                   for value in inputs)
        if gapped:
            assert len({value.stride() for value in inputs}) == len(inputs)
            assert expected.stride() == torch.empty(base_shapes[len(records)]).permute(permutation).stride()
        after = compile_counts(backend)
        record = {
            "shape": tuple(expected.shape),
            "input_strides": [value.stride() for value in inputs],
            "input_storage_offsets": [value.storage_offset() for value in inputs],
            "eager_output_stride": expected.stride(),
            "generated_output_stride": actual.stride(),
            "compile_deltas": {key: after[key] - value for key, value in before.items()},
        }
        if not check_only:
            native = inductor(*inputs)
            torch.testing.assert_close(native, expected, rtol=2e-6, atol=1e-6)
            record["inductor_output_stride"] = native.stride()
            record["inductor_max_abs_error"] = (native - expected).abs().max().item()
        records.append(record)

    counts = compile_counts(backend)
    assert counts["compile_fallbacks"] == counts["runtime_fallbacks"] == 0, backend.decisions
    assert backend.triton_calls == len(cases)
    if gapped:
        assert counts["fx_captures"] == len(cases), counts
    else:
        assert counts["fx_captures"] == counts["generated_sources"] == counts["triton_specializations"] == 1, counts
    if not check_only:
        for record, inputs in zip(records, cases, strict=True):
            latency, orders = time_graphs(methods, inputs, samples=samples, calls=graph_calls)
            kernel_counts = {
                name: profile_decode(lambda _: method(*inputs), steps=3)["kernel_count_per_token"]
                for name, method in methods.items()
            }
            assert kernel_counts["generated"] == 1, kernel_counts
            record["latency"] = latency
            record["sample_orders"] = orders
            record["kernels_per_call"] = kernel_counts
            record["generated_paired_ratio"] = {
                name: statistics.median(
                    generated_time / baseline
                    for generated_time, baseline in zip(
                        latency["generated"]["samples_us"], latency[name]["samples_us"], strict=True,
                    )
                )
                for name in ("eager", "inductor")
            }
        assert counts == compile_counts(backend), backend.decisions

    return {
        "cases": records,
        "counts": counts,
        "generated_fx": backend.decisions,
        "sources": backend.sources,
        "triton_variants": list(backend.compiled_variants),
        "inductor_counts": compile_counts(inductor_backend),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--graph-calls", type=int, default=16)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--gapped", action="store_true", help="check static layouts with gaps in their input strides")
    args = parser.parse_args()
    if min(args.samples, args.graph_calls) < 1:
        parser.error("sample count and calls per CUDA Graph must be positive")
    torch.manual_seed(SEED)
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
        "check_only": args.check_only,
        "layout_policy": "gapped_strides" if args.gapped else "dense_permutation",
        "fallbacks": check_fallbacks(gapped=args.gapped),
        "layouts": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    layouts = GAPPED_LAYOUTS if args.gapped else LAYOUTS
    options = {"gapped_strides": True} if args.gapped else {"dense_permutation": True}
    for name, (permutation, shapes, offsets) in layouts.items():
        result = benchmark_layout(
            shapes, permutation, offsets, options=options,
            samples=args.samples, graph_calls=args.graph_calls, check_only=args.check_only,
        )
        report["layouts"][name] = result
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(name, result["counts"], flush=True)


if __name__ == "__main__":
    main()
