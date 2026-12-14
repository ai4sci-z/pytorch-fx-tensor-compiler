"""Verify staged FP32 row programs and optionally benchmark their generated kernels."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from bench_pointwise_schedule import kernel_record
from bench_qwen_split_attention import time_graphs
from pointwise_codegen import PointwiseCodegenBackend
from pointwise_partition import PointwisePartitionBackend
from qwen_profile import profile_decode


def stable_softmax(x):
    shifted = x - torch.amax(x, dim=-1, keepdim=True)
    numerator = torch.exp(shifted)
    return numerator / numerator.sum(dim=-1, keepdim=True)


def affine_softmax(x, column_bias, row_scale):
    probabilities = stable_softmax(x * 0.5 + column_bias)
    return probabilities * row_scale + 0.125


def centered_square_sum(x):
    centered = x - x.sum(-1, keepdim=True) * 0.125
    return (centered * centered).sum(-1)


def maximum_exponential(x):
    return x.amax(dim=1).exp()


def check_reference(actual, reference, *, check_probabilities=False):
    assert actual.shape == reference.shape, (actual.shape, reference.shape)
    assert actual.dtype == torch.float32
    assert torch.equal(actual.isnan(), reference.isnan()), "NaN locations differ"
    assert torch.equal(actual.isposinf(), reference.isposinf()), "+inf locations differ"
    assert torch.equal(actual.isneginf(), reference.isneginf()), "-inf locations differ"
    finite = reference.isfinite()
    finite_actual = actual[finite].double()
    finite_reference = reference[finite].double()
    torch.testing.assert_close(finite_actual, finite_reference, atol=3e-7, rtol=2e-5)
    record = {"finite_elements": finite_reference.numel(), "nan_elements": int(reference.isnan().sum())}
    if finite_reference.numel():
        record["max_abs_error"] = (finite_actual - finite_reference).abs().max().item()
    if check_probabilities:
        valid_rows = finite.all(dim=-1)
        probabilities = actual[valid_rows].double()
        assert bool((probabilities >= 0).all())
        row_error = (probabilities.sum(-1) - 1).abs().max().item()
        assert row_error <= 2e-6, row_error
        record["max_probability_mass_error"] = row_error
    return record


def check_program(fn, args, reference, reduction_count, *, probabilities=False, ptx_dir=None,
                  samples=24, graph_calls=16):
    torch._dynamo.reset()
    backend = PointwiseCodegenBackend(row_program=True, capture_compiled=ptx_dir is not None)
    compiled = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    eager = fn(*args)
    generated = compiled(*args)
    assert generated.stride() == eager.stride(), (generated.stride(), eager.stride())
    assert backend.generated == backend.triton_calls == 1, backend.decisions
    assert not backend.fallback and not backend.runtime_fallback, backend.decisions
    decision, = backend.decisions
    assert decision["accepted"], decision
    operations = decision["operations"]
    assert sum(op in ("row_sum", "row_amax") for op in operations) == reduction_count, decision
    if probabilities:
        order = [operations.index(op) for op in ("row_amax", "exp", "row_sum", "div")]
        assert order == sorted(order), decision
    record = {
        "input_shapes": [list(arg.shape) for arg in args],
        "output_shape": list(eager.shape),
        "output_stride": list(eager.stride()),
        "decision": decision,
        "sources": backend.sources,
        "errors_vs_fp64": {
            "eager": check_reference(eager, reference, check_probabilities=probabilities),
            "generated": check_reference(generated, reference, check_probabilities=probabilities),
        },
    }
    if ptx_dir is not None:
        native = torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)
        methods = {"inductor": native, "generated": compiled, "eager": fn}
        if probabilities:
            methods["eager_fused_softmax"] = lambda x: torch.softmax(x, dim=-1)
        for name, method in methods.items():
            if name not in record["errors_vs_fp64"]:
                record["errors_vs_fp64"][name] = check_reference(
                    method(*args), reference, check_probabilities=probabilities,
                )
        latency, orders = time_graphs(methods, args, samples=samples, calls=graph_calls)
        record["latency"] = latency
        record["sample_orders"] = orders
        generated_us = latency["generated"]["samples_us"]
        record["paired_median_ratio_vs_baseline"] = {
            name: statistics.median(generated_sample / baseline_sample for generated_sample, baseline_sample in zip(
                generated_us, measurement["samples_us"], strict=True,
            ))
            for name, measurement in latency.items() if name != "generated"
        }
        record["profiles"] = {
            name: profile_decode(lambda _: method(*args), steps=3) for name, method in methods.items()
        }
        assert record["profiles"]["generated"]["kernel_count"] == 3
        record["kernel"] = kernel_record(backend, backend.schedule, ptx_dir)
    return record


def nonfinite_row_input():
    x = torch.full((7, 33), -float("inf"), device="cuda")
    x[0, :3] = torch.tensor([-2.0, -1.0, -3.0], device="cuda")
    x[1] = 0
    x[1, -1] = float("nan")
    x[2, 4] = float("inf")
    x[4, 3] = 10000
    x[4, 31] = -10000
    x[5] = -10000
    x[5, -1] = -9999
    x[6, 2] = -0.0
    x[6, 16] = 0.0
    return x


def check_nonfinite():
    x = nonfinite_row_input()
    reference = torch.softmax(x.double(), dim=-1)
    assert reference.isnan().all(dim=-1).tolist() == [False, True, True, True, False, False, False]
    records = {"stable_softmax": check_program(stable_softmax, (x,), reference, 2, probabilities=True)}
    # The probability sum can propagate a NaN even if max ignored it.
    # Exponentiate the maximum itself and include a negative row to catch tail padding.
    maximums = torch.tensor([-1.0, float("nan"), float("inf"), -float("inf"),
                             10000.0, -9999.0, 0.0], dtype=torch.double, device="cuda")
    records["maximum_exponential"] = check_program(maximum_exponential, (x,), maximums.exp(), 1)
    return records


def check_fallbacks():
    x = torch.randn((13, 17), device="cuda")
    square = torch.randn((13, 13), device="cuda")
    other_width = torch.randn((13, 19), device="cuda")
    zeros = torch.tensor([[0.0, -0.0], [-0.0, 0.0]], device="cuda")
    cases = {
        "noncontiguous": (stable_softmax, (x.T,)),
        "width_limit": (stable_softmax, (torch.ones((4, 4097), device="cuda"),)),
        "wrong_axis": (lambda value: value.amax(dim=0, keepdim=True) - value, (x,)),
        "empty_axis": (lambda value: (value * 2.0).sum(-1), (x[:, :0].contiguous(),)),
        "rank_3": (stable_softmax, (x.unsqueeze(0),)),
        "unsupported_op": (lambda value: stable_softmax(value).sigmoid(), (x,)),
        "cross_row_broadcast": (lambda value: value + value.sum(-1), (square,)),
        "distinct_domains": (lambda left, right: left.sum(-1) + right.sum(-1), (x, other_width)),
        "scalar_divisor": (lambda value: value.sum(-1) / 3.0,
                           (torch.full((13, 1), 0.39610251784324646, device="cuda"),)),
        "signed_zero_amax": (lambda value: value.amax(-1), (zeros,)),
        "signed_zero_amax_division": (lambda value: 1.0 / value.amax(-1), (zeros,)),
    }
    records = {}
    for name, (fn, args) in cases.items():
        backend = PointwiseCodegenBackend(row_program=True)
        compiled = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
        actual, expected = compiled(*args), fn(*args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(actual.signbit(), expected.signbit()), name
        assert not backend.triton_calls and backend.fallback == 1, (name, backend.decisions)
        records[name], = backend.decisions
    return records


def check_softmax_ir(ir, source, shape):
    assert [instruction["opcode"] for instruction in ir["instructions"]] == [
        "row_amax", "sub", "exp", "row_sum", "div",
    ], ir
    assert ir["row_program"] == {"axis": -1, "result_shape": tuple(shape)}, ir
    assert ir["static_layout"]["input_shapes"] == (tuple(shape),), ir
    for operation in ("tl.reduce(", "libdevice.exp(", "tl.sum(", "tl.div_rn(", "tl.store("):
        assert source.count(operation) == 1, source


def check_builtin_softmax():
    x = nonfinite_row_input()
    reference = torch.softmax(x.double(), dim=-1)
    forms = {
        "torch_softmax": lambda value: torch.softmax(value, -1),
        "tensor_softmax": lambda value: value.softmax(dim=1, dtype=None),
        "functional_softmax": lambda value: F.softmax(input=value, dim=-1, dtype=torch.float32),
    }
    records = {}
    for name, fn in forms.items():
        record = check_program(fn, (x,), reference, 2, probabilities=True)
        decision = record["decision"]
        source, = record["sources"].values()
        check_softmax_ir(decision["value_ir"], source, x.shape)
        records[name] = record

    for name, fn in {
        "wrong_axis": lambda value: torch.softmax(value, dim=0),
        "higher_precision_dtype": lambda value: F.softmax(value, dim=-1, dtype=torch.float64),
    }.items():
        inputs = torch.randn((13, 17), device="cuda")
        eager = fn(inputs)
        direct = PointwiseCodegenBackend(row_program=True)
        mixed = PointwisePartitionBackend(row_program=True)
        for backend in (direct, mixed):
            torch._dynamo.reset()
            compiled = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
            rtol, atol = (1e-12, 1e-14) if eager.dtype == torch.float64 else (2e-5, 3e-7)
            torch.testing.assert_close(compiled(inputs), eager, rtol=rtol, atol=atol, check_stride=True)
            assert not backend.sources, backend.decisions
        direct_decision, = direct.decisions
        mixed_decision, = mixed.decisions
        assert direct.fallback == 1 and not direct_decision["accepted"], direct_decision
        assert not mixed_decision["regions"], mixed_decision
        records[name] = {"direct": direct_decision, "mixed": mixed_decision}
    return records


def check_mixed_builtin_softmax():
    def matmul_softmax(left, right):
        return F.softmax(left @ right, dim=1)

    rows, inner, width = 29, 64, 73
    left = torch.randint(-2, 3, (rows, inner), device="cuda").float() * 0.125
    right = torch.randint(-2, 3, (inner, width), device="cuda").float()
    torch._dynamo.reset()
    backend = PointwisePartitionBackend(row_program=True)
    compiled = torch.compile(matmul_softmax, backend=backend, dynamic=False, fullgraph=True)
    eager, generated = matmul_softmax(left, right), compiled(left, right)
    torch.testing.assert_close(generated, eager, rtol=2e-5, atol=3e-7, check_stride=True)
    reference = torch.softmax(left.double() @ right.double(), dim=-1)
    decision, = backend.decisions
    region, = decision["regions"]
    kernel = region["kernel"]
    assert set(backend.sources) == {kernel}, decision
    assert "triton_kernel_wrapper_mutation" in decision["lowered_fx"], decision
    assert "matmul" in decision["lowered_fx"], decision
    check_softmax_ir(region["value_ir"], backend.sources[kernel], (rows, width))
    return {
        "matmul_mkn": [rows, inner, width],
        "output_stride": generated.stride(),
        "decision": decision,
        "sources": backend.sources,
        "errors_vs_fp64": {
            "eager": check_reference(eager, reference, check_probabilities=True),
            "generated": check_reference(generated, reference, check_probabilities=True),
        },
    }


def check_softmax_cse():
    def repeated(value):
        plain = torch.softmax(value, -1)
        method = value.softmax(dim=1)
        functional = F.softmax(value, dim=-1, dtype=torch.float32)
        return plain + method * functional

    def distinct(left, right):
        return torch.softmax(left, -1) + right.softmax(dim=1)

    x = nonfinite_row_input()
    reference = torch.softmax(x.double(), dim=-1)
    record = check_program(repeated, (x,), reference + reference.square(), 2)
    decision = record["decision"]
    ir = decision["value_ir"]
    assert ir["cse_eliminated"] == 2, ir
    assert decision["operations"] == ["row_amax", "sub", "exp", "row_sum", "div", "mul", "add"], ir
    source, = record["sources"].values()
    assert source.count("tl.reduce(") == source.count("tl.sum(") == 1, source

    y = torch.randn_like(x)
    control = check_program(distinct, (x, y), reference + torch.softmax(y.double(), dim=-1), 4)
    assert control["decision"]["value_ir"]["cse_eliminated"] == 0
    return {"same_input": record, "distinct_inputs": control}


def check_reduction_cse():
    def repeated(value):
        total = value.sum(-1, keepdim=True)
        total_fn = torch.sum(value, dim=1, keepdim=True)
        total_method = value.sum(dim=1, keepdim=True)
        maximum = value.amax(-1, keepdim=True)
        maximum_fn = torch.amax(value, dim=1, keepdim=True)
        maximum_method = value.amax(dim=1, keepdim=True)
        return ((total + total_fn + total_method) * 0.125 + maximum.exp()
                + (value - maximum_fn).exp() + (maximum_method - value).exp())

    def distinct(left, right):
        return left.sum(-1) - torch.sum(right, dim=1)

    def exposed(value):
        return value.amax(-1) + torch.amax(value, dim=1)

    x, y = (torch.randint(-2, 3, (7, 33), device="cuda").float() for _ in range(2))
    record = check_program(repeated, (x,), repeated(x.double()), 2)
    decision = record["decision"]
    assert decision["value_ir"]["cse_eliminated"] == 4, decision
    assert decision["operations"].count("row_sum") == decision["operations"].count("row_amax") == 1, decision
    source, = record["sources"].values()
    assert source.count("tl.sum(") == source.count("tl.reduce(") == 1, source

    control = check_program(distinct, (x, y), distinct(x.double(), y.double()), 2)
    assert control["decision"]["value_ir"]["cse_eliminated"] == 0, control
    assert control["decision"]["operations"].count("row_sum") == 2, control

    zeros = torch.tensor([[0.0, -0.0], [-0.0, 0.0]], device="cuda")
    backend = PointwiseCodegenBackend(row_program=True)
    compiled = torch.compile(exposed, backend=backend, dynamic=False, fullgraph=True)
    torch.testing.assert_close(compiled(zeros).view(torch.int32), exposed(zeros).view(torch.int32), rtol=0, atol=0)
    assert backend.fallback == 1 and not backend.triton_calls, backend.decisions
    fallback, = backend.decisions
    assert "row amax must reach exp" in fallback["reason"], fallback
    return {"same_input": record, "distinct_inputs": control, "exposed_amax": fallback}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--seed", type=int, default=3289)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--graph-calls", type=int, default=16)
    args = parser.parse_args()
    if min(args.samples, args.graph_calls) < 1 or (args.benchmark and args.out is None):
        parser.error("Benchmarks need --out and positive sample and graph call counts")
    ptx_dir = None
    if args.benchmark:
        ptx_dir = args.out.parent / "ptx"
        ptx_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch._inductor.config.triton.cudagraphs = False
    properties = torch.cuda.get_device_properties(0)
    report = {
        "gpu": properties.name, "gpu_uuid": str(properties.uuid), "torch": torch.__version__,
        "triton": triton.__version__, "seed": args.seed, "samples": args.samples, "graph_calls": args.graph_calls,
        "fallbacks": check_fallbacks(), "nonfinite": check_nonfinite(), "cases": {},
    }
    shapes = ((17, 1), (31, 127), (257, 513), (1024, 1536), (64, 4096))
    for rows, width in shapes:
        x = torch.randn((rows, width), device="cuda") * 3
        column_bias = torch.randn((width,), device="cuda")
        row_scale = torch.rand((rows, 1), device="cuda") + 0.5
        logits = (x * 0.5 + column_bias).double()
        cases = (
            (stable_softmax, (x,), torch.softmax(x.double(), dim=-1)),
            (affine_softmax, (x, column_bias, row_scale), torch.softmax(logits, dim=-1) * row_scale + 0.125),
        )
        for fn, inputs, reference in cases:
            record = check_program(fn, inputs, reference, 2, probabilities=fn is stable_softmax,
                                   ptx_dir=ptx_dir, samples=args.samples, graph_calls=args.graph_calls)
            report["cases"].setdefault(fn.__name__, []).append(record)
            print(f"{fn.__name__} {rows}x{width}: verified", flush=True)
    for rows, width in ((31, 8), (257, 33)):
        x = torch.randn((rows, width), device="cuda")
        record = check_program(centered_square_sum, (x,), centered_square_sum(x.double()), 2)
        report["cases"].setdefault("centered_square_sum", []).append(record)
    report["builtin_softmax"] = check_builtin_softmax()
    report["builtin_softmax"]["matmul_softmax"] = check_mixed_builtin_softmax()
    report["softmax_cse"] = check_softmax_cse()
    report["reduction_cse"] = check_reduction_cse()
    print("Built-in softmax decomposition, mixed partitioning, and fallback guards verified", flush=True)
    print("Dependent sum reductions, non-finite results, and fallback guards verified", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
