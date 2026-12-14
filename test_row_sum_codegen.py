"""Verify generated FP32 row reductions and optionally measure warm CUDA Graphs."""

import argparse
import json
from pathlib import Path

import torch

from bench_qwen_split_attention import time_graphs
from pointwise_codegen import PointwiseCodegenBackend
from qwen_profile import profile_decode


def affine(x, bias):
    return torch.relu(x * 0.75 + bias + 3.0)


def affine_sum(x, bias):
    return affine(x, bias).sum(-1)


def residual(x, bias):
    return (x - bias) * (x + 0.25)


def residual_sum(x, bias):
    return torch.sum(residual(x, bias), dim=1, keepdim=True)


def row_epilogue(total):
    return torch.relu(2.0 - total * 0.5)


def residual_sum_epilogue(x, bias):
    return row_epilogue(residual_sum(x, bias))


def check_reduction(fn, prefix, args, *, keepdim=False, epilogue=None, benchmark=False):
    backend = PointwiseCodegenBackend(row_sum=True)
    compiled = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    expected = fn(*args)
    actual = compiled(*args)
    values = prefix(*args).double()
    reference = values.sum(-1, keepdim=keepdim)
    # Sum rounding can differ from eager. Scale the FP32 error bound by the
    # absolute row sum so cancellation does not make the check ill-conditioned.
    bound = 2e-6 * values.abs().sum(-1, keepdim=keepdim) + 1e-7
    if epilogue is not None:
        reference = epilogue(reference)
    assert actual.shape == expected.shape and actual.stride() == expected.stride()
    assert actual.dtype == expected.dtype == torch.float32
    errors = {}
    for name, result in (("eager", expected), ("generated", actual)):
        delta = (result.double() - reference).abs()
        assert bool((delta <= bound).all()), (name, args[0].shape, float(delta.max()))
        errors[name] = {"max_abs": delta.max().item(), "max_bound_fraction": (delta / bound).max().item()}
    assert backend.triton_calls == 1 and not backend.runtime_fallback, backend.decisions
    decision, = backend.decisions
    assert decision["value_ir"]["row_sum"] == {"axis": -1, "keepdim": keepdim}, decision
    opcodes = decision["operations"]
    assert opcodes[opcodes.index("row_sum") + 1:] == (["mul", "sub", "relu"] if epilogue else []), decision
    record = {"inputs": [list(arg.shape) for arg in args], "errors_vs_fp64_sum": errors,
              "max_abs_vs_eager": (actual - expected).abs().max().item(),
              "decision": decision, "sources": backend.sources}
    if benchmark:
        native = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
        torch.testing.assert_close(native(*args), expected, atol=1e-3, rtol=2e-4)
        methods = {"eager": fn, "inductor": native, "generated": compiled}
        record["latency"], record["sample_orders"] = time_graphs(methods, args, samples=24, calls=16)
        record["profiles"] = {
            name: profile_decode(lambda _: method(*args), steps=3) for name, method in methods.items()
        }
        assert record["profiles"]["generated"]["kernel_count"] == 3, record["profiles"]["generated"]
    return record


def check_fallbacks():
    cases = (
        ("wrong_dim", lambda x: (x * 2.0).sum(0), torch.rand((13, 17), device="cuda")),
        ("dtype_override", lambda x: x.sum(-1, dtype=torch.float64), torch.rand((13, 17), device="cuda")),
        ("empty", lambda x: (x * 2.0).sum(-1), torch.empty((13, 0), device="cuda")),
        ("noncontiguous", lambda x: x.sum(-1), torch.rand((13, 17), device="cuda").T),
        ("width_limit", lambda x: x.sum(-1), torch.rand((13, 4097), device="cuda")),
        ("crosses_reduction", lambda x: x.sum(-1, keepdim=True) + x, torch.rand((13, 17), device="cuda")),
        ("multiple_sums", lambda x: x.sum(-1) + (x * 0.5).sum(-1), torch.rand((13, 17), device="cuda")),
    )
    records = {}
    for name, fn, x in cases:
        backend = PointwiseCodegenBackend(row_sum=True)
        compiled = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
        torch.testing.assert_close(compiled(x), fn(x), rtol=0, atol=0)
        assert not backend.triton_calls and backend.fallback == 1, (name, backend.decisions)
        records[name] = backend.decisions[0]
    return records


def check_active_epilogue(shapes):
    records = []
    for rows, width in shapes:
        torch._dynamo.reset()
        x = torch.rand((rows, width), device="cuda").mul_(0.5).add_(0.25)
        x[1::2].add_(2.0)
        bias = torch.full((width,), 1.5, device="cuda")
        reference = residual_sum_epilogue(x, bias)
        active_rows = int(reference.count_nonzero())
        assert active_rows == (rows + 1) // 2, (rows, width, active_rows)
        record = check_reduction(residual_sum_epilogue, residual, (x, bias), keepdim=True,
                                 epilogue=row_epilogue)
        records.append({**record, "active_rows": active_rows, "zero_rows": rows - active_rows})
    return records


def check_row_offsets():
    # Together these inputs exercise row, column, and scalar broadcast offsets.
    def prefix(x, row_bias, column_bias, scalar):
        return torch.relu((x + row_bias) * column_bias + scalar)

    def reduce_rows(x, row_bias, column_bias, scalar):
        return prefix(x, row_bias, column_bias, scalar).sum(-1)

    args = tuple(torch.randn(shape, device="cuda") for shape in ((29, 73), (29, 1), (1, 73), (1, 1)))
    return check_reduction(reduce_rows, prefix, args)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(715)
    torch._inductor.config.triton.cudagraphs = False
    props = torch.cuda.get_device_properties(0)
    report = {"gpu": props.name, "gpu_uuid": str(props.uuid), "torch": torch.__version__,
              "seed": 715, "fallbacks": check_fallbacks(), "cases": {}}
    cases = (
        (affine_sum, affine, False, None),
        (residual_sum, residual, True, None),
        (residual_sum_epilogue, residual, True, row_epilogue),
    )
    shapes = ((17, 1), (31, 127), (257, 513), (1024, 1536), (64, 4096))
    for fn, prefix, keepdim, epilogue in cases:
        records = []
        for rows, width in shapes:
            torch._dynamo.reset()
            x = torch.randn((rows, width), device="cuda")
            bias = torch.randn((width,), device="cuda")
            records.append(check_reduction(fn, prefix, (x, bias), keepdim=keepdim,
                                           epilogue=epilogue, benchmark=args.benchmark))
        report["cases"][fn.__name__] = records
        print(f"{fn.__name__}: {len(records)} generated kernels match the FP64 sum reference", flush=True)
    report["active_epilogue"] = check_active_epilogue(shapes[1:])
    print("residual_sum_epilogue: positive and zero outputs verified at four row widths", flush=True)
    report["broadcast_offsets"] = check_row_offsets()
    print("row, column, and scalar broadcast offsets verified", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
