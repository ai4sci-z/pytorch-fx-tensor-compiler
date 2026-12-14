"""Verify static and symbolic broadcast indexing through torch.compile."""

import argparse
import json
from pathlib import Path

import torch

from pointwise_codegen import PointwiseCodegenBackend


def affine(x, y):
    return torch.relu((x + y) * 2.0)


def growing_dag(x, y, z):
    partial = x - y
    return partial.relu() + partial * z


def bitwise_check(actual, expected):
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)


def random_args(shapes):
    return tuple(torch.randn(shape, device="cuda", dtype=torch.float32) for shape in shapes)


def run_case(fn, shapes_per_call):
    backend = PointwiseCodegenBackend(static_broadcast=True)
    compiled = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    dimensions = []
    for shapes in shapes_per_call:
        args = random_args(shapes)
        expected = fn(*args)
        bitwise_check(compiled(*args), expected)
        dimensions.append({"inputs": shapes, "output": list(expected.shape), "strides": expected.stride()})
    assert backend.triton_calls == len(shapes_per_call), backend.decisions
    assert len(backend.decisions) == len(set(shapes_per_call)), backend.decisions
    return {"shapes": dimensions, "decisions": backend.decisions, "sources": backend.sources}


def check_symbolic(fn, groups, *, reciprocal=False):
    torch._dynamo.reset()
    backend = PointwiseCodegenBackend(symbolic_broadcast=True, reciprocal_indexing=reciprocal,
                                      capture_compiled=True)
    compiled = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
    calls = []
    for groups_seen, shapes_per_call in enumerate(groups, 1):
        for shapes in shapes_per_call:
            inputs = random_args(shapes)
            expected = fn(*inputs)
            bitwise_check(compiled(*inputs), expected)
            calls.append({"inputs": shapes, "output": list(expected.shape)})
            assert len(backend.decisions) == groups_seen, backend.decisions
            assert len(backend.sources) == len(backend.compiled_variants) == groups_seen
    assert backend.triton_calls == len(calls)
    assert backend.fallback == backend.runtime_fallback == 0
    if reciprocal:
        assert any("tl.umulhi" in source for source in backend.sources.values())
    return {"shapes": calls, "decisions": backend.decisions, "sources": backend.sources,
            "triton_variants": list(backend.compiled_variants)}


def check_symbolic_fallback():
    torch._dynamo.reset()
    backend = PointwiseCodegenBackend(symbolic_broadcast=True)
    compiled = torch.compile(affine, backend=backend, dynamic=True, fullgraph=True)
    cases = {
        "empty": random_args(((0, 37), (37,))),
        "transposed": (random_args(((37, 11),))[0].T, random_args(((37,),))[0]),
        "noncanonical_stride": (
            torch.randn((37,), device="cuda").as_strided((1, 37), (50, 1)),
            random_args(((37,),))[0],
        ),
    }
    for inputs in cases.values():
        bitwise_check(compiled(*inputs), affine(*inputs))
    assert backend.triton_calls == 0
    assert backend.fallback + backend.runtime_fallback == len(cases)
    return {"cases": list(cases), "compile_fallback": backend.fallback,
            "runtime_fallback": backend.runtime_fallback, "decisions": backend.decisions}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(531)
    alternating_axes = (
        (((2, 1, 5, 1), (1, 3, 1, 7)),
         ((4, 1, 17, 1), (1, 11, 1, 19)),
         ((7, 1, 13, 1), (1, 5, 1, 1023)),
         ((3, 1, 16, 1), (1, 8, 1, 32))),
    )
    data = {
        "affine": run_case(affine, (((11, 37), (37,)), ((11, 37), (37,)), ((7, 71), (1,)))),
        "growing_dag": run_case(growing_dag, (((3, 1, 5, 1), (7, 1, 1), (1, 1, 1, 11)),)),
        "symbolic_affine": check_symbolic(affine, (
            (((13, 127), (127,)), ((65, 139), (139,)), ((256, 513), (513,))),
            (((7, 17), (1,)), ((9, 21), (1,))),
        )),
        "symbolic_rank4": check_symbolic(growing_dag, (
            (((3, 1, 5, 1), (7, 1, 1), (1, 1, 1, 11)),
             ((2, 1, 11, 1), (13, 1, 1), (1, 1, 1, 17)),
             ((4, 1, 6, 1), (8, 1, 1), (1, 1, 1, 13))),
        )),
        "symbolic_alternating_axes": check_symbolic(affine, alternating_axes),
        "reciprocal_alternating_axes": check_symbolic(affine, alternating_axes, reciprocal=True),
        "symbolic_fallback": check_symbolic_fallback(),
    }

    backend = PointwiseCodegenBackend(static_broadcast=True)
    compiled = torch.compile(affine, backend=backend, dynamic=False, fullgraph=True)
    x = torch.full((3, 77), -0.0, device="cuda")
    y = torch.full((1,), -0.0, device="cuda")
    bitwise_check(compiled(x, y), affine(x, y))
    assert backend.triton_calls == 1, backend.decisions
    data["signed_zero"] = backend.decisions

    fallback = PointwiseCodegenBackend(static_broadcast=True)
    compiled = torch.compile(affine, backend=fallback, dynamic=False, fullgraph=True)
    x = torch.randn((37, 11), device="cuda").T
    y, = random_args(((37,),))
    bitwise_check(compiled(x, y), affine(x, y))
    assert fallback.fallback == 1 and fallback.triton_calls == 0, fallback.decisions
    data["noncontiguous_fallback"] = fallback.decisions

    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}: static and symbolic broadcast, shape changes, and fallback verified", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"gpu": props.name, "gpu_uuid": str(props.uuid), "cases": data},
                                       indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
