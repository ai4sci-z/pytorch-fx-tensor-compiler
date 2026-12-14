"""Verify generated pointwise regions inside larger CUDA graphs."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from pointwise_partition import PointwisePartitionBackend
from test_row_program import check_reference, stable_softmax


def around_matmul(x, y):
    a = torch.relu((x + y) * 2.0)
    product = a @ y
    return torch.relu((product + x) * 0.5), product


def after_conv(x, weight):
    conv = F.conv2d(x, weight, padding=1)
    return torch.relu(conv * 0.5 + 2.0), conv


def around_mutation(x, y):
    before = torch.relu((x + y) * 2.0)
    x.add_(2.0)
    return before, torch.relu((x - y) * 0.5), x


def shared_intermediate(x, y):
    total = x + y
    return total, torch.relu(total * 2.0)


def repeated_output(x, y):
    total = x + y
    duplicate = x + y
    scaled = (total * duplicate).relu()
    return scaled, total, duplicate, total


def multi_output_with_effect(x, y):
    total = x + y
    before = (total * 2.0).relu()
    x.add_(3.0)
    return before, total, x


def multi_output_with_view(x, y):
    total = x + y
    scaled = (total * 2.0).relu()
    view = total.transpose(0, 1)
    return scaled, total, view


def uneven_outputs(x, column, row):
    narrow = x + column
    return narrow, (narrow + row).relu()


def mixed_rank_with_view(x, vector):
    narrow = vector * 2.0
    duplicate = vector * 2.0
    wide = (x + narrow + duplicate).relu()
    view = narrow.unsqueeze(0)
    return narrow, wide, duplicate, narrow, view


def outputs_without_common_domain(seed, column, row):
    shared = seed + 1.0
    return (shared + column).relu(), (shared + row) * 2.0


def strided_output_view(left, right):
    output = ((left + right) * 2.0).relu()
    return output, output.transpose(0, 1)


def sliced_region_input(base, right):
    sliced = base[:, 1:1 + 2 * right.shape[1]:2]
    output = ((sliced - right) * 2.0).relu()
    return output, output.transpose(0, 1), sliced


def broadcast(x, y):
    return torch.relu((x + y) * 2.0)


def around_broadcast_matmul(x, y, bias):
    a = torch.relu((bias + x) * 2.0)
    product = a @ y
    return torch.relu((bias + product) * 0.5), product


def around_sum(x, y):
    pre = torch.relu((x + y) * 2.0)
    return torch.relu(torch.sum(pre, dim=-1) * 0.5 + 2.0)


def matmul_row_sum(x, y, bias):
    product = x @ y
    weighted = torch.relu(product + bias)
    return torch.sum(weighted, dim=-1, keepdim=True) * 0.5 + 1.0, product


def matmul_softmax(x, y, bias):
    return stable_softmax(x @ y + bias)


def matmul_exposed_amax(x, y, bias):
    return (x @ y + bias).amax(dim=-1, keepdim=True)


def multi_row_outputs(x, y, bias):
    vector = (x @ y + bias).relu()
    row_total = vector.sum(dim=-1)
    scaled = row_total * 0.5
    duplicate = row_total * 0.5
    keepdim = vector.sum(dim=-1, keepdim=True)
    return scaled, vector, duplicate, keepdim, scaled, scaled.unsqueeze(0)


def multi_row_exposed_amax(x, y, bias):
    logits = x @ y + bias
    maximum = logits.amax(dim=-1, keepdim=True)
    return (logits - maximum).exp(), maximum


def row_sum_with_live_intermediate(x, y):
    total = torch.relu(x + y)
    return total.sum(dim=-1) * 0.5, total


def nested_grad(x):
    with torch.enable_grad():
        return torch.relu(x * 2.0 + 1.0)


def check_graph(fn, inputs, region_count, **options):
    backend = PointwisePartitionBackend(**options)
    compiled = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    reference_inputs = tuple(t.clone() for t in inputs)
    actual_inputs = tuple(t.clone() for t in inputs)
    reference = fn(*reference_inputs)
    actual = compiled(*actual_inputs)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(actual_inputs, reference_inputs, rtol=0, atol=0)
    decision, = backend.decisions
    assert len(decision["regions"]) == region_count, decision
    if region_count:
        assert all(region["kernel"] in backend.sources for region in decision["regions"]), decision
    if fn is around_mutation:
        assert actual[-1] is actual_inputs[0]
    if fn is around_broadcast_matmul:
        assert actual[0].stride() == reference[0].stride()
        for region in decision["regions"]:
            layout = region["value_ir"]["static_layout"]
            assert tuple(layout["output_shape"]) == tuple(actual[0].shape)
            assert any(len(shape) == 1 for shape in layout["input_shapes"])
    if fn is around_sum and not options.get("row_sum"):
        assert len(decision["candidates"]) == 2, decision
        assert all(candidate["decision"] == "preserve_inductor_sum_fusion"
                   for candidate in decision["candidates"]), decision
    if options.get("row_sum") and region_count:
        assert all("row_sum" in region["value_ir"] for region in decision["regions"]), decision
        output = actual[0] if isinstance(actual, tuple) else actual
        expected = reference[0] if isinstance(reference, tuple) else reference
        assert output.stride() == expected.stride()
    if fn is repeated_output:
        assert actual[1] is actual[3]
        assert actual[1].data_ptr() != actual[2].data_ptr()
        ir = decision["regions"][0]["value_ir"]
        assert len(ir["results"]) == 3 and ir["cse_eliminated"] == 1, ir
        assert len(set(ir["results"])) == 2, ir
    if fn is multi_output_with_effect:
        assert actual[-1] is actual_inputs[0]
    if fn is multi_output_with_view:
        assert actual[1].data_ptr() == actual[2].data_ptr()
        assert actual[2].stride() == reference[2].stride()
        actual[2][1, 2] = 123.0
        assert actual[1][2, 1].item() == 123.0
    if options.get("mixed_output_shapes") and fn in (uneven_outputs, mixed_rank_with_view):
        assert tuple(tensor.stride() for tensor in actual) == tuple(tensor.stride() for tensor in reference)
        if region_count:
            layout = decision["regions"][0]["value_ir"]["static_layout"]
            expected = [tuple(tensor.shape) for tensor in actual[:2]]
            if fn is mixed_rank_with_view:
                expected.insert(1, tuple(actual[2].shape))
            assert list(map(tuple, layout["result_shapes"])) == expected, layout
            assert tuple(layout["output_shape"]) == tuple(actual[1].shape), layout
            source = backend.sources[decision["regions"][0]["kernel"]]
            assert source.count("tl.store(") == len(expected)
    if fn is mixed_rank_with_view:
        narrow, wide, duplicate, repeated, view = actual
        assert repeated is narrow
        assert len({narrow.data_ptr(), wide.data_ptr(), duplicate.data_ptr()}) == 3
        assert view.data_ptr() == narrow.data_ptr()
        view[0, 2] = 123.0
        assert narrow[2].item() == 123.0
        assert duplicate[2].item() == reference[2][2].item()
    return compiled, {"decision": decision, "sources": backend.sources}


def integer_tensor(shape):
    return torch.randint(-2, 3, shape, device="cuda").float()


def check_multi_row_outputs():
    inputs = tuple(integer_tensor(shape) for shape in ((29, 64), (64, 73), (73,)))
    compiled, record = check_graph(multi_row_outputs, inputs, 1, row_program=True, multi_output=True)
    scaled, vector, duplicate, keepdim, repeated, view = compiled(*inputs)
    assert repeated is scaled
    assert len({tensor.data_ptr() for tensor in (scaled, vector, duplicate, keepdim)}) == 4
    assert view.data_ptr() == scaled.data_ptr()
    before = duplicate[2].item()
    view[0, 2] = before + 1
    assert scaled[2].item() == before + 1 and duplicate[2].item() == before

    region, = record["decision"]["regions"]
    ir = region["value_ir"]
    assert ir["static_layout"]["output_shape"] == (29, 73), ir
    assert sorted(ir["static_layout"]["result_shapes"]) == [(29,), (29,), (29, 1), (29, 73)], ir
    assert ir["cse_eliminated"] == 1 and len(set(ir["results"])) == 3, ir
    source, = record["sources"].values()
    assert source.count("tl.store(") == 4 and source.count("+ row,") == 3, source
    assert not region["adjacent_sums"], region

    backend = PointwisePartitionBackend(row_program=True, multi_output=True)
    compiled = torch.compile(multi_row_exposed_amax, backend=backend, dynamic=False, fullgraph=True)
    torch.testing.assert_close(compiled(*inputs), multi_row_exposed_amax(*inputs), rtol=2e-6, atol=3e-7)
    fallback, = backend.decisions
    assert not fallback["regions"] and not backend.sources, fallback
    return {"mixed_outputs": record, "exposed_amax": fallback}


def check_mixed_row_program(rows, inner, width, *, benchmark=False):
    torch._dynamo.reset()
    inputs = (
        torch.randn((rows, inner), device="cuda") * inner ** -0.5,
        torch.randn((inner, width), device="cuda"),
        torch.randn(width, device="cuda"),
    )
    backend = PointwisePartitionBackend(row_program=True)
    compiled = torch.compile(matmul_softmax, backend=backend, dynamic=False, fullgraph=True)
    eager, generated = matmul_softmax(*inputs), compiled(*inputs)
    torch.testing.assert_close(generated, eager, rtol=2e-5, atol=3e-7, check_stride=True)
    x, y, bias = (value.double() for value in inputs)
    reference = torch.softmax(x @ y + bias, dim=-1)

    decision, = backend.decisions
    region, = decision["regions"]
    ir = region["value_ir"]
    assert ir["row_program"]["result_shape"] == (rows, width), ir
    assert ir["static_layout"]["input_shapes"] == ((rows, width), (width,)), ir
    assert [instruction["opcode"] for instruction in ir["instructions"]] == [
        "add", "row_amax", "sub", "exp", "row_sum", "div",
    ], ir
    kernel = region["kernel"]
    assert set(backend.sources) == {kernel}, decision
    assert "triton_kernel_wrapper_mutation" in decision["lowered_fx"], decision
    record = {
        "matmul_mkn": [rows, inner, width],
        "output_stride": generated.stride(),
        "decision": decision,
        "sources": backend.sources,
        "errors_vs_fp64": {
            "eager": check_reference(eager, reference, check_probabilities=True),
            "generated": check_reference(generated, reference, check_probabilities=True),
        },
    }
    if benchmark:
        from bench_qwen_split_attention import time_graphs
        from qwen_profile import profile_decode

        native = torch.compile(matmul_softmax, backend="inductor", dynamic=False, fullgraph=True)
        record["errors_vs_fp64"]["inductor"] = check_reference(
            native(*inputs), reference, check_probabilities=True,
        )
        wider_backend = PointwisePartitionBackend(row_program=True, row_program_warps=8)
        wider = torch.compile(matmul_softmax, backend=wider_backend, dynamic=False, fullgraph=True)
        wider_output = wider(*inputs)
        torch.testing.assert_close(wider_output, eager, rtol=2e-5, atol=3e-7, check_stride=True)
        wider_decision, = wider_backend.decisions
        wider_region, = wider_decision["regions"]
        assert region["num_warps"] == 4 and wider_region["num_warps"] == 8
        assert wider_region["value_ir"] == ir and wider_backend.sources == backend.sources
        record["eight_warp_decision"] = wider_decision
        record["errors_vs_fp64"]["generated_8_warps"] = check_reference(
            wider_output, reference, check_probabilities=True,
        )
        methods = {"inductor": native, "generated": compiled, "generated_8_warps": wider}
        latency, orders = time_graphs(methods, inputs, samples=24, calls=16)
        record["latency"] = latency
        record["sample_orders"] = orders
        record["paired_median_ratio_vs_inductor"] = statistics.median(
            generated_sample / native_sample for generated_sample, native_sample in zip(
                latency["generated"]["samples_us"], latency["inductor"]["samples_us"], strict=True,
            )
        )
        wider_samples = latency["generated_8_warps"]["samples_us"]
        record["eight_warp_paired_ratios"] = {
            name: statistics.median(a / b for a, b in zip(wider_samples, latency[name]["samples_us"], strict=True))
            for name in ("generated", "inductor")
        }
        record["profiles"] = {
            name: profile_decode(lambda _: method(*inputs), steps=3) for name, method in methods.items()
        }
        for name in ("generated", "generated_8_warps"):
            generated_kernels = record["profiles"][name]["cuda_kernels"]
            assert sum(entry["count"] for entry in generated_kernels if kernel in entry["name"]) == 3, record
    return record


def benchmark_mixed_reduction():
    from bench_qwen_split_attention import time_graphs
    from qwen_profile import profile_decode

    records = []
    for rows, inner, width in ((29, 64, 73), (64, 128, 4096), (1024, 128, 1536)):
        torch._dynamo.reset()
        args = tuple(integer_tensor(shape) for shape in ((rows, inner), (inner, width), (width,)))
        fn = matmul_row_sum
        baseline = torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)
        torch.testing.assert_close(baseline(*args), fn(*args), rtol=0, atol=0)
        methods = {"inductor": baseline}
        decisions = {}
        for name, specialize in (("runtime_width", False), ("static_width", True)):
            methods[name], decisions[name] = check_graph(
                fn, args, 1, static_broadcast=True, row_sum=True, specialize_row_width=specialize,
            )
        runtime_kernel, = decisions["runtime_width"]["sources"]
        static_kernel, = decisions["static_width"]["sources"]
        assert runtime_kernel != static_kernel
        latency, orders = time_graphs(methods, args, samples=24, calls=16)
        profiles = {
            name: profile_decode(lambda _: method(*args), steps=3)
            for name, method in methods.items()
        }
        records.append({"matmul_mkn": [rows, inner, width], "latency": latency, "sample_orders": orders,
                        "profiles": profiles, "compilation": decisions})
    return records


def benchmark_multi_row_outputs():
    from bench_qwen_split_attention import time_graphs
    from qwen_profile import profile_decode

    records = []
    for rows, inner, width in ((29, 64, 73), (257, 128, 513), (1024, 128, 1536)):
        torch._dynamo.reset()
        inputs = tuple(integer_tensor(shape) for shape in ((rows, inner), (inner, width), (width,)))
        methods = {"inductor": torch.compile(multi_row_outputs, backend="inductor", dynamic=False, fullgraph=True)}
        reference = multi_row_outputs(*(value.double() for value in inputs))
        decisions = {}
        for name, enabled in (("single_output", False), ("multi_output", True)):
            methods[name], decisions[name] = check_graph(
                multi_row_outputs, inputs, int(enabled), row_program=True, multi_output=enabled,
            )
        errors = {
            name: [check_reference(value, ref) for value, ref in zip(method(*inputs), reference, strict=True)]
            for name, method in methods.items()
        }
        latency, orders = time_graphs(methods, inputs, samples=32, calls=24)
        profiles = {name: profile_decode(lambda _: method(*inputs), steps=1)
                    for name, method in methods.items()}
        kernel, = decisions["multi_output"]["sources"]
        assert sum(entry["count"] for entry in profiles["multi_output"]["cuda_kernels"]
                   if kernel in entry["name"]) == 1, profiles
        ratios = {
            name: statistics.median(a / b for a, b in zip(
                latency["multi_output"]["samples_us"], latency[name]["samples_us"], strict=True,
            ))
            for name in ("inductor", "single_output")
        }
        records.append({"matmul_mkn": [rows, inner, width], "latency": latency, "sample_orders": orders,
                        "paired_ratios": ratios, "profiles": profiles, "compilation": decisions,
                        "errors_vs_fp64": errors})
    return records


def benchmark_multi_output():
    from bench_qwen_split_attention import time_graphs
    from qwen_profile import profile_decode

    records = []
    for size in (127, 256, 1024, 2048):
        torch._dynamo.reset()
        for fn in (shared_intermediate, repeated_output):
            args = tuple(integer_tensor((size, size)) for _ in range(2))
            reference = fn(*args)
            native = torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)
            torch.testing.assert_close(native(*args), reference, rtol=0, atol=0)
            partitioned, decision = check_graph(fn, args, 1, multi_output=True)
            methods = {"eager": fn, "inductor": native, "multi_output": partitioned}
            latency, orders = time_graphs(methods, args, samples=24, calls=16)
            profiles = {
                name: profile_decode(lambda _: method(*args), steps=3)
                for name, method in methods.items()
            }
            assert profiles["multi_output"]["kernel_count"] == 3
            records.append({"graph": fn.__name__, "shape": [size, size], "latency": latency,
                            "sample_orders": orders, "profiles": profiles, "compilation": decision})
    return records


def benchmark_mixed_output_shapes():
    from bench_qwen_split_attention import time_graphs
    from qwen_profile import profile_decode

    records = []
    for rows, columns in ((17, 31), (129, 257), (1024, 1024), (64, 4093)):
        torch._dynamo.reset()
        for fn, input_shapes in (
            (uneven_outputs, ((rows, 1), (rows, 1), (1, columns))),
            (mixed_rank_with_view, ((rows, 1, columns), (columns,))),
        ):
            inputs = tuple(integer_tensor(shape) for shape in input_shapes)
            native = torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)
            torch.testing.assert_close(native(*inputs), fn(*inputs), rtol=0, atol=0)
            methods = {"eager": fn, "inductor": native}
            decisions = {}
            for name, enabled in (("partition_disabled", False), ("partition_mixed_outputs", True)):
                methods[name], decisions[name] = check_graph(
                    fn, inputs, int(enabled), static_broadcast=True, multi_output=True,
                    mixed_output_shapes=enabled,
                )
            latency, orders = time_graphs(methods, inputs, samples=24, calls=16)
            profiles = {
                name: profile_decode(lambda _: method(*inputs), steps=3)
                for name, method in methods.items()
            }
            assert profiles["partition_mixed_outputs"]["kernel_count"] == 3
            records.append({
                "graph": fn.__name__, "input_shapes": input_shapes, "latency": latency,
                "sample_orders": orders, "profiles": profiles, "compilation": decisions,
            })
    return records


def strided_partition_cases(rows, columns):
    base = integer_tensor((rows, columns * 2 + 3))
    right = integer_tensor((rows, columns * 3 + 5))[:, 2:2 + columns * 3:3]
    return (
        (strided_output_view, (base[:, 1:1 + 2 * columns:2].T, right.T), 1),
        (sliced_region_input, (base, right), 1),
    )


def check_strided_partition(fn, inputs, region_count, *, benchmark=False):
    torch._dynamo.reset()
    backend = PointwisePartitionBackend(gapped_strides=True)
    partitioned = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    native = torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)
    reference = fn(*inputs)
    actual = partitioned(*inputs)
    native_output = native(*inputs)
    torch.testing.assert_close(native_output, reference, rtol=0, atol=0)
    for value, expected in zip(actual, reference, strict=True):
        assert value.stride() == expected.stride(), (fn.__name__, value.stride(), expected.stride())
        assert value.storage_offset() == expected.storage_offset(), fn.__name__
        torch.testing.assert_close(value.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
    assert actual[1].data_ptr() == actual[0].data_ptr()
    assert all(actual[0].untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
               for value in inputs)
    if fn is sliced_region_input:
        assert actual[2].untyped_storage().data_ptr() == inputs[0].untyped_storage().data_ptr()
        assert actual[2].data_ptr() == reference[2].data_ptr()

    decision, = backend.decisions
    assert len(decision["regions"]) == region_count, decision
    if region_count:
        region, = decision["regions"]
        layout = region["value_ir"]["strided_layout"]
        region_input = reference[2] if fn is sliced_region_input else inputs[0]
        assert tuple(map(tuple, layout["input_strides"])) == (region_input.stride(), inputs[1].stride())
        assert tuple(layout["output_strides"]) == actual[0].stride()
        assert "coord" in backend.sources[region["kernel"]]

    record = {
        "graph": fn.__name__,
        "input_shapes": [list(value.shape) for value in inputs],
        "input_strides": [value.stride() for value in inputs],
        "input_storage_offsets": [value.storage_offset() for value in inputs],
        "output_strides": [value.stride() for value in actual],
        "inductor_output_strides": [value.stride() for value in native_output],
        "decision": decision,
        "sources": backend.sources,
    }
    if benchmark:
        from bench_qwen_split_attention import time_graphs
        from qwen_profile import profile_decode

        methods = {"eager": fn, "inductor": native, "partitioned": partitioned}
        record["latency"], record["sample_orders"] = time_graphs(methods, inputs, samples=24, calls=16)
        record["profiles"] = {
            name: profile_decode(lambda _: method(*inputs), steps=3)
            for name, method in methods.items()
        }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--benchmark-row-sum", action="store_true")
    parser.add_argument("--benchmark-row-program", action="store_true")
    parser.add_argument("--benchmark-multi-row-outputs", action="store_true")
    parser.add_argument("--benchmark-multi-output", action="store_true")
    parser.add_argument("--benchmark-mixed-output-shapes", action="store_true")
    parser.add_argument("--benchmark-strided-partition", action="store_true")
    args = parser.parse_args()
    benchmark_requested = (args.benchmark_row_sum or args.benchmark_row_program or args.benchmark_multi_output
                           or args.benchmark_multi_row_outputs
                           or args.benchmark_mixed_output_shapes or args.benchmark_strided_partition)
    if benchmark_requested and args.out is None:
        parser.error("benchmark options require --out")
    torch.manual_seed(889)
    torch.set_float32_matmul_precision("highest")
    torch._inductor.config.triton.cudagraphs = False
    results = {}
    with torch.inference_mode():
        inputs = (integer_tensor((256, 256)), integer_tensor((256, 256)))
        for fn, case_inputs, count in (
            (around_matmul, inputs, 2),
            (after_conv, (integer_tensor((2, 8, 24, 24)), integer_tensor((8, 8, 3, 3))), 1),
            (around_mutation, inputs, 2),
            (shared_intermediate, inputs, 0),
            (broadcast, (inputs[0], inputs[1][0]), 1),
            (around_sum, inputs, 0),
        ):
            compiled, record = check_graph(fn, case_inputs, count)
            results[fn.__name__] = record
            print(f"{fn.__name__}: {count} generated regions", flush=True)
            if args.out and fn is around_matmul:
                from bench_qwen_split_attention import time_graphs
                from qwen_profile import profile_decode

                native = torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)
                torch.testing.assert_close(native(*case_inputs), fn(*case_inputs), rtol=0, atol=0)
                methods = {"eager": fn, "inductor": native, "partitioned": compiled}
                record["latency"], record["sample_orders"] = time_graphs(
                    methods, case_inputs, samples=13, calls=16,
                )
                record["profiles"] = {
                    name: profile_decode(lambda _: method(*case_inputs), steps=3)
                    for name, method in methods.items()
                }

        odd = integer_tensor((127, 127))
        _, record = check_graph(around_broadcast_matmul, (odd, odd.clone(), odd[0].clone()),
                                2, static_broadcast=True)
        results["around_broadcast_matmul"] = record
        print("around_broadcast_matmul: 2 generated regions", flush=True)

        mixed_args = (odd, odd.clone(), odd[0].clone())
        for name, fn, case_inputs, count in (
            ("fused_row_sum", around_sum, inputs, 1),
            ("matmul_row_sum", matmul_row_sum, mixed_args, 1),
            ("row_sum_with_live_intermediate", row_sum_with_live_intermediate, inputs, 0),
        ):
            _, results[name] = check_graph(fn, case_inputs, count, static_broadcast=True, row_sum=True)
            print(f"{name}: {count} generated regions", flush=True)
        if args.benchmark_row_sum:
            results["mixed_reduction_benchmark"] = benchmark_mixed_reduction()

        results["matmul_softmax"] = check_mixed_row_program(29, 64, 73)
        print("matmul_softmax: 1 generated row-program region", flush=True)
        _, results["matmul_exposed_amax"] = check_graph(
            matmul_exposed_amax, mixed_args, 0, row_program=True,
        )
        print("matmul_exposed_amax: preserved Inductor fallback", flush=True)
        results["multi_row_outputs"] = check_multi_row_outputs()
        print("multi_row_outputs: one region and preserved aliases, exposed amax excluded", flush=True)
        if args.benchmark_multi_row_outputs:
            results["multi_row_outputs_benchmark"] = benchmark_multi_row_outputs()
        if args.benchmark_row_program:
            results["mixed_row_program_benchmark"] = [
                check_mixed_row_program(rows, inner, width, benchmark=True)
                for rows, inner, width in ((29, 64, 73), (64, 128, 4096), (1024, 128, 1536))
            ]

        for name, fn, case_inputs, count in (
            ("multi_output_shared", shared_intermediate, inputs, 1),
            ("multi_output_alias", repeated_output, inputs, 1),
            ("multi_output_effect", multi_output_with_effect, inputs, 1),
            ("multi_output_view", multi_output_with_view, inputs, 1),
            ("multi_output_uneven", uneven_outputs,
             (integer_tensor((17, 1)), integer_tensor((17, 1)), integer_tensor((1, 31))), 0),
        ):
            _, results[name] = check_graph(fn, case_inputs, count, multi_output=True, static_broadcast=True)
            print(f"{name}: {count} generated regions", flush=True)
        if args.benchmark_multi_output:
            results["multi_output_benchmark"] = benchmark_multi_output()

        for fn, shapes, count in (
            (uneven_outputs, ((17, 1), (17, 1), (1, 31)), 1),
            (mixed_rank_with_view, ((9, 1, 33), (33,)), 1),
            (outputs_without_common_domain, ((1, 1), (17, 1), (1, 31)), 0),
        ):
            case_inputs = tuple(integer_tensor(shape) for shape in shapes)
            _, results[f"mixed_shapes_{fn.__name__}"] = check_graph(
                fn, case_inputs, count, static_broadcast=True, multi_output=True,
                mixed_output_shapes=True,
            )
            print(f"mixed_shapes_{fn.__name__}: {count} generated regions", flush=True)
        if args.benchmark_mixed_output_shapes:
            results["mixed_output_shapes_benchmark"] = benchmark_mixed_output_shapes()

        for fn, case_inputs, count in strided_partition_cases(17, 31):
            results[f"strided_{fn.__name__}"] = check_strided_partition(fn, case_inputs, count)
            print(f"strided_{fn.__name__}: {count} generated regions", flush=True)
        row_major = integer_tensor((17, 31))
        column_major = integer_tensor((31, 17)).T
        results["strided_mixed_order_fallback"] = check_strided_partition(
            strided_output_view, (row_major, column_major), 0,
        )
        print("strided_mixed_order_fallback: 0 generated regions", flush=True)
        if args.benchmark_strided_partition:
            results["strided_partition_benchmark"] = [
                check_strided_partition(fn, case_inputs, count, benchmark=True)
                for rows, columns in ((17, 31), (129, 257), (1024, 1023))
                for fn, case_inputs, count in strided_partition_cases(rows, columns)
            ]

    x = torch.linspace(-1, 1, 17, device="cuda", requires_grad=True)
    backend = PointwisePartitionBackend()
    compiled = torch.compile(nested_grad, backend=backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        reference = nested_grad(x)
        actual = compiled(x)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(reference.sum(), x)[0], rtol=0, atol=0)
    decision, = backend.decisions
    assert decision["reason"] == "requires_eager_semantics" and not decision["regions"], decision
    results["nested_grad"] = decision
    print("nested_grad: eager fallback preserved gradients", flush=True)

    if args.out:
        props = torch.cuda.get_device_properties(0)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"gpu": props.name, "gpu_uuid": str(props.uuid), "torch": torch.__version__,
                   "cases": results}
        args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
