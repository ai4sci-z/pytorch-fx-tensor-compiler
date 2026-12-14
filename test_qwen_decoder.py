"""Compare the actual first Qwen2.5 decoder layer on one L40."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.cache_utils import StaticCache
from triton.testing import do_bench_cudagraph

from qwen_mlp_block import MODEL, REV
from qwen_gemv import qwen_gemv
from qwen_norm_backend import QwenNormBackend
from qwen_projection_backend import QwenProjectionBackend, _read_only, _safe_projection_uses, _storage_signature


PREFILL = [(1, 128), (1, 512), (1, 1024)]
DECODE = [(1, 128), (8, 512), (32, 2048)]
CASES = [(phase, *shape) for phase, shapes in (("prefill", PREFILL), ("decode", DECODE))
         for shape in shapes]


def error(candidate, reference):
    difference = candidate.float() - reference.float()
    magnitude = reference.float().square().mean().sqrt().item()
    rmse = difference.square().mean().sqrt().item()
    return {"max_abs": difference.abs().max().item(), "rmse": rmse,
            "normalized_rmse": rmse / max(magnitude, 1e-12)}


def layer_inputs(model, phase, batch, length):
    device = torch.device("cuda")
    count = length + (phase == "decode")
    generator = torch.Generator(device=device).manual_seed(841 + batch + length)
    ids = torch.randint(model.config.vocab_size, (batch, count), device=device, generator=generator)
    positions = torch.arange(count, device=device).unsqueeze(0)
    hidden = model.model.embed_tokens(ids)
    if phase == "prefill":
        return hidden, positions, model.model.rotary_emb(hidden, positions), None

    cache = StaticCache(config=model.config, max_cache_len=count)
    prefill = hidden[:, :length].contiguous()
    row = torch.arange(length, device=device)[:, None]
    col = torch.arange(count, device=device)[None, :]
    mask = (col <= row)[None, None, :, :]
    model.model.layers[0](
        prefill, attention_mask=mask, position_ids=positions[:, :length],
        past_key_values=cache, position_embeddings=model.model.rotary_emb(prefill, positions[:, :length]),
    )
    cache_layer = cache.layers[0]
    assert cache_layer.cumulative_length.item() == length
    assert cache_layer.keys.shape[-2] == count
    step = hidden[:, -1:].contiguous()
    step_position = positions[:, -1:].contiguous()
    return step, step_position, model.model.rotary_emb(step, step_position), cache


def measure_case(model, phase, batch, length, repeats):
    torch._dynamo.reset()
    layer = model.model.layers[0]
    hidden, positions, embeddings, cache = layer_inputs(model, phase, batch, length)
    kwargs = {"position_ids": positions, "position_embeddings": embeddings}
    if cache is not None:
        kwargs["past_key_values"] = cache
    backend = QwenNormBackend()
    calls = {
        "eager": layer,
        "inductor": torch.compile(layer, backend="inductor", fullgraph=True, dynamic=False),
        "mini": torch.compile(layer, backend=backend, fullgraph=True, dynamic=False),
    }

    def run(name):
        # All timed paths replay the same history and append to the same valid slot.
        if cache is not None:
            cache.layers[0].cumulative_length.fill_(length)
        return calls[name](hidden, **kwargs)

    reference = run("eager")
    errors = {}
    cache_errors = {}
    if cache is not None:
        cache_layer = cache.layers[0]
        reference_kv = [t[..., -1, :].clone() for t in (cache_layer.keys, cache_layer.values)]
    for name in ("inductor", "mini"):
        output = run(name)
        assert bool(torch.isfinite(output).all()), name
        errors[name] = error(output, reference)
        assert errors[name]["normalized_rmse"] <= 0.025, (name, errors[name])
        if cache is not None:
            assert cache_layer.cumulative_length.item() == length + 1
            actual_kv = [t[..., -1, :] for t in (cache_layer.keys, cache_layer.values)]
            cache_errors[name] = [error(out, ref) for out, ref in zip(actual_kv, reference_kv)]
            assert all(item["normalized_rmse"] <= 0.025 for item in cache_errors[name]), (name, cache_errors)
    assert backend.rewrites_per_graph == [2], backend.rewrites_per_graph
    samples = {name: [] for name in calls}
    rng = random.Random(721 + batch + length)
    for _ in range(repeats):
        order = list(calls)
        rng.shuffle(order)
        for mode in order:
            samples[mode].append(do_bench_cudagraph(lambda: run(mode), rep=45))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    assert all(math.isfinite(value) and value > 0 for value in medians.values())
    return {"phase": phase, "batch": batch, "length": length, "median_ms": medians,
            "samples_ms": samples, "speedup_over_inductor": medians["inductor"] / medians["mini"],
            "normalized_output_errors": errors, "new_kv_errors": cache_errors,
            "rewrites_per_graph": backend.rewrites_per_graph}


def check_projection_guards():
    decoder = torch.nn.Module()
    decoder.self_attn = torch.nn.Module()
    decoder.mlp = torch.nn.Module()
    for name in ("q_proj", "k_proj", "v_proj"):
        setattr(decoder.self_attn, name, torch.nn.Linear(4, 4, bias=True))
    for name in ("gate_proj", "up_proj"):
        setattr(decoder.mlp, name, torch.nn.Linear(4, 4, bias=False))
    decoder.requires_grad_(False)
    attention = decoder.self_attn
    weight = attention.q_proj.weight
    param_id = id(weight)
    version = weight._version
    original = _storage_signature(weight)
    weight.data = torch.randn_like(weight)
    assert weight._version == version
    assert _storage_signature(weight) != original

    backend = QwenProjectionBackend(decoder)
    state = {name: param.clone() for name, param in decoder.state_dict().items()}
    first_group = backend.groups[0]
    second_group = backend.groups[1]

    def fail_second_pack(group):
        if group is second_group:
            raise torch.OutOfMemoryError("test allocation failure")
        weights = torch.cat([layer.weight for layer in group.layers], dim=0)
        biases = torch.cat([layer.bias for layer in group.layers], dim=0)
        return weights, biases

    with patch("qwen_projection_backend._pack", side_effect=fail_second_pack):
        try:
            backend.prepare_shared_storage()
        except torch.OutOfMemoryError:
            pass
        else:
            raise AssertionError("Expected simulated allocation failure")
    first_allocation = backend.shared_storage[0][0][0]
    assert list(backend.shared_storage) == [0]
    backend.prepare_shared_storage()
    assert backend.shared_storage[0][0][0] is first_allocation
    assert all(torch.equal(state[name], value) for name, value in decoder.state_dict().items())
    assert id(attention.q_proj.weight) == param_id
    assert weight.untyped_storage() is first_allocation.untyped_storage()
    with torch.no_grad():
        weight.zero_()
    assert torch.count_nonzero(first_allocation[:4]).item() == 0
    assert tuple(map(_storage_signature, first_group.parameters)) == backend.shared_storage[0][1]

    # A slice of a larger storage can alias an unrelated tensor at another offset.
    attention.q_proj.weight = torch.nn.Parameter(torch.rand(5, 4)[1:], requires_grad=False)
    new_backend = QwenProjectionBackend(decoder, gate_up=False)
    try:
        new_backend.prepare_shared_storage()
    except ValueError as error:
        assert "independent allocations" in str(error)
    else:
        raise AssertionError("Shared packing must reject existing storage views")

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("weight")
    cache = graph.placeholder("cache")
    position = graph.placeholder("position")
    projected = graph.call_function(F.linear, (x, w, None))
    projected.meta["example_value"] = torch.empty(1, 8, 16)
    viewed = graph.call_method("view", (projected, (1, 8, 2, 8)))
    viewed.meta["example_value"] = torch.empty(1, 8, 2, 8)
    graph.call_method("index_copy_", (cache, 1, position, viewed))
    assert _safe_projection_uses(projected)
    with graph.inserting_after(projected):
        flatten = graph.call_method("view", (projected, (-1,)))
        flatten.meta["example_value"] = torch.empty(128)
    assert not _safe_projection_uses(projected)
    graph.erase_node(flatten)
    graph.output(projected)
    assert not _safe_projection_uses(projected)
    assert not _read_only(graph.call_function(F.silu, (projected, True)))
    assert not _read_only(graph.call_function(F.silu, (projected,), {"inplace": True}))
    assert not _read_only(graph.call_method("zero_", (x,)))

    # Unsupported direct custom-op calls must run the original linear operation.
    cpu_input = torch.randn(2, 1, 4)
    cpu_weight = torch.randn(3, 4)
    cpu_bias = torch.randn(3)
    assert torch.equal(qwen_gemv(cpu_input, cpu_weight, cpu_bias), F.linear(cpu_input, cpu_weight, cpu_bias))

    # Check projection fallback at compilation and when reusing the callable.
    def add_one(x):
        return x + 1

    fallback_graph = torch.fx.symbolic_trace(add_one)
    plain = torch.randn(4)
    negative = torch._neg_view(plain)
    conjugate = torch.tensor([1 + 2j]).conj()
    backend = QwenProjectionBackend(decoder)
    with torch.no_grad(), patch.object(torch._inductor, "compile", return_value=add_one) as compile_fx:
        for view in (negative, conjugate):
            torch.testing.assert_close(backend(fallback_graph, [view])(view), add_one(view))
        compile_fx.assert_not_called()

        compile_fx.return_value = lambda x: add_one(torch.empty_like(x).copy_(plain))
        compiled = backend(fallback_graph, [plain])
        torch.testing.assert_close(compiled(plain), add_one(plain))
        torch.testing.assert_close(compiled(negative), add_one(negative))
        torch.testing.assert_close(compiled(conjugate), add_one(conjugate))
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(plain, torch.ones_like(plain))
            actual = torch.autograd.forward_ad.unpack_dual(compiled(dual))
            torch.testing.assert_close(actual.primal, add_one(plain))
            torch.testing.assert_close(actual.tangent, torch.ones_like(plain))
        compile_fx.assert_called_once()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--projection-guards-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cases", type=int, nargs="+", choices=range(len(CASES)),
                        default=list(range(len(CASES))))
    args = parser.parse_args()
    if args.projection_guards_only:
        check_projection_guards()
        print("Projection guard regressions passed", flush=True)
        return
    if args.out is None:
        parser.error("--out is required when measuring the decoder")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch._dynamo.config.recompile_limit = 64
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval()
    data = {"gpu_name": torch.cuda.get_device_name(0), "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
            "torch": torch.__version__, "model": MODEL, "revision": REV, "dtype": "BF16",
            "layer_index": 0, "inputs": "seeded token IDs with checkpoint embedding",
            "attention": "SDPA with StaticCache for decode", "repeats": args.repeats, "cases": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Measuring {len(args.cases)} decoder conditions", flush=True)
    with torch.inference_mode():
        for index in args.cases:
            row = measure_case(model, *CASES[index], args.repeats)
            data["cases"].append(row)
            print(index, row["phase"], row["batch"], row["length"], row["speedup_over_inductor"], flush=True)
            tmp = args.out.with_suffix(args.out.suffix + ".tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            tmp.replace(args.out)


if __name__ == "__main__":
    main()
