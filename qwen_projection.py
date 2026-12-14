"""Benchmark prepacked projections in the real Qwen BF16 decoder layer."""

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from triton.testing import do_bench_cudagraph

from qwen_mlp_block import MODEL, REV
from qwen_projection_backend import QwenProjectionBackend
from test_qwen_decoder import CASES, error, layer_inputs


DEFAULT_MODES = ("qkv", "gate_up", "both", "phase_policy")
TUNED_MODES = ("tuned_policy", "gemv_policy")


def measure_case(model, phase, batch, length, repeats, backend_options):
    torch._dynamo.reset()
    layer = model.model.layers[0]
    hidden, positions, embeddings, cache = layer_inputs(model, phase, batch, length)
    cache_layer = cache.layers[0] if cache is not None else None
    kwargs = {"position_ids": positions, "position_embeddings": embeddings}
    if cache is not None:
        kwargs["past_key_values"] = cache

    def run(layer):
        if cache_layer is not None:
            cache_layer.cumulative_length.fill_(length)
        return layer(hidden, **kwargs)

    reference = run(layer)
    if cache_layer is not None:
        reference_kv = [t[..., -1, :].clone() for t in (cache_layer.keys, cache_layer.values)]
    compiled = {"eager": layer}
    first_call_seconds = {}
    output_errors = {}
    new_kv_errors = {}
    packing = {}
    native_output = None
    for mode, backend in backend_options.items():
        compile_layer = torch.compile(layer, backend=backend, fullgraph=True, dynamic=False)
        compiled[mode] = compile_layer
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = run(compile_layer)
        torch.cuda.synchronize()
        first_call_seconds[mode] = time.perf_counter() - start
        assert bool(torch.isfinite(output).all()), mode
        output_errors[mode] = {"vs_eager": error(output, reference)}
        assert output_errors[mode]["vs_eager"]["normalized_rmse"] <= 0.025, (mode, output_errors[mode])
        if native_output is None:
            native_output = output.clone()
        else:
            output_errors[mode]["vs_inductor"] = error(output, native_output)
            assert output_errors[mode]["vs_inductor"]["normalized_rmse"] <= 0.025, (mode, output_errors[mode])
        if cache_layer is not None:
            assert cache_layer.cumulative_length.item() == length + 1
            actual_kv = [t[..., -1, :] for t in (cache_layer.keys, cache_layer.values)]
            new_kv_errors[mode] = [error(out, ref) for out, ref in zip(actual_kv, reference_kv)]
            assert all(item["normalized_rmse"] <= 0.025 for item in new_kv_errors[mode]), (mode, new_kv_errors[mode])
        if isinstance(backend, QwenProjectionBackend):
            expected = 2 if mode == "both" or (mode.endswith("_policy") and phase == "decode") else 1
            assert backend.rewrites_per_graph[-1:] == [expected], (mode, backend.rewrites_per_graph)
            packing[mode] = {"groups": expected, "cumulative_pack_ms": list(backend.pack_ms),
                             "extra_weight_bytes": sum(backend.packed_bytes),
                             "gemv_sites": backend.gemv_per_graph[-1]}
            if mode == "gemv_policy":
                assert backend.gemv_per_graph[-1] == (4 if phase == "decode" and batch == 1 else 0)

    samples = {name: [] for name in compiled}
    rng = random.Random(196 + batch + length)
    for _ in range(repeats):
        order = list(compiled)
        rng.shuffle(order)
        for mode in order:
            samples[mode].append(do_bench_cudagraph(lambda: run(compiled[mode]), rep=50))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    assert all(math.isfinite(value) and value > 0 for value in medians.values())
    return {
        "phase": phase, "batch": batch, "length": length, "median_ms": medians,
        "samples_ms": samples, "first_call_s": first_call_seconds,
        "speedup_over_inductor": {mode: medians["inductor"] / medians[mode] for mode in medians
                                  if mode != "inductor"},
        "output_errors": output_errors, "new_kv_errors": new_kv_errors, "packing": packing,
    }


def check_parameter_update(model):
    """Exercise the mutation guard on the same compiled function."""
    torch._dynamo.reset()
    layer = model.model.layers[0]
    hidden, positions, embeddings, _ = layer_inputs(model, "prefill", 1, 8)
    kwargs = {"position_ids": positions, "position_embeddings": embeddings}
    backend = QwenProjectionBackend(layer)
    compiled = torch.compile(layer, backend=backend, fullgraph=True, dynamic=False)
    reference = layer(hidden, **kwargs)
    before = error(compiled(hidden, **kwargs), reference)
    assert backend.rewrites_per_graph == [2]
    weight = layer.self_attn.v_proj.weight
    weight.zero_()
    changed_reference = layer(hidden, **kwargs)
    after = error(compiled(hidden, **kwargs), changed_reference)
    assert error(reference, changed_reference)["normalized_rmse"] > 0.025
    assert after["max_abs"] == 0.0, after
    return {"initial_normalized_rmse": before["normalized_rmse"], "mutated_output_error": after}


def check_shared_storage(model):
    """Check Parameter identity, state_dict values and shared-storage guards."""
    torch._dynamo.reset()
    layer = model.model.layers[0]
    params = dict(layer.named_parameters())
    state = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
    backend = QwenProjectionBackend(layer)
    backend.prepare_shared_storage()
    assert all(params[name] is param for name, param in layer.named_parameters())
    assert state.keys() == layer.state_dict().keys()
    assert all(torch.equal(state[name], tensor) for name, tensor in layer.state_dict().items())

    weight = layer.self_attn.q_proj.weight
    packed_weights = backend.shared_storage[0][0][0]
    packed_q = packed_weights[:weight.shape[0]]
    assert weight.data_ptr() == packed_q.data_ptr()
    with torch.inference_mode():
        hidden, positions, embeddings, _ = layer_inputs(model, "prefill", 1, 8)
        kwargs = {"position_ids": positions, "position_embeddings": embeddings}
        compiled = torch.compile(layer, backend=backend, fullgraph=True, dynamic=False)
        original = layer(hidden, **kwargs)
        assert error(compiled(hidden, **kwargs), original)["normalized_rmse"] <= 0.025
        assert backend.rewrites_per_graph == [2]

    with torch.no_grad():
        weight.zero_()
    assert torch.count_nonzero(packed_q).item() == 0
    with torch.inference_mode():
        updated = layer(hidden, **kwargs)
        in_place_error = error(compiled(hidden, **kwargs), updated)
        assert error(updated, original)["normalized_rmse"] > 0.025
        assert in_place_error["normalized_rmse"] <= 0.025, in_place_error
        assert backend.rewrites_per_graph == [2]

    with torch.no_grad():
        weight.set_(state["self_attn.q_proj.weight"])
    with torch.inference_mode():
        fallback_error = error(compiled(hidden, **kwargs), original)
        assert fallback_error["max_abs"] == 0.0, fallback_error
    return {"in_place_update_error": in_place_error, "storage_replacement_fallback_error": fallback_error}


def save(data, target):
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cases", type=int, nargs="+", choices=range(len(CASES)), default=list(range(len(CASES))))
    parser.add_argument("--modes", nargs="+", choices=DEFAULT_MODES + TUNED_MODES,
                        default=list(DEFAULT_MODES))
    parser.add_argument("--shared-storage-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch._dynamo.config.recompile_limit = 64
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval().requires_grad_(False)
    layer = model.model.layers[0]
    backends = {"inductor": "inductor"}
    backends.update({
        mode: QwenProjectionBackend(layer, qkv=mode in ("qkv", "both"), gate_up=mode in ("gate_up", "both"))
        for mode in args.modes if mode in ("qkv", "gate_up", "both")
    })
    if "phase_policy" in args.modes:
        prefill_policy = QwenProjectionBackend(layer, gate_up=False)
        decode_policy = QwenProjectionBackend(layer, decode_only=True)
    data = {
        "gpu_name": torch.cuda.get_device_name(0), "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__, "model": MODEL, "revision": REV, "dtype": "BF16",
        "layer_index": 0, "inputs": "seeded token IDs with checkpoint embedding",
        "attention": "SDPA with StaticCache for decode", "repeats": args.repeats, "cases": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.shared_storage_only:
        data["shared_storage"] = check_shared_storage(model)
        save(data, args.out)
        print(data["shared_storage"], flush=True)
        return
    with torch.inference_mode():
        for index in args.cases:
            phase, batch, length = CASES[index]
            case_backends = backends.copy()
            if "phase_policy" in args.modes:
                case_backends["phase_policy"] = prefill_policy if phase == "prefill" else decode_policy
            for mode in TUNED_MODES:
                if mode not in args.modes:
                    continue
                autotune = (phase == "prefill" and length == 1024) or (phase == "decode" and batch in (8, 32))
                case_backends[mode] = QwenProjectionBackend(
                    layer, gate_up=phase == "decode", autotune_gemm=autotune,
                    decode_gemv=mode == "gemv_policy" and phase == "decode" and batch == 1,
                )
            row = measure_case(model, *CASES[index], args.repeats, case_backends)
            data["cases"].append(row)
            print(index, row["phase"], row["batch"], row["length"], row["speedup_over_inductor"], flush=True)
            save(data, args.out)
        data["weight_mutation_guard"] = check_parameter_update(model)
        save(data, args.out)


if __name__ == "__main__":
    main()
