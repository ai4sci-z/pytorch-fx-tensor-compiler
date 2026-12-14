"""Benchmark fixed-length greedy generation with the complete Qwen checkpoint."""

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache

from qwen_compiler import QwenInferenceCompiler
from qwen_cuda_graph import CudaGraphDecode
from qwen_grouped_attention import grouped_decode_shape
from qwen_mlp_block import MODEL, REV
from qwen_norm_backend import QwenNormBackend
from qwen_profile import profile_decode
from qwen_projection_backend import QwenProjectionBackend


PROMPTS = (
    "Explain the tradeoffs between static and dynamic shapes in a GPU inference compiler.",
    "Describe how a database index changes the cost of finding one row in a large table.",
    "How do engineers measure latency and throughput for a model serving requests in batches?",
    "Explain how caching affects memory usage during autoregressive text generation.",
)
CASES = [(batch, length) for batch in (1, 8, 32) for length in (128, 512, 2048)]
EXTRA_CASES = [(1, 4096), (1, 8192)]


def make_input_ids(tokenizer, batch, length, device):
    rows = []
    for row in range(batch):
        text = PROMPTS[row % len(PROMPTS)] + f" Use an example from workload {row + 1}."
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        rows.append((ids * ((length + len(ids) - 1) // len(ids)))[:length])
    return torch.tensor(rows, dtype=torch.long, device=device)


def compare_logits(candidate, reference):
    error = candidate.float() - reference.float()
    rms = reference.float().square().mean().sqrt().item()
    return {
        "normalized_rmse": error.square().mean().sqrt().item() / max(rms, 1e-12),
        "max_abs": error.abs().max().item(),
    }


def run_case(model, tokenizer, batch, length, new_tokens, repeats, *, projection, compiler=None,
             cuda_graph=False, profile_steps=0):
    torch._dynamo.reset()
    device = model.device
    input_ids = make_input_ids(tokenizer, batch, length, device)
    capacity = length + new_tokens - 1
    positions = torch.arange(capacity, device=device)
    prefill_positions = positions[:length].unsqueeze(0)
    prefill_mask = (positions[None, :] <= prefill_positions.T)[None, None, :, :]
    cache = StaticCache(config=model.config, max_cache_len=capacity)
    if any(layer.is_sliding for layer in cache.layers):
        raise ValueError("This benchmark's explicit mask assumes full causal attention")
    cache.early_initialization(
        batch_size=batch, num_heads=model.config.num_key_value_heads,
        head_dim=model.config.hidden_size // model.config.num_attention_heads,
        dtype=model.dtype, device=device,
    )

    def forward(ids, position_ids, mask):
        return model(
            input_ids=ids, attention_mask={"full_attention": mask},
            position_ids=position_ids, past_key_values=cache,
            use_cache=True, logits_to_keep=1,
        ).logits

    backend = projection or QwenNormBackend()
    graph_start = len(backend.rewrites_per_graph)
    shared_prefill = compiler is not None
    if shared_prefill:
        native, candidate = compiler.compile(forward)
    else:
        native = torch.compile(forward, backend="inductor", fullgraph=True, dynamic=False)
        candidate = torch.compile(forward, backend=backend, fullgraph=True, dynamic=False)
    compiled = {"eager": forward, "inductor": native, "mini": candidate}
    prefill_calls = compiled.copy()
    if shared_prefill:
        prefill_calls["mini"] = compiled["inductor"]
    position_table = torch.arange(length, capacity, device=device).view(-1, 1, 1)
    decode_masks = (positions.view(1, 1, -1) <= position_table).unsqueeze(1).unsqueeze(1)

    def reset_cache():
        for layer in cache.layers:
            layer.cumulative_length.zero_()

    def generate(mode, *, forced_tokens=None, measure=False, replay=None):
        call = compiled[mode]
        reset_cache()
        torch.cuda.synchronize()
        if measure:
            torch.cuda.reset_peak_memory_stats()
            initial_bytes = torch.cuda.memory_allocated()
        started = time.perf_counter()
        logits = prefill_calls[mode](input_ids, prefill_positions, prefill_mask)
        tokens = [logits.argmax(dim=-1)]
        if measure:
            torch.cuda.synchronize()
            first_token = time.perf_counter()
        else:
            logits_samples = [logits]
        for step in range(new_tokens - 1):
            ids = tokens[-1] if forced_tokens is None else forced_tokens[step]
            if replay is None:
                logits = call(ids, position_table[step], decode_masks[step])
                token = logits.argmax(dim=-1)
            else:
                logits, token = replay(ids, position_table[step], decode_masks[step])
                if not measure:
                    logits, token = logits.clone(), token.clone()
            tokens.append(token)
            if not measure:
                logits_samples.append(logits)
        torch.cuda.synchronize()
        ended = time.perf_counter()
        if measure:
            return {
                "ttft_ms": (first_token - started) * 1e3,
                "tpot_ms": (ended - first_token) * 1e3 / (new_tokens - 1),
                "output_tokens_per_s": batch * new_tokens / (ended - started),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_minus_initial_bytes": torch.cuda.max_memory_allocated() - initial_bytes,
            }
        assert all(layer.cumulative_length.item() == capacity for layer in cache.layers)
        return tokens, torch.cat(logits_samples, dim=1)

    reference_tokens, reference_logits = generate("eager")
    correctness = {}
    expected = torch.cat(reference_tokens, dim=1)
    graph_correctness = {}
    capture_stats = {}
    replays = {}
    for mode in ("inductor", "mini"):
        print(f"Compiling {mode} at batch={batch} prompt={length}", flush=True)
        output_tokens, _ = generate(mode)
        _, forced_logits = generate(mode, forced_tokens=reference_tokens)
        actual = torch.cat(output_tokens, dim=1)
        error = compare_logits(forced_logits, reference_logits)
        forced_agreement = (forced_logits.argmax(dim=-1) == expected).float().mean().item()
        greedy_agreement = (actual == expected).float().mean().item()
        assert bool(torch.isfinite(forced_logits).all()), (mode, batch, length)
        assert error["normalized_rmse"] <= 0.06, (mode, batch, length, error)
        correctness[mode] = {
            "teacher_forced_logits": error,
            "teacher_forced_top1_token_agreement": forced_agreement,
            "greedy_token_agreement": greedy_agreement,
            "greedy_exact_sequences": int((actual == expected).all(dim=1).sum().item()),
        }
        if cuda_graph:
            reset_cache()
            first = prefill_calls[mode](input_ids, prefill_positions, prefill_mask).argmax(dim=-1)
            torch.cuda.synchronize()
            before_capture = torch.cuda.memory_allocated()
            before_reserved = torch.cuda.memory_reserved()
            capture_started = time.perf_counter()
            replay = CudaGraphDecode(compiled[mode], first, position_table[0], decode_masks[0])
            torch.cuda.synchronize()
            capture_stats[mode] = {
                "warmup_and_capture_ms": (time.perf_counter() - capture_started) * 1e3,
                "allocated_delta_bytes": torch.cuda.memory_allocated() - before_capture,
                "reserved_delta_bytes": torch.cuda.memory_reserved() - before_reserved,
            }
            replays[mode] = replay
            replay_tokens, replay_free_logits = generate(mode, replay=replay)
            replay_greedy_exact = torch.equal(torch.cat(replay_tokens, dim=1), actual)
            del replay_free_logits, replay_tokens
            _, replay_forced = generate(mode, forced_tokens=reference_tokens, replay=replay)
            replay_logits_exact = torch.equal(replay_forced, forced_logits)
            assert replay_greedy_exact and replay_logits_exact, (mode, batch, length)
            graph_correctness[mode] = {
                "greedy_tokens_exact_to_uncaptured": replay_greedy_exact,
                "teacher_forced_logits_exact_to_uncaptured": replay_logits_exact,
            }
            del replay_forced
        print(f"{mode} correctness {correctness[mode]}", flush=True)
        if mode == "inductor":
            baseline_tokens, baseline_logits = actual, forced_logits
    candidate_vs_inductor = {
        "teacher_forced_logits": compare_logits(forced_logits, baseline_logits),
        "greedy_token_agreement": (actual == baseline_tokens).float().mean().item(),
    }
    del reference_logits, baseline_logits, forced_logits, output_tokens, reference_tokens, _

    n_norms = 2 * model.config.num_hidden_layers + 1
    expected_prefill_rewrites = n_norms if batch * length <= 2048 else 0
    rewrites = backend.rewrites_per_graph[graph_start:]
    expected = [0, len(projection.groups)] if projection else [expected_prefill_rewrites, n_norms]
    if shared_prefill:
        expected = expected[1:]
    assert rewrites == expected, rewrites
    gemv_sites = projection.gemv_per_graph[graph_start:] if projection else []
    grouped_sites = projection.grouped_attention_per_graph[graph_start:] if projection else []
    if projection:
        gemv_per_layer = 3 if compiler is not None and not compiler.fuse_qkv else 4
        expected_gemv_sites = (
            gemv_per_layer * model.config.num_hidden_layers if projection.decode_gemv and batch == 1 else 0
        )
        prefill_count = [] if shared_prefill else [0]
        assert gemv_sites == [*prefill_count, expected_gemv_sites], gemv_sites
        if projection.grouped_decode:
            expected_grouped_sites = model.config.num_hidden_layers if grouped_decode_shape(batch, capacity) else 0
            assert grouped_sites == [*prefill_count, expected_grouped_sites], grouped_sites
    for mode in compiled:
        generate(mode, measure=True)
    samples = {mode: [] for mode in compiled}
    graph_samples = {mode: [] for mode in replays}
    rng = random.Random(732 + batch + length)
    if cuda_graph:
        for mode, replay in replays.items():
            generate(mode, replay=replay, measure=True)
        order = [("inductor", False), ("inductor", True), ("mini", False), ("mini", True)]
        rng.shuffle(order)
        for _ in range(repeats):
            for mode, captured in order:
                if captured:
                    graph_samples[mode].append(generate(mode, replay=replays[mode], measure=True))
                else:
                    samples[mode].append(generate(mode, measure=True))
            order.reverse()
        samples["eager"] = [generate("eager", measure=True) for _ in range(repeats)]
    elif shared_prefill:
        # Keep the compared runs adjacent and counterbalance their order.
        order = ["inductor", "mini"]
        rng.shuffle(order)
        for _ in range(repeats):
            for mode in order:
                samples[mode].append(generate(mode, measure=True))
            order.reverse()
        samples["eager"] = [generate("eager", measure=True) for _ in range(repeats)]
    else:
        for _ in range(repeats):
            order = list(compiled)
            rng.shuffle(order)
            for mode in order:
                samples[mode].append(generate(mode, measure=True))
    medians = {
        mode: {metric: statistics.median(row[metric] for row in rows) for metric in rows[0]}
        for mode, rows in samples.items()
    }
    prefill_p95 = {
        mode: sorted(row["ttft_ms"] for row in rows)[math.ceil(0.95 * len(rows)) - 1]
        for mode, rows in samples.items()
    }
    result = {
        "batch": batch, "prompt_tokens": length, "generated_tokens": new_tokens,
        "rewrites_per_graph": rewrites, "gemv_per_graph": gemv_sites,
        "correctness_against_eager": correctness, "median": medians, "samples": samples,
        "correctness_against_inductor": candidate_vs_inductor,
        "grouped_attention_per_graph": grouped_sites,
        "p95_ttft_ms": prefill_p95,
        "ttft_speedup_over_inductor": medians["inductor"]["ttft_ms"] / medians["mini"]["ttft_ms"],
        "tpot_speedup_over_inductor": medians["inductor"]["tpot_ms"] / medians["mini"]["tpot_ms"],
        "throughput_ratio_over_inductor": (
            medians["mini"]["output_tokens_per_s"] / medians["inductor"]["output_tokens_per_s"]
        ),
    }
    if cuda_graph:
        result["cuda_graph"] = {
            "capture": capture_stats,
            "exactness_against_uncaptured": graph_correctness,
            "samples": graph_samples,
            "median": {
                mode: {metric: statistics.median(row[metric] for row in rows) for metric in rows[0]}
                for mode, rows in graph_samples.items()
            },
        }
    if projection and projection.attention_decisions is not None:
        result["attention_decisions"] = projection.attention_decisions[graph_start:]
    if profile_steps:
        profiles = {}
        for mode, replay in [("inductor", None), ("mini", None), *replays.items()]:
            reset_cache()
            token = prefill_calls[mode](input_ids, prefill_positions, prefill_mask).argmax(dim=-1)

            def step(index):
                nonlocal token
                args = token, position_table[index], decode_masks[index]
                if replay is None:
                    token = compiled[mode](*args).argmax(dim=-1)
                else:
                    _, token = replay(*args)

            label = f"{mode}_graph" if replay is not None else mode
            profiles[label] = profile_decode(step, steps=profile_steps)
        result["decode_profile"] = profiles
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument(
        "--backend", choices=("norm", "projection", "projection-gemv", "projection-grouped", "projection-policy"),
        default="norm",
    )
    cases = CASES + EXTRA_CASES
    parser.add_argument("--cases", nargs="+", type=int, choices=range(len(cases)),
                        default=list(range(len(CASES))))
    parser.add_argument("--cuda-graph", action="store_true", help="compare explicit decode-only CUDA Graph replay")
    parser.add_argument("--profile-steps", type=int, default=0, help="profile warm decode steps after timing")
    parser.add_argument("--no-qkv-fusion", action="store_true", help="keep Q, K, and V projections separate")
    parser.add_argument("--no-grouped-attention", action="store_true",
                        help="retain the original attention graph in decode")
    parser.add_argument("--split-kv", action="store_true", help="enable Triton split-KV on eligible decode graphs")
    parser.add_argument("--trace-attention", action="store_true", help="record attention pass decisions in JSON")
    args = parser.parse_args()
    if args.repeats < 1 or args.new_tokens < 2:
        parser.error("Require at least one repeat and two generated tokens")
    if (args.cuda_graph or args.no_qkv_fusion or args.no_grouped_attention
            or args.split_kv or args.trace_attention) and args.backend != "projection-policy":
        parser.error("CUDA Graph and rewrite overrides require --backend projection-policy")
    if args.split_kv and args.no_grouped_attention:
        parser.error("--split-kv requires the grouped attention pass")
    if not 0 <= args.profile_steps < args.new_tokens:
        parser.error("--profile-steps must be between zero and the number of decode steps")
    torch._inductor.config.triton.cudagraphs = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()
    projection = None
    compiler = None
    storage = None
    policy = args.backend == "projection-policy"
    if args.backend != "norm":
        model.requires_grad_(False)
        if policy:
            compiler = QwenInferenceCompiler(model, fuse_qkv=not args.no_qkv_fusion,
                                             grouped_attention=not args.no_grouped_attention,
                                             split_kv=args.split_kv,
                                             trace_attention=args.trace_attention or args.split_kv)
            projection = compiler.backend
            prepare_storage = compiler.prepare_shared_storage
        else:
            projection = QwenProjectionBackend(
                model.model.layers, decode_only=True, decode_gemv=args.backend == "projection-gemv",
                grouped_decode=args.backend == "projection-grouped",
            )
            prepare_storage = projection.prepare_shared_storage
        torch.cuda.synchronize()
        before_bytes = torch.cuda.memory_allocated()
        started = time.perf_counter()
        prepare_storage()
        torch.cuda.synchronize()
        storage = {
            "before_bytes": before_bytes,
            "after_bytes": torch.cuda.memory_allocated(),
            "prepare_ms": (time.perf_counter() - started) * 1e3,
        }
    data = {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__,
        "model": MODEL, "revision": REV, "decoder_layers": model.config.num_hidden_layers,
        "dtype": "BF16", "attention": "SDPA, explicitly masked, preallocated StaticCache",
        "input": "tokenized prompts tiled to exact length",
        "timing": "warm synchronized host wall time including greedy argmax, excluding cache reset",
        "inductor_cuda_graphs": False, "repeats": args.repeats, "cases": [],
        "mini_backend": args.backend, "shared_weight_storage": storage,
        "shared_inductor_prefill": policy,
        "sample_order": "four compiled modes in alternating order, eager measured after" if args.cuda_graph
                        else "adjacent alternating compiled pairs, eager measured after" if policy
                        else "seeded shuffle within each round",
    }
    if args.no_qkv_fusion:
        data["qkv_fusion"] = False
    if args.no_grouped_attention:
        data["grouped_attention"] = False
    if args.split_kv:
        data["split_kv"] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index in args.cases:
            row = run_case(model, tokenizer, *cases[index], args.new_tokens, args.repeats,
                           projection=projection, compiler=compiler, cuda_graph=args.cuda_graph,
                           profile_steps=args.profile_steps)
            data["cases"].append(row)
            tmp = args.out.with_suffix(args.out.suffix + ".tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            tmp.replace(args.out)
            print("Completed", index, row["median"], flush=True)


if __name__ == "__main__":
    main()
