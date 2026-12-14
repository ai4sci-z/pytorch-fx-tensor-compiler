"""Attribute BF16 greedy decode differences to prefill and projection rewrites."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache

from qwen_generate import compare_logits, make_input_ids
from qwen_mlp_block import MODEL, REV
from qwen_projection_backend import QwenProjectionBackend


def compare_outputs(candidate, reference, candidate_logits, reference_logits):
    mismatches = candidate != reference
    greedy_rows = [
        {"batch_row": row, "first_generated_token_index": int(indices[0]), "mismatched_tokens": len(indices)}
        for row, differences in enumerate(mismatches.cpu())
        if (indices := differences.nonzero().flatten()).numel()
    ]

    reference_ids = reference_logits.argmax(dim=-1)
    candidate_ids = candidate_logits.argmax(dim=-1)
    forced_rows = []
    for row, step in (reference_ids != candidate_ids).nonzero().tolist():
        ref_logits = reference_logits[row, step]
        cand_logits = candidate_logits[row, step]
        ref_id = int(reference_ids[row, step])
        cand_id = int(candidate_ids[row, step])
        top2 = ref_logits.topk(2).values.float()
        forced_rows.append({
            "batch_row": row,
            "generated_token_index": step,
            "reference_top1_id": ref_id,
            "candidate_top1_id": cand_id,
            "reference_top1_top2_margin": float(top2[0] - top2[1]),
            "reference_preference": float(ref_logits[ref_id].float() - ref_logits[cand_id].float()),
            "candidate_preference": float(cand_logits[ref_id].float() - cand_logits[cand_id].float()),
        })
    return {
        "greedy_total_tokens": candidate.numel(),
        "greedy_mismatched_tokens": int(mismatches.sum()),
        "greedy_exact_sequences": candidate.shape[0] - len(greedy_rows),
        "greedy_divergence": greedy_rows,
        "teacher_forced_top1_mismatches": forced_rows,
        "teacher_forced_logit_error": compare_logits(candidate_logits, reference_logits),
    }


def prepare_backends(model):
    layers = model.model.layers
    both = QwenProjectionBackend(layers, decode_only=True)
    both.prepare_shared_storage()
    storage_by_group = {group: both.shared_storage[index] for index, group in enumerate(both.groups)}
    qkv = QwenProjectionBackend(layers, gate_up=False, decode_only=True)
    gate_up = QwenProjectionBackend(layers, qkv=False, decode_only=True)
    for backend in (qkv, gate_up):
        backend.shared_storage.update(
            (index, storage_by_group[group]) for index, group in enumerate(backend.groups)
        )
    return {"qkv_only": qkv, "gate_up_only": gate_up, "both": both}


@torch.inference_mode()
def run(model, tokenizer, backends, *, batch, length, new_tokens, repeats):
    device = model.device
    input_ids = make_input_ids(tokenizer, batch, length, device)
    capacity = length + new_tokens - 1
    positions = torch.arange(capacity, device=device)
    prefill_positions = positions[:length].unsqueeze(0)
    prefill_mask = (positions[None, :] <= prefill_positions.T)[None, None, :, :]
    decode_positions = positions[length:].view(-1, 1, 1)
    decode_masks = (positions.view(1, 1, -1) <= decode_positions).unsqueeze(1).unsqueeze(1)
    cache = StaticCache(config=model.config, max_cache_len=capacity)
    if any(layer.is_sliding for layer in cache.layers):
        raise ValueError("This diagnostic requires full causal attention")
    cache.early_initialization(
        batch_size=batch, num_heads=model.config.num_key_value_heads,
        head_dim=model.config.hidden_size // model.config.num_attention_heads,
        dtype=model.dtype, device=device,
    )

    def forward(ids, position_ids, mask):
        return model(
            input_ids=ids, attention_mask={"full_attention": mask}, position_ids=position_ids,
            past_key_values=cache, use_cache=True, logits_to_keep=1,
        ).logits

    native = torch.compile(forward, backend="inductor", fullgraph=True, dynamic=False)
    variants = {name: torch.compile(forward, backend=backend, fullgraph=True, dynamic=False)
                for name, backend in backends.items()}

    def generate(prefill, decode, *, forced=None, collect_logits=False, measure=False):
        for layer in cache.layers:
            layer.cumulative_length.zero_()
        logits = prefill(input_ids, prefill_positions, prefill_mask)
        token = logits.argmax(dim=-1)
        tokens = [token]
        samples = [logits] if collect_logits else None
        if measure:
            torch.cuda.synchronize(device)
            started = time.perf_counter()
        for step in range(new_tokens - 1):
            ids = token if forced is None else forced[:, step:step + 1].contiguous()
            logits = decode(ids, decode_positions[step], decode_masks[step])
            token = logits.argmax(dim=-1)
            tokens.append(token)
            if collect_logits:
                samples.append(logits)
        if measure:
            torch.cuda.synchronize(device)
            return (time.perf_counter() - started) * 1000 / (new_tokens - 1)
        assert all(layer.cumulative_length.item() == capacity for layer in cache.layers)
        return torch.cat(tokens, dim=1), torch.cat(samples, dim=1) if collect_logits else None

    eager_tokens, eager_logits = generate(forward, forward, collect_logits=True)
    native_tokens, native_greedy_logits = generate(native, native, collect_logits=True)
    _, native_logits = generate(native, native, forced=eager_tokens, collect_logits=True)
    configurations = {
        "eager_prefill_inductor_decode": (forward, native),
        "inductor_prefill_eager_decode": (native, forward),
        **{name: (native, variant) for name, variant in variants.items()},
    }
    results = {
        "inductor": {"vs_eager": compare_outputs(native_tokens, eager_tokens, native_logits, eager_logits)},
    }
    for name, (prefill, decode) in configurations.items():
        print(f"Comparing {name}", flush=True)
        greedy, _ = generate(prefill, decode)
        _, forced_logits = generate(prefill, decode, forced=eager_tokens, collect_logits=True)
        if prefill is native:
            assert torch.equal(forced_logits[:, :1], native_logits[:, :1]), name
        results[name] = {
            "vs_eager": compare_outputs(greedy, eager_tokens, forced_logits, eager_logits),
            "vs_inductor_eager_prefix": compare_outputs(greedy, native_tokens, forced_logits, native_logits),
        }
        del forced_logits
        _, forced_logits = generate(prefill, decode, forced=native_tokens, collect_logits=True)
        results[name]["vs_inductor"] = compare_outputs(
            greedy, native_tokens, forced_logits, native_greedy_logits,
        )
        del forced_logits
    del native_logits, native_greedy_logits, eager_logits

    timed = {"inductor": native, **variants}
    order = list(timed)
    random.Random(1837).shuffle(order)
    raw_tpot = {name: [] for name in order}
    for _ in range(repeats):
        for name in order:
            raw_tpot[name].append(generate(native, timed[name], measure=True))
        order.reverse()
    for name, samples in raw_tpot.items():
        results[name]["warm_tpot_ms_samples"] = samples
        results[name]["median_warm_tpot_ms"] = statistics.median(samples)
    for name, backend in backends.items():
        assert backend.rewrites_per_graph == [len(backend.groups)], (name, backend.rewrites_per_graph)
        results[name]["projection_rewrites"] = backend.rewrites_per_graph[0]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.batch, args.prompt_tokens, args.repeats) < 1 or args.new_tokens < 2:
        parser.error("Use positive batch, prompt length, repeats and at least two generated tokens")

    torch._inductor.config.triton.cudagraphs = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).to("cuda").eval().requires_grad_(False)
    props = torch.cuda.get_device_properties(model.device)
    data = {
        "gpu": props.name, "gpu_uuid": str(props.uuid), "torch": torch.__version__,
        "model": MODEL, "revision": REV, "dtype": "BF16",
        "batch": args.batch, "prompt_tokens": args.prompt_tokens, "generated_tokens": args.new_tokens,
        "teacher_forced_prefix": "reference greedy tokens, except in comparisons marked eager_prefix",
        "generated_token_indices": "zero-based; index zero is the first token after the prompt",
        "timing": "synchronized TPOT, warm decode and argmax, shared Inductor prefill excluded",
        "sample_order": "seeded shuffle, then reversed every round",
        "variants": run(model, tokenizer, prepare_backends(model), batch=args.batch,
                        length=args.prompt_tokens, new_tokens=args.new_tokens, repeats=args.repeats),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
