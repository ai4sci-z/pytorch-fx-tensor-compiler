"""Compare compilation behavior on an identical, frozen shape sequence."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import triton
from torch.fx.experimental import _config as symbolic_shapes_config

from dynamic_backend import BUCKET_ROWS, SINGLETON_SHAPE, DynamicMiniCompiler
from dynamic_backend import residual_rmsnorm as block
from minicompiler import _fused_norm


SEED = 205
SHAPES = ((1, 1536), (8, 1536), (32, 1536), (128, 1536),
          (8, 2048), (32, 2048), (128, 2048), (8, 1536),
          (1, 1536), (32, 1536), (8, 2048), (32, 2048))
MODES = ("inductor-dynamic", "mini-dynamic", "inductor-static")
SIZE_OBLIVIOUS_MODES = ("inductor-size-oblivious", "mini-size-oblivious")
BUCKET_MODES = ("mini-bucket", "mini-bucket-full-coverage")


class CountInductor:
    def __init__(self):
        self.compiles = 0

    def __call__(self, gm, example_inputs):
        self.compiles += 1
        return torch._inductor.compile(gm, example_inputs)


def inputs():
    torch.manual_seed(SEED)
    weights = {}
    cases = []
    for rows, width in SHAPES:
        if width not in weights:
            weights[width] = torch.randn(width, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        residual = torch.randn_like(x)
        cases.append((x, residual, weights[width]))
    return cases


def run(mode):
    torch._dynamo.config.recompile_limit = 64
    cases = inputs()
    torch.cuda.synchronize()
    mini = mode.startswith("mini-")
    backend = DynamicMiniCompiler() if mini else CountInductor()
    bucket = mode in BUCKET_MODES
    if mode == "mini-bucket-full-coverage":
        # The prior sweep measured 1.0472x on the held-out card. This trial
        # explicitly admits that shape while leaving the production policy intact.
        backend.policy["128x1536"] = 8
    if mini:
        compiled = backend.compile_residual_rmsnorm(bucket_singleton=bucket)
    else:
        compiled = torch.compile(block, backend=backend, dynamic=mode != "inductor-static")
    # The pinned Triton JIT keeps one in-process entry per loaded kernel
    # specialization. A new entry may be loaded from the warm disk cache.
    triton_kernels = _fused_norm.device_caches[torch.cuda.current_device()][0] if mini else {}
    calls = []
    seen_shapes = set()
    for index, args in enumerate(cases):
        before_compiles = backend.compiles
        before_fallback = backend.fallback_compiles if mini else 0
        before_inductor = backend.inductor_compiles if mini else backend.compiles
        before_triton = backend.triton_calls if mini else 0
        before_kernels = len(triton_kernels)
        before_cache = cache_counts()
        torch.cuda.reset_peak_memory_stats()
        memory_before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        output = compiled(*args)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        peak_bytes = torch.cuda.max_memory_allocated() - memory_before
        reference = block(*args)
        torch.testing.assert_close(output, reference, rtol=0.02, atol=0.125)
        max_abs_error = (output.float() - reference.float()).abs().max().item()
        del reference, output
        shape = tuple(args[0].shape)
        after_cache = cache_counts()
        calls.append({"index": index, "shape": shape, "new_shape": shape not in seen_shapes,
                      "new_compiles": backend.compiles - before_compiles,
                      "new_fallback_compiles": backend.fallback_compiles - before_fallback if mini else 0,
                      "new_inductor_compiles": (backend.inductor_compiles if mini else backend.compiles) - before_inductor,
                      "new_triton_specializations": len(triton_kernels) - before_kernels,
                      "compiled_shape": (BUCKET_ROWS, shape[1]) if bucket and shape == SINGLETON_SHAPE else shape,
                      "cache_events": {key: after_cache[key] - count for key, count in before_cache.items()},
                      "route": "triton" if mini and backend.triton_calls > before_triton else "inductor",
                      "call_ms": round(elapsed_ms, 3),
                      "peak_extra_allocated_bytes": peak_bytes,
                      "max_abs_error": max_abs_error})
        seen_shapes.add(shape)

    fallback_compiles = backend.fallback_compiles if mini else 0
    result = {"mode": mode, "size_oblivious": mode in SIZE_OBLIVIOUS_MODES,
              "compiles": backend.compiles,
              "recompiles": max(backend.compiles - 1, 0),
              "fallback_compiles": fallback_compiles,
              "dynamo_captures": backend.compiles + fallback_compiles,
              "triton_specializations": len(triton_kernels),
              "inductor_compiles": backend.inductor_compiles if mini else backend.compiles,
              "outer_graph_reuse_calls": sum(call["new_compiles"] == 0 for call in calls),
              "compiler_reuse_calls": sum(call["new_compiles"] == 0 and call["new_inductor_compiles"] == 0
                                          for call in calls),
              **cache_counts(),
              "calls": calls}
    if mini:
        result.update({"matched_graphs": backend.matched,
                       "fallback_graphs": backend.fallback,
                       "fallback_calls": backend.inductor_calls,
                       "triton_calls": backend.triton_calls,
                       "triton_shapes": sorted(backend.triton_shapes),
                       "reasons": backend.reasons})

    warm = {}
    for args in cases:
        shape = tuple(args[0].shape)
        if shape not in warm:
            warm[shape] = triton.testing.do_bench_cudagraph(lambda: compiled(*args), rep=50)
    for call in calls:
        call["warm_ms"] = round(warm[call["shape"]], 6)
    return result


def cache_counts():
    from torch._dynamo.utils import counters

    return {"fx_graph_cache_hit": counters["inductor"]["fxgraph_cache_hit"],
            "fx_graph_cache_miss": counters["inductor"]["fxgraph_cache_miss"],
            "fx_graph_cache_bypass": counters["inductor"]["fxgraph_cache_bypass"],
            "aot_autograd_cache_hit": counters["aot_autograd"]["autograd_cache_hit"],
            "aot_autograd_cache_miss": counters["aot_autograd"]["autograd_cache_miss"],
            "aot_autograd_cache_bypass": counters["aot_autograd"]["autograd_cache_bypass"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=MODES + SIZE_OBLIVIOUS_MODES + BUCKET_MODES)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--size-oblivious", action="store_true",
                          help="compare both backends with default and size-oblivious guards")
    variants.add_argument("--bucket", action="store_true",
                          help="compare default dynamic backends with two singleton bucket policies")
    parser.add_argument("--reverse", action="store_true", help="reverse the order of backend experiments")
    parser.add_argument("--warm-out", help="rerun each backend in a fresh process with its populated disk caches")
    args = parser.parse_args()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode is None:
        with tempfile.TemporaryDirectory(prefix="minicompiler-dynamic-") as temp:
            results = {}
            warm_results = {}
            modes = MODES
            if args.size_oblivious:
                modes = MODES[:2] + SIZE_OBLIVIOUS_MODES
            if args.bucket:
                modes = MODES[:2] + BUCKET_MODES
            for mode in reversed(modes) if args.reverse else modes:
                directory = Path(temp) / mode
                directory.mkdir()
                raw = directory / "result.json"
                env = dict(os.environ, TRITON_CACHE_DIR=str(directory / "triton"),
                           TORCHINDUCTOR_CACHE_DIR=str(directory / "inductor"),
                           TORCHINDUCTOR_FX_GRAPH_CACHE="1",
                           TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0",
                           TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE="0",
                           CUDA_CACHE_PATH=str(directory / "cuda"))
                command = [sys.executable, __file__, "--mode", mode, "--out", str(raw)]
                subprocess.run(command, env=env, check=True)
                results[mode] = json.loads(raw.read_text(encoding="utf-8"))
                if args.warm_out:
                    subprocess.run(command, env=env, check=True)
                    warm_results[mode] = json.loads(raw.read_text(encoding="utf-8"))
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if args.warm_out:
            warm_output = Path(args.warm_out)
            warm_output.parent.mkdir(parents=True, exist_ok=True)
            warm_output.write_text(json.dumps(warm_results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({mode: {key: data["results"][key]
                                 for key in ("compiles", "fallback_compiles", "inductor_compiles")}
                          for mode, data in results.items()}, indent=2))
        return

    # The experimental PyTorch setting is scoped to this benchmark child.
    settings = (symbolic_shapes_config.patch(backed_size_oblivious=True)
                if args.mode in SIZE_OBLIVIOUS_MODES else nullcontext())
    with settings:
        result = run(args.mode)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    data = {"torch": torch.__version__, "triton": triton.__version__,
            "gpu": device.name, "gpu_uuid": str(device.uuid), "seed": SEED,
            "shape_sequence": SHAPES, "results": result}
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
