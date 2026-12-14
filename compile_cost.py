"""Measure first-call cost and warm replay in fresh, isolated processes."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


def measure(args):
    import torch
    from torch._dynamo.backends.registry import lookup_backend
    import triton.testing

    from minicompiler import MiniCompiler

    def block(x, residual, weight, eps=1e-6):
        y = x + residual
        variance = y.float().square().mean(dim=-1, keepdim=True)
        z = y * torch.rsqrt(variance + eps).to(y.dtype)
        return z * weight

    torch.manual_seed(5)
    x = torch.randn(args.rows, args.width, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(args.width, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()

    mini = MiniCompiler() if args.mode == "mini" else None
    backend = mini if mini is not None else lookup_backend("inductor")
    backend_calls = 0
    backend_time = 0.0

    def counted_backend(graph, inputs):
        nonlocal backend_calls, backend_time
        backend_calls += 1
        start = time.perf_counter()
        lowered = backend(graph, inputs)
        backend_time += time.perf_counter() - start
        return lowered

    start = time.perf_counter()
    compiled = torch.compile(block, backend=counted_backend, dynamic=False, fullgraph=True)
    wrapper_time = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    input_bytes = torch.cuda.memory_allocated()
    start = time.perf_counter()
    out = compiled(x, residual, weight)
    torch.cuda.synchronize()
    first_call = time.perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated()

    reference = block(x, residual, weight)
    torch.testing.assert_close(out, reference, rtol=0.02, atol=0.125)
    del out, reference
    warm = triton.testing.do_bench_cudagraph(lambda: compiled(x, residual, weight), rep=100)
    if backend_calls != 1:
        raise RuntimeError(f"Expected one backend compilation, observed {backend_calls}")

    device = torch.cuda.get_device_properties(0)
    return {
        "gpu": args.gpu,
        "device_name": device.name,
        "device_uuid": str(getattr(device, "uuid", "unavailable")),
        "torch_version": str(torch.__version__),
        "triton_version": triton.__version__,
        "shape": [args.rows, args.width],
        "mode": args.mode,
        "wrapper_setup_s": wrapper_time,
        "first_call_s": first_call,
        "backend_callback_s": backend_time,
        "warm_ms": warm,
        "input_allocated_bytes": input_bytes,
        "peak_allocated_bytes": peak_bytes,
        "backend_compilations": backend_calls,
        "matched": mini.matched if mini is not None else None,
        "fallback": mini.fallback if mini is not None else None,
    }


def run_trial(args, mode):
    with tempfile.TemporaryDirectory(prefix="project5-compile-cost-") as cache_root:
        cache_dir = Path(cache_root)
        env = os.environ.copy()
        env.pop("TRITON_CACHE_MANAGER", None)
        env.update(
            TORCHINDUCTOR_CACHE_DIR=str(cache_dir / "inductor"),
            TRITON_CACHE_DIR=str(cache_dir / "triton"),
            CUDA_CACHE_PATH=str(cache_dir / "cuda"),
            TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0",
            TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE="0",
            TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE="0",
            TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE="0",
        )
        (cache_dir / "cuda").mkdir()
        command = [
            sys.executable, str(Path(__file__).resolve()), "--worker",
            "--gpu", str(args.gpu), "--rows", str(args.rows),
            "--width", str(args.width), "--mode", mode,
        ]
        result = subprocess.run(command, env=env, check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--mode", choices=("mini", "inductor", "both"), required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rows <= 0 or args.width <= 0 or args.repeat <= 0:
        parser.error("--rows, --width and --repeat must be positive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        parser.error("CUDA_VISIBLE_DEVICES must match --gpu")
    if args.worker:
        print(json.dumps(measure(args)))
        return

    modes = ("mini", "inductor") if args.mode == "both" else (args.mode,)
    samples = []
    for trial in range(args.repeat):
        order = modes if trial % 2 == 0 else modes[::-1]
        for mode in order:
            sample = run_trial(args, mode)
            samples.append({"trial": trial + 1, **sample})
            print(f"trial {trial + 1}: {mode} {sample['first_call_s']:.3f} s", file=sys.stderr)

    metrics = (
        "wrapper_setup_s", "first_call_s", "backend_callback_s", "warm_ms",
        "input_allocated_bytes", "peak_allocated_bytes",
    )
    if args.mode != "both" and len(samples) == 1:
        record = samples[0]
    else:
        medians = {
            mode: {
                metric: statistics.median(sample[metric] for sample in samples if sample["mode"] == mode)
                for metric in metrics
            }
            for mode in modes
        }
        record = {"medians": medians, "samples": samples}
    output = json.dumps(record, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
