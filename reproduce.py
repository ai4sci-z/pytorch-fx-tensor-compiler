"""Run the Project5 correctness checks and benchmark matrices on Linux with CUDA."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SMOKE_TESTS = (
    "test_fallback.py", "test_autograd_guard.py", "test_dispatch.py",
    "test_dynamic.py", "test_subgraph.py", "test_pointwise_broadcast.py",
    "test_row_sum_codegen.py",
    "test_qwen_cuda_graph.py", "test_qwen_attention_lowering.py",
)


def run(gpu, script, *args):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    command = [sys.executable, script, *map(str, args)]
    print(f"GPU {gpu} | {subprocess.list2cmdline(command)}", flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def record_environment(output, gpus):
    import torch
    import transformers
    import triton

    command = [
        "nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,compute_cap",
        "--format=csv,noheader,nounits", "-i", ",".join(map(str, gpus)),
    ]
    records = subprocess.check_output(command, text=True).splitlines()
    gpus_by_index = {}
    for record in records:
        index, name, uuid, driver, memory, capability = (field.strip() for field in record.split(","))
        gpus_by_index[index] = {
            "name": name, "uuid": uuid, "driver": driver,
            "memory_mib": int(memory), "compute_capability": capability,
        }
    metadata = {
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "triton": triton.__version__, "transformers": transformers.__version__,
        "model": MODEL, "revision": REVISION, "gpu_indices": gpus, "gpus": gpus_by_index,
    }
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def benchmark_generation(output, gpu, group, *, single_card):
    cases = ((0, 4, 5), (6, 7, 8), (1, 2, 3), (0,))[group]
    repeat_file = "generation_same_card_repeat.json" if single_card else "generation_holdout.json"
    filename = repeat_file if group == 3 else f"generation_{group}.json"
    run(gpu, "qwen_generate.py", "--backend", "projection", "--cases", *cases,
        "--new-tokens", 128, "--repeats", 5, "--out", output / filename)
    if single_card and group < 3:
        run(gpu, "qwen_generate.py", "--backend", "projection-policy", "--cases", *cases,
            "--new-tokens", 128, "--repeats", 5, "--out", output / f"generation_policy_{group}.json")
    if single_card and group == 3:
        run(gpu, "qwen_generate.py", "--backend", "projection-policy", "--cases", 0,
            "--new-tokens", 128, "--repeats", 20, "--out", output / "generation_policy_ttft20.json")
    if group < 3:
        run(gpu, "qwen_generate.py", "--backend", "projection-gemv", "--cases", group,
            "--new-tokens", 128, "--repeats", 5, "--out", output / f"generation_gemv_{group}.json")
    if group == 0:
        run(gpu, "qwen_generate.py", "--backend", "projection-gemv", "--cases", 0,
            "--new-tokens", 128, "--repeats", 20, "--out", output / "generation_gemv_0_ttft20.json")


def benchmark_compilation(output, gpu, full):
    repeats = 5 if full else 1
    run(gpu, "compile_cost.py", "--gpu", gpu, "--rows", 8, "--width", 1536,
        "--mode", "both", "--repeat", repeats, "--out", output / "compile_cost.json")
    for trial in range(1, repeats + 1):
        order = ("--reverse",) if trial % 2 == 0 else ()
        run(gpu, "measure_dynamic.py", *order, "--out", output / f"dynamic_{trial}.json",
            "--warm-out", output / f"dynamic_{trial}_warm.json")
        if full:
            run(gpu, "measure_dynamic.py", "--bucket", *order,
                "--out", output / f"dynamic_bucket_{trial}.json",
                "--warm-out", output / f"dynamic_bucket_{trial}_warm.json")


def benchmark_decoder(output, gpu, full):
    options = ("--repeats", 5) if full else ("--repeats", 1, "--cases", 3)
    run(gpu, "test_qwen_decoder.py", *options, "--out", output / "decoder_norm.json")
    run(gpu, "qwen_projection.py", *options, "--out", output / "decoder_projection.json")
    run(gpu, "qwen_projection.py", "--shared-storage-only", "--out", output / "projection_shared_storage.json")


def run_full(output, gpus):
    def worker(slot, gpu):
        run(gpu, "qwen_projection.py", "--repeats", 5, "--modes", "gemv_policy",
            "--out", output / f"decoder_gemv_gpu{gpu}.json")
        if slot == 0:
            benchmark_compilation(output, gpu, full=True)
        if slot == min(1, len(gpus) - 1):
            benchmark_decoder(output, gpu, full=True)
        for group in range(slot, 4, len(gpus)):
            benchmark_generation(output, gpu, group, single_card=len(gpus) == 1)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, slot, gpu) for slot, gpu in enumerate(gpus)]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--full", action="store_true", help="measure all fixed conditions in five paired trials")
    parser.add_argument("--download-model", action="store_true", help="cache the pinned checkpoint and tokenizer")
    args = parser.parse_args()
    gpus = args.gpus
    if not 1 <= len(gpus) <= 4 or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        parser.error("--gpus accepts one to four distinct nonnegative GPU indices")
    output = args.out.resolve()
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    output.mkdir(parents=True)
    record_environment(output, gpus)
    inputs = sorted([*ROOT.glob("*.py"), ROOT / "requirements-lock.txt", ROOT / "results" / "policy.json"])
    (output / "source.sha256").write_text(
        "".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n" for path in inputs),
        encoding="utf-8",
    )
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL, revision=REVISION, local_files_only=not args.download_model,
        allow_patterns=["*.json", "*.safetensors", "*.txt"],
    )
    gpu = gpus[0]
    for script in SMOKE_TESTS:
        run(gpu, script)
    run(gpu, "bench_pointwise_codegen.py", "--check-only", "--out", output / "pointwise_codegen.json")
    run(gpu, "test_row_program.py", "--out", output / "row_program.json")
    run(gpu, "bench_row_tile.py", "--check-only", "--out", output / "row_tile_checks.json")
    run(gpu, "bench_dynamic_rows.py", "--check-only", "--out", output / "dynamic_row_checks.json")
    run(gpu, "test_pointwise_partition.py", "--benchmark-multi-row-outputs", "--out", output / "multi_row_outputs.json")
    run(gpu, "bench_pointwise_layout.py", "--check-only", "--out", output / "dense_layout.json")
    run(gpu, "bench_pointwise_layout.py", "--check-only", "--gapped", "--out", output / "gapped_layout.json")
    run(gpu, "test_qwen_decoder.py", "--projection-guards-only")
    if args.full:
        run_full(output, gpus)
        verification = "--single-card-full" if len(gpus) == 1 else "--reproduction"
    else:
        benchmark_compilation(output, gpu, full=False)
        benchmark_decoder(output, gpu, full=False)
        run(gpu, "qwen_generate.py", "--backend", "projection-policy", "--cases", 0,
            "--new-tokens", 8, "--repeats", 1, "--out", output / "generation_smoke.json")
        verification = "--single-card-smoke" if len(gpus) == 1 else None
    if verification:
        policy_check = ["--require-policy"] if verification == "--single-card-full" else []
        subprocess.run([sys.executable, str(ROOT / "verify_results.py"), verification, *policy_check,
                        "--results", str(output), "--out", str(output / "metrics.json")], check=True)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
