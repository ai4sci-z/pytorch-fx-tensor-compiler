# Benchmarks

The archived JSON records include individual timings, launch counts, compiler decisions, and correctness metrics. The recorded hardware was an NVIDIA L40 (SM 8.9) with driver 580.95.05. Run `python validate_benchmarks.py` from the repository root to check the JSON and its trace and PTX references.

## Mixed-shape graph partitioning

Two runs each cover two broadcast graphs at four shapes. Each graph and shape has 24 interleaved CUDA Graph timing samples per method with 16 calls per capture. The profiler counts are collected over three invocations. Divide the recorded counts by three for launches per call. Compute each pair's latency reduction as `100 * (1 - compiler_us / inductor_us)`, then take the median across pairs. [First run](../benchmarks/mixed-output-shapes/partition.json) · [Second run](../benchmarks/mixed-output-shapes/retest/partition.json)

```bash
python test_pointwise_partition.py --benchmark-mixed-output-shapes --out runs/mixed/partition.json
```

## Row scheduling

The archived records cover the held-out `4093 × 127` shape for stable Softmax, affine Softmax, and centered squared sums. Each seed records 32 timings per schedule and 24 calls per CUDA Graph capture. Compare four-row scheduling with native Inductor using the median of the paired latency ratios. The same records include comparisons against the one-row schedule. [Seed 5561](../benchmarks/row-tile/5561/row_tile.json) · [Seed 3167](../benchmarks/row-tile/3167/row_tile.json)

```bash
for seed in 5561 3167; do
  python bench_row_tile.py --seed "$seed" --samples 32 --graph-calls 24 \
    --out "runs/row-tile/$seed/row_tile.json"
done
```

## Softmax common-subexpression elimination

The two seeds cover same-input and distinct-input graphs at three shapes. The frozen sources reproduce the generator revisions used in that study. PTX records use `ptx_sha256` for the checked-in artifact and `recorded_ptx_sha256` for the original digest where source-location strings were normalized. [Frozen sources and results](../benchmarks/softmax-cse/)

```bash
for seed in 7711 3983; do
  PYTHONPATH=. python benchmarks/softmax-cse/source/bench_softmax_cse.py \
    --baseline benchmarks/softmax-cse/source/pointwise_codegen_before_cse.py \
    --seed "$seed" --samples 48 --graph-calls 32 \
    --out "runs/softmax-cse/$seed/ablation.json"
done
```

## Qwen decode

The two attention variants were run separately with their own Inductor controls. Each comparison uses a fixed Qwen2.5-1.5B-Instruct revision, BF16, batch one, shared Inductor prefill, and decode CUDA Graph replay. Time per output token (TPOT) measures the synchronized elapsed time after the first output token divided by the 63 subsequent tokens. The timing includes greedy selection. The records distinguish greedy token agreement from teacher-forced logit errors. [Split-KV](../benchmarks/qwen-split-kv.json) · [Grouped SDPA](../benchmarks/qwen-grouped-attention.json) · [Fixed-prefix kernel comparisons](../benchmarks/baselines.json)

Download the pinned checkpoint into the Hugging Face cache, then run the two comparisons.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")'
CUDA_VISIBLE_DEVICES=0 python qwen_generate.py \
  --backend projection-policy --split-kv --cuda-graph --cases 2 9 10 \
  --new-tokens 64 --repeats 6 --profile-steps 8 --out runs/qwen/split-kv.json
CUDA_VISIBLE_DEVICES=0 python qwen_generate.py \
  --backend projection-policy --cuda-graph --cases 2 9 10 \
  --new-tokens 64 --repeats 6 --profile-steps 8 --out runs/qwen/grouped-sdpa.json
```
