# PyTorch FX Tensor Compiler

A small AI compiler backend for `torch.compile` that lowers PyTorch FX graphs to Triton kernels. It partitions mixed graphs, optimizes tensor expressions in a value IR, and generates CUDA kernels for supported regions. TorchInductor compiles the surrounding graph.

## Compiler

| Stage | Implementation |
| --- | --- |
| FX partitioning | Find dependency-connected regions, identify live outputs, and preserve effects and view semantics across region boundaries. [Partitioner](pointwise_partition.py) |
| Value optimization and code generation | Eliminate common subexpressions and dead computations. Generate Triton indexing, masks, and stores for broadcasting, strided layouts, and mixed-shape outputs. [Code generator](pointwise_codegen.py) |
| Reduction scheduling | Lower stable softmax and other row reductions. Choose how many rows a Triton program handles and mask incomplete tiles. [Row benchmark](bench_row_tile.py) |
| Model-specific lowering | Match guarded Qwen decode graphs and select grouped SDPA or a two-stage Split-KV attention kernel. [FX rewrite](qwen_grouped_attention.py) · [Split-KV kernel](qwen_split_attention.py) |

[Compiler design](docs/design.md)

## Quick start

Use Linux with a CUDA-capable NVIDIA GPU. The reference runs used Python 3.10.12, PyTorch 2.14.1 + CUDA 13.0, Triton 3.8.0, and driver 580.95.05.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

Pass a backend instance to `torch.compile`.

```python
import torch

from pointwise_partition import PointwisePartitionBackend

def f(x, bias):
    offset = bias + 1.0
    return offset, (x + offset).relu()

compiled = torch.compile(
    f,
    backend=PointwisePartitionBackend(
        static_broadcast=True, multi_output=True, mixed_output_shapes=True,
    ),
    fullgraph=True,
    dynamic=False,
)
x = torch.randn((256, 128), device="cuda")
bias = torch.randn(128, device="cuda")
expected = f(x, bias)
torch.testing.assert_close(compiled(x, bias), expected)
```

Run the CUDA correctness checks and collect local benchmark samples.

```bash
python test_row_program.py
python test_qwen_attention_lowering.py
python test_pointwise_partition.py --benchmark-mixed-output-shapes --out runs/mixed/partition.json
python bench_row_tile.py --seed 5561 --out runs/row-tile/row_tile.json
```

## Single-GPU results

| Workload on NVIDIA L40 | Result relative to TorchInductor |
| --- | --- |
| Two mixed-output broadcast graphs, four shapes, two runs | **2 → 1** kernel launches per call and **12.64–40.58%** lower paired median CUDA Graph replay latency. [Samples](benchmarks/mixed-output-shapes/) |
| Three reduction graphs at the held-out shape `4093 × 127` | Four-row scheduling reduced paired median replay latency by **7.18–25.94%** across two seeds. [Samples and PTX](benchmarks/row-tile/) |
| Qwen2.5-1.5B-Instruct BF16, batch 1, 8192 prompt tokens, 64 generated tokens | Median time per output token moved from **17.206 to 5.022 ms** across six runs with shared Inductor prefill and decode CUDA Graph replay. All 28 layers matched the rewrite and the greedy token sequence agreed with Inductor. [Samples](benchmarks/qwen-split-kv.json) |

The Softmax ablation tracks generated reductions, register counts, and replay latency with shared and distinct inputs. [Ablation](benchmarks/softmax-cse/)

[Reproduction commands and measurement protocol](docs/benchmarks.md)
