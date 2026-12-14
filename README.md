# PyTorch FX Tensor Compiler

An experimental compiler backend for PyTorch tensor graphs. It analyzes FX graphs, partitions eligible regions, applies value-level optimizations, and generates Triton kernels. Mixed graphs continue through TorchInductor. A separate FX rewrite path targets selected Qwen decode attention graphs.

The implementation and benchmark artifacts are organized around three areas:

- **Graph partitioning and code generation** — discovers eligible pure regions, tracks live outputs, represents tensor expressions as a value IR, eliminates common subexpressions and dead values, and emits Triton source for pointwise and reduction programs.
- **Tensor layouts and scheduling** — handles broadcasting, mixed-rank outputs, row reductions, tail masks, and multiple rows per Triton program.
- **Decode graph rewrites** — recognizes guarded Qwen attention patterns and dispatches to grouped SDPA or a split-KV Triton implementation.

## Repository layout

- **pointwise_partition.py** extracts supported regions from mixed FX graphs.
- **pointwise_codegen.py** analyzes tensor expressions and emits Triton source.
- **qwen_grouped_attention.py** matches and rewrites eligible decode attention nodes.
- **qwen_split_attention.py** implements partial-attention kernels and stable merging.
- Test, benchmark, and validation scripts check correctness, record experiments, and validate archived results offline.
- `benchmarks/` contains selected JSON measurements from the runs described below.

## Recorded experiments

The selected JSON files retain measured samples, benchmark configuration, compiler metadata, and correctness checks. Device UUID fields have been removed.

On an NVIDIA L40, mixed-output graph experiments covered two graphs, four shapes, and two rounds of paired CUDA Graph replay. The generated path reduced the profiled launch count from two kernels to one across the measured cases. The paired latency change below is calculated from each interleaved sample pair, then summarized by its median; reduction relative to Inductor ranged from **12.64% to 40.58%**.

For three reduction graphs at the held-out shape 4093 by 127, four-row programs reduced paired median replay latency relative to Inductor by **7.18% to 25.94%** across two recorded runs. The complete paired samples and profiling traces are in `benchmarks/row-tile/`.

For Qwen2.5-1.5B-Instruct BF16 decode at batch size one, an 8192-token prompt, and 64 generated tokens, six runs measured median TPOT of **17.206 ms/token** for Inductor and **5.022 ms/token** for the Split-KV path. Both paths used the same Inductor prefill and decode CUDA Graph replay. The greedy output token sequences matched. Grouped SDPA without Split-KV is included as a separate comparison. Teacher-forced logits had small BF16 numerical differences, so the correctness statement here is about greedy token sequence agreement.

Softmax common-subexpression experiments and their replay samples, PTX, and generator sources are included in `benchmarks/softmax-cse/`.

These measurements apply to the recorded L40 setup and input shapes. They do not predict performance for other devices or workloads.

The project overview is in `docs/design.md`. The replay protocol and metric definitions are in `docs/benchmarks.md`.

## Reproduction

The recorded environment used Python 3.10.12, PyTorch 2.14.1 with CUDA 13.0, Triton 3.8.0, Transformers 5.20.2, and NVIDIA driver 580.95.05.

Create an environment and install the pinned dependencies:

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

Run focused test entry points with a compatible installation:

```bash
.venv/bin/python test_pointwise_partition.py
.venv/bin/python test_row_program.py
.venv/bin/python test_qwen_attention_lowering.py
```

GPU benchmarks and model runs require a compatible NVIDIA GPU and CUDA driver. The Qwen end-to-end experiment uses the fixed public checkpoint revision configured by the run script. Direct generated outputs to a local runs directory.

## Result validation

verify_results.py recomputes checks from archived benchmark records without needing the original GPU for supported offline checks. For example:

```bash
.venv/bin/python verify_results.py --reduction-cse-ablation \
  --results path/to/reduction-cse-ablation
```

Full GPU correctness and performance checks require hardware and software versions compatible with the recorded run.

## Scope

This repository contains experimental compiler and kernel code for the graph patterns and shapes covered by its tests and measurements. Unsupported graph regions use the configured PyTorch fallback path.
