# Benchmark record guide

All included timing files are raw records from individual runs. `verify_public_tree.py` checks their public distribution metadata and local-path patterns. The recorded performance claims are summarized in the repository README.

## Mixed-shape graph partitioning

`benchmarks/mixed-output-shapes/partition.json` and `retest/partition.json` each contain both tested graphs, all four shapes, interleaved paired CUDA Graph replay samples, sample order, profiler kernel counts, and compile decisions. Each timing sample is normalized per graph replay call by the benchmark harness. Compute the paired reduction for sample (i) as (100(1-t_i^{\mathrm{compiler}}/t_i^{\mathrm{Inductor}})), then take the median over pairs.

## Row-tile scheduling

`benchmarks/row-tile/{5561,3167}/row_tile.json` contains the held-out `4093 × 127` cases with their original 32 replay samples per schedule. Associated CUDA trace JSON and PTX are included. The calibration and wide-control raw records remain in the complete L40 snapshot. The summary compares ratios of schedule medians.

## Softmax common-subexpression elimination

`benchmarks/softmax-cse/{7711,3983}/ablation.json` contains two independent seeds. Each seed includes same-input and distinct-input controls for three shapes, source-level statistics, PTX metadata, register counts, and replay samples. Corresponding generated PTX, CUDA trace files, the benchmark script, and the pre-optimization generator used for the baseline are alongside each JSON record.

## Qwen decode

`benchmarks/qwen-split-kv.json` and `qwen-grouped-attention.json` contain six repeated measurements for the two attention routes. The selected end-to-end case uses batch size one, an 8192-token prompt, 64 generated tokens, a fixed public model revision, shared Inductor prefill, and decode CUDA Graph replay. TPOT is wall-clock time after the first output token divided by the remaining output tokens, including greedy selection. The records include token-sequence agreement and teacher-forced logit error separately. The fixed-prefix kernel comparison and GPU model summary are in `baselines.json` and `gpu.csv`.

## Interpreting comparisons

The graph-partition and row-tile files report different comparison summaries because their harnesses capture different experiment designs. Check the record fields and protocol described with each result before comparing a metric across benchmark groups. Values apply to the exact recorded shape, model, device, and software versions.
