import argparse
import json
import os
import random
import statistics
import time
import torch
import triton
from check import block
from minicompiler import _fused_norm

p = argparse.ArgumentParser()
p.add_argument("--gpu", type=int, required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(a.gpu)
torch._dynamo.config.recompile_limit = 128
torch.set_num_threads(2)
random.seed(5 + a.gpu)
rows_list = (8, 32, 128, 512, 1024)
widths = (1024, 2048, 4096, 8192)
native = torch.compile(block, dynamic=False)
records = []
for width in widths:
    for rows in rows_list:
        x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        r = torch.randn_like(x)
        w = torch.randn(width, device="cuda", dtype=torch.bfloat16)
        ref = block(x, r, w)
        torch.testing.assert_close(native(x, r, w), ref, rtol=0.02, atol=0.125)
        out = torch.empty_like(x)
        calls = {"inductor": lambda: native(x, r, w)}
        for warps in (4, 8, 16):
            def kernel(warps=warps):
                _fused_norm[(rows,)](x, r, w, out, width, 1e-5,
                                     BLOCK=triton.next_power_of_2(width), num_warps=warps)
            kernel()
            torch.testing.assert_close(out, ref, rtol=0.02, atol=0.125)
            calls[f"triton_w{warps}"] = kernel
        samples = {name: [] for name in calls}
        for trial in range(3):
            order = list(calls)
            random.shuffle(order)
            for name in order:
                samples[name].append(triton.testing.do_bench_cudagraph(calls[name], rep=30))
        medians = {name: round(statistics.median(values), 6) for name, values in samples.items()}
        records.append({"rows": rows, "width": width, "median_ms": medians,
                        "samples_ms": {k: [round(v, 6) for v in vals] for k, vals in samples.items()}})
        print(f"gpu={a.gpu} shape={rows}x{width} done", flush=True)
with open(a.out, "w") as f:
    json.dump({"gpu": a.gpu, "gpu_name": torch.cuda.get_device_name(),
               "torch": torch.__version__, "triton": triton.__version__,
               "time_unix": time.time(), "records": records}, f, indent=2)
