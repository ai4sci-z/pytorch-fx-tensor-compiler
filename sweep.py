import argparse
import json
import os
import time
import torch
import triton
from check import block
from minicompiler import _fused_norm

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, required=True)
parser.add_argument("--width", type=int, required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()
assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
torch._dynamo.config.recompile_limit = 64
native = torch.compile(block, dynamic=False)
results = []
for rows in (1, 8, 32, 128, 512, 1024):
    x = torch.randn(rows, args.width, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x)
    w = torch.randn(args.width, device="cuda", dtype=torch.bfloat16)
    ref = block(x, r, w)
    native_out = native(x, r, w)
    torch.testing.assert_close(native_out, ref, rtol=0.02, atol=0.125)
    timings = {"inductor": round(triton.testing.do_bench_cudagraph(lambda: native(x, r, w), rep=50), 6)}
    for warps in (4, 8, 16):
        out = torch.empty_like(x)
        def call():
            _fused_norm[(rows,)](x, r, w, out, args.width, 1e-5,
                                 BLOCK=triton.next_power_of_2(args.width), num_warps=warps)
        try:
            call()
            torch.testing.assert_close(out, ref, rtol=0.02, atol=0.125)
            timings[f"triton_w{warps}"] = round(triton.testing.do_bench_cudagraph(call, rep=50), 6)
        except Exception as exc:
            timings[f"triton_w{warps}_error"] = str(exc)[:250]
    results.append({"rows": rows, "width": args.width, "latency_ms": timings})
    print(json.dumps(results[-1]), flush=True)
record = {"gpu_index": args.gpu, "gpu_name": torch.cuda.get_device_name(0),
          "torch": torch.__version__, "triton": triton.__version__,
          "rows": results, "created_unix": time.time()}
with open(args.out, "w") as f:
    json.dump(record, f, indent=2)
