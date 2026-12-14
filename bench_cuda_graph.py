import json
import torch
import torch._dynamo
import triton
from check import block
from minicompiler import MiniCompiler, fused_norm


def main():
    torch._dynamo.config.recompile_limit = 64
    torch.manual_seed(5)
    backend = MiniCompiler()
    mini = torch.compile(block, backend=backend, dynamic=False)
    native = torch.compile(block, dynamic=False)
    cases = []
    for rows, width in [(1, 1024), (32, 4096), (256, 4096), (64, 8192), (1024, 4096)]:
        x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        residual = torch.randn_like(x)
        weight = torch.randn(width, device="cuda", dtype=torch.bfloat16)
        args = (x, residual, weight)
        ref = block(*args)
        for fn in (mini, native):
            torch.testing.assert_close(fn(*args), ref, rtol=2e-2, atol=1.25e-1)
        torch.testing.assert_close(fused_norm(*args, 1e-5), ref, rtol=2e-2, atol=1.25e-1)
        timings = {}
        for name, fn in (("eager", block), ("inductor", native),
                         ("minicompiler", mini),
                         ("triton_kernel_wrapper", lambda: fused_norm(*args, 1e-5))):
            call = (lambda: fn(*args)) if name != "triton_kernel_wrapper" else fn
            timings[name] = round(triton.testing.do_bench_cudagraph(call, rep=100), 4)
        cases.append({"shape": [rows, width], "latency_ms": timings})
    print(json.dumps({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      "triton": triton.__version__, "matched": backend.matched,
                      "fallback": backend.fallback, "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
