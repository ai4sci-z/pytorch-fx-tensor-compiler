import json
import time
import torch
from minicompiler import MiniCompiler


def block(x, residual, weight, eps=1e-5):
    y = x + residual
    variance = y.float().square().mean(dim=-1, keepdim=True)
    z = y * torch.rsqrt(variance + eps).to(y.dtype)
    return z * weight


def main():
    torch.manual_seed(5)
    backend = MiniCompiler()
    compiled = torch.compile(block, backend=backend, dynamic=False)
    native = torch.compile(block, dynamic=False)
    results = []
    for rows, width in [(1, 1024), (32, 4096), (256, 4096), (64, 8192)]:
        args = (torch.randn(rows, width, device="cuda", dtype=torch.bfloat16),
                torch.randn(rows, width, device="cuda", dtype=torch.bfloat16),
                torch.randn(width, device="cuda", dtype=torch.bfloat16))
        reference = block(*args)
        start = time.perf_counter()
        actual = compiled(*args)
        torch.cuda.synchronize()
        compile_seconds = time.perf_counter() - start
        torch.testing.assert_close(actual, reference, rtol=1e-2, atol=2e-2)
        native_result = native(*args)
        torch.testing.assert_close(native_result, reference, rtol=1e-2, atol=2e-2)
        def bench(fn):
            for _ in range(10): fn(*args)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100): fn(*args)
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / 100
        results.append({"shape": [rows, width], "compile_s": round(compile_seconds, 3),
                        "eager_ms": round(bench(block), 4),
                        "mini_ms": round(bench(compiled), 4),
                        "inductor_ms": round(bench(native), 4),
                        "max_abs_error": round((actual-reference).abs().max().item(), 6)})
    print(json.dumps({"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
                      "matched": backend.matched, "fallback": backend.fallback, "reasons": backend.reasons,
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
