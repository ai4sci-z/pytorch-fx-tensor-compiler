import torch
from check import block
from minicompiler import MiniCompiler

backend = MiniCompiler()
compiled = torch.compile(block, backend=backend, dynamic=False)
for rows, width, use_mini in [(8,2048,True), (512,4096,True), (8,1024,False), (128,8192,False)]:
    args = (torch.randn(rows,width,device="cuda",dtype=torch.bfloat16),
            torch.randn(rows,width,device="cuda",dtype=torch.bfloat16),
            torch.randn(width,device="cuda",dtype=torch.bfloat16))
    before = (backend.matched, backend.fallback)
    torch.testing.assert_close(compiled(*args), block(*args), rtol=.02, atol=.125)
    after = (backend.matched, backend.fallback)
    assert after == (before[0]+int(use_mini),before[1]+int(not use_mini)), (rows,width,after,before)
    path = "Triton" if use_mini else "Inductor fallback"
    print(f"{rows}x{width}: {path}")


def check_autocast_fallback(x, residual, weight):
    torch._dynamo.reset()
    backend = MiniCompiler()
    compiled = torch.compile(block, backend=backend, dynamic=False, fullgraph=True)
    torch.testing.assert_close(compiled(x, residual, weight), block(x, residual, weight),
                               rtol=.02, atol=.125)
    assert backend.matched == 0 and backend.fallback == 1, backend.reasons
    assert backend.reasons[-1].endswith("inference_context=False"), backend.reasons
    print("CUDA autocast: Inductor fallback")


x = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16)
residual = torch.randn_like(x)
weight = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
torch._dynamo.reset()
backend = MiniCompiler()
compiled = torch.compile(block, backend=backend, dynamic=False, fullgraph=True)
torch.testing.assert_close(compiled(x, residual, weight), block(x, residual, weight),
                           rtol=.02, atol=.125)
negative = torch._neg_view(x)
torch.testing.assert_close(compiled(negative, residual, weight), block(negative, residual, weight))
assert (backend.matched, backend.fallback) == (1, 1), backend.reasons
assert "lazy view" in backend.reasons[-1], backend.reasons
print("lazy negative view: eager FX fallback")

with torch.autocast("cuda", dtype=torch.bfloat16):
    check_autocast_fallback(x, residual, weight)
