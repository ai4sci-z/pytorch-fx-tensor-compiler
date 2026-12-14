import torch
from minicompiler import MiniCompiler


def unsupported(x):
    return torch.sin(x) + 2


def changed_semantics(x, residual, weight, eps=1e-5):
    y = x + residual
    variance = y.float().square().mean(dim=-1, keepdim=True)
    z = y * torch.rsqrt(variance + eps).to(y.dtype)
    return z * residual  # Same operator sequence; different input to final multiply.

for fn, args in (
    (unsupported, (torch.randn(128, device="cuda"),)),
    (changed_semantics, (torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16),
                         torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16),
                         torch.randn(4096, device="cuda", dtype=torch.bfloat16))),
):
    backend = MiniCompiler()
    compiled = torch.compile(fn, backend=backend, dynamic=False)
    torch.testing.assert_close(compiled(*args), fn(*args))
    assert backend.matched == 0 and backend.fallback == 1, backend.__dict__
print("both unsupported and semantic counterexample correctly fell back to Inductor")
