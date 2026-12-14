import torch
from check import block
from minicompiler import MiniCompiler

backend=MiniCompiler()
compiled=torch.compile(block,backend=backend,dynamic=False)
x=torch.randn(8,2048,device="cuda",dtype=torch.bfloat16,requires_grad=True)
r=torch.randn_like(x)
w=torch.randn(2048,device="cuda",dtype=torch.bfloat16)
out=compiled(x,r,w)
ref=block(x,r,w)
torch.testing.assert_close(out,ref,rtol=.02,atol=.125)
assert backend.matched==0 and backend.fallback>=1,backend.__dict__
print("requires_grad input fell back to Inductor")

# Reuse a frame previously compiled with ordinary tensors. The original ATen
# graph must propagate the dual tangent instead of running the Triton kernel.
torch._dynamo.reset()
backend = MiniCompiler()
compiled = torch.compile(block, backend=backend, dynamic=False, fullgraph=True)
x = x.detach()
compiled(x, r, w)
assert backend.matched == 1, backend.__dict__
with torch.autograd.forward_ad.dual_level():
    dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
    expected = torch.autograd.forward_ad.unpack_dual(block(dual, r, w))
    actual = torch.autograd.forward_ad.unpack_dual(compiled(dual, r, w))
    torch.testing.assert_close(actual.primal, expected.primal)
    torch.testing.assert_close(actual.tangent, expected.tangent)
    assert actual.tangent is not None
print("cached inference frame preserved the forward-mode tangent")
