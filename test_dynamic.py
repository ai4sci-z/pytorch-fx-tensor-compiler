import torch

from check import block
from dynamic_backend import DynamicMiniCompiler, residual_rmsnorm as dynamic_block
from minicompiler import MiniCompiler


backend = MiniCompiler()
compiled = torch.compile(block, backend=backend, dynamic=True)
for rows in (8, 32, 128):
    x = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(compiled(x, residual, weight), block(x, residual, weight),
                               rtol=.02, atol=.125)
assert backend.matched == 0, backend.__dict__
assert backend.fallback >= 1, backend.__dict__


def inputs(rows, width, *, dtype=torch.bfloat16, transposed=False):
    shape = (width, rows) if transposed else (rows, width)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn(width, device="cuda", dtype=dtype)
    if transposed:
        return x.T, residual.T, weight
    return x, residual, weight


torch._dynamo.reset()
backend = DynamicMiniCompiler()
compiled = backend.compile_residual_rmsnorm(bucket_singleton=False)
for rows in (8, 32, 128, 8):
    args = inputs(rows, 2048)
    torch.testing.assert_close(compiled(*args), dynamic_block(*args), rtol=.02, atol=.125)
assert backend.compiles == 1, backend.__dict__
assert backend.triton_calls == 4 and backend.inductor_compiles == 0, backend.__dict__
for rows in (17, 19, 17):
    args = inputs(rows, 2048)
    torch.testing.assert_close(compiled(*args), dynamic_block(*args), rtol=.02, atol=.125)
assert backend.compiles == 1 and backend.inductor_compiles == 1, backend.__dict__
assert backend.inductor_calls == 3, backend.__dict__

for args in (inputs(8, 1536, transposed=True), inputs(8, 1536, dtype=torch.float32),
             inputs(8, 1024), inputs(8, 1536, dtype=torch.float16)):
    torch.testing.assert_close(compiled(*args), dynamic_block(*args), rtol=.02, atol=.125)
assert backend.triton_calls == 4 and backend.inductor_calls == 7, backend.__dict__

x, residual, weight = inputs(8, 1536)
x.requires_grad_()
output = compiled(x, residual, weight)
reference = dynamic_block(x, residual, weight)
torch.testing.assert_close(output, reference, rtol=.02, atol=.125)
torch.testing.assert_close(torch.autograd.grad(output.sum(), x)[0],
                           torch.autograd.grad(reference.sum(), x)[0], rtol=.02, atol=.125)
assert backend.triton_calls == 4 and backend.inductor_calls == 8, backend.__dict__
print("Dynamic Triton dispatch, deferred symbolic Inductor fallback, and input guards passed.")

torch._dynamo.reset()
backend = DynamicMiniCompiler()
compiled = backend.compile_residual_rmsnorm()
for rows in (1, 8, 32, 1):
    args = inputs(rows, 1536)
    actual = compiled(*args)
    assert actual.shape == args[0].shape
    torch.testing.assert_close(actual, dynamic_block(*args), rtol=.02, atol=.125)
assert backend.compiles == 1 and backend.triton_calls == 4, backend.__dict__
assert (1, 1536, 4) not in backend.triton_shapes, backend.triton_shapes

args = inputs(17, 1536)
torch.testing.assert_close(compiled(*args), dynamic_block(*args), rtol=.02, atol=.125)
assert backend.inductor_compiles == 1, backend.__dict__
print("Single-row input shares the dynamic graph and preserves output shape.")
