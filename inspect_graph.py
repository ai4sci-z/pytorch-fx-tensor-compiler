import torch

def block(x, residual, weight, eps=1e-5):
    y = x + residual
    variance = y.float().square().mean(dim=-1, keepdim=True)
    z = y * torch.rsqrt(variance + eps).to(y.dtype)
    return z * weight

def inspect(gm, example_inputs):
    print(gm.code)
    for node in gm.graph.nodes:
        print(node.op, node.target, node.args)
    return gm.forward

if __name__ == "__main__":
    x = torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x)
    w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    f = torch.compile(block, backend=inspect, dynamic=True)
    y = f(x, r, w)
    print(y.shape, y.dtype)
