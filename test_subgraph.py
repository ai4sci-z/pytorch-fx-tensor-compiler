import torch
from qwen_norm_backend import _match as match_qwen_norm
from subgraph_backend import SubgraphBackend


def larger_block(x,residual,weight,proj):
    y=x+residual
    variance=y.float().square().mean(dim=-1,keepdim=True)
    z=y*torch.rsqrt(variance+1e-6).to(y.dtype)
    norm=z*weight
    return torch.nn.functional.linear(norm,proj)


def counterexample(x,residual,weight,proj):
    y=x+residual
    variance=y.float().square().mean(dim=-1,keepdim=True)
    z=y*torch.rsqrt(variance+1e-6).to(y.dtype)
    norm=z*weight + y
    return torch.nn.functional.linear(norm,proj)


def intervening_mutation(x, residual, weight, proj):
    y = x + residual
    x.add_(4)
    variance = y.float().square().mean(dim=-1, keepdim=True)
    z = y * torch.rsqrt(variance + 1e-6).to(y.dtype)
    return torch.nn.functional.linear(z * weight, proj)


def run(fn,rows,expect_rewrite):
    torch._dynamo.reset()
    backend=SubgraphBackend()
    compiled=torch.compile(fn,backend=backend,dynamic=False)
    args=(torch.randn(rows,1536,device="cuda",dtype=torch.bfloat16),
          torch.randn(rows,1536,device="cuda",dtype=torch.bfloat16),
          torch.randn(1536,device="cuda",dtype=torch.bfloat16),
          torch.randn(512,1536,device="cuda",dtype=torch.bfloat16))
    ref=fn(*(arg.clone() for arg in args))
    got=compiled(*(arg.clone() for arg in args))
    native=torch.compile(fn,backend="inductor",dynamic=False)(*(arg.clone() for arg in args))
    for label,value in (("mini",got),("native",native)):
        diff=(value-ref).abs().float()
        bad=(diff > (.125+.02*ref.abs().float())).float().mean().item()
        print(label, "max",diff.max().item(),"mean",diff.mean().item(),"bad_frac",bad)
    if expect_rewrite:
        torch.testing.assert_close(got,ref,rtol=.02,atol=.125)
    else:
        torch.testing.assert_close(got,native,rtol=.02,atol=.125)
    assert (backend.rewritten>0)==expect_rewrite,backend.__dict__
    print(fn.__name__,rows,backend.__dict__)


def qwen_norm(x, weight):
    cast = x.to(torch.float32)
    variance = cast.pow(2).mean(-1, keepdim=True)
    return weight * (cast * torch.rsqrt(variance + 1e-6)).to(torch.bfloat16)


def qwen_norm_with_intervening_mutation(x, weight):
    cast = x.to(torch.float32)
    x.add_(4)
    variance = cast.pow(2).mean(-1, keepdim=True)
    return weight * (cast * torch.rsqrt(variance + 1e-6)).to(torch.bfloat16)


for fn, should_match in ((qwen_norm, True), (qwen_norm_with_intervening_mutation, False)):
    graph = torch.fx.symbolic_trace(fn)
    output = next(node for node in graph.graph.nodes if node.op == "output")
    assert (match_qwen_norm(output.args[0]) is not None) == should_match, fn.__name__

run(larger_block,8,True)
run(larger_block,128,False)
run(counterexample,8,False)
run(intervening_mutation, 8, False)
