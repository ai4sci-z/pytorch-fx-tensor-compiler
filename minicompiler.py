"""FX backend that lowers one exact residual + RMSNorm inference graph to Triton."""
import json
import math
import operator
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.fx._lazy_graph_module import _LazyGraphModule


@triton.jit
def _fused_norm(X, R, W, O, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < N
    x = tl.load(X + row * N + col, mask, other=0)
    r = tl.load(R + row * N + col, mask, other=0)
    w = tl.load(W + col, mask, other=0)
    y = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
    yf = y.to(tl.float32)
    variance = tl.sum(tl.where(mask, yf * yf, 0.0), 0) / N
    inv = tl.rsqrt(variance + EPS).to(x.dtype)
    z = (yf * inv.to(tl.float32)).to(x.dtype)
    out = (z.to(tl.float32) * w.to(tl.float32)).to(x.dtype)
    tl.store(O + row * N + col, out, mask)


def fused_norm(x, residual, weight, eps, warps=4):
    n = x.shape[-1]
    out = torch.empty_like(x)
    _fused_norm[(x.numel() // n,)](x, residual, weight, out, n, eps,
                                  BLOCK=triton.next_power_of_2(n), num_warps=warps)
    return out


def match_pattern(gm, *, ignored_placeholders=()):
    nodes = [node for node in gm.graph.nodes if node not in ignored_placeholders]
    if len(nodes) != 13:
        return None
    x, residual, weight = nodes[:3]
    output = nodes[-1]
    if not all(node.op == "placeholder" and not node.kwargs for node in (x, residual, weight)):
        return None
    if output.op != "output" or output.kwargs or output.args != ((nodes[-2],),):
        return None
    match = match_residual_norm(nodes[3:-1])
    if match is None or match[:3] != (x, residual, weight):
        return None
    return match[3]


def match_residual_norm(nodes):
    """Validate a contiguous residual RMSNorm region and its data dependencies."""
    if len(nodes) != 9:
        return None
    add, cast, square, mean, add_eps, rsqrt, cast_back, mul, mul_weight = nodes
    if len(add.args) != 2 or len(mul_weight.args) != 2:
        return None
    x, residual = add.args
    weight = mul_weight.args[1]
    if not all(isinstance(node, torch.fx.Node) and node.op == "placeholder"
               for node in (x, residual, weight)):
        return None
    if any(node.kwargs for node in nodes if node is not mean):
        return None
    if any(user not in nodes for node in nodes[:-1] for user in node.users):
        return None
    checks = (
        add.op == "call_function" and add.target == operator.add,
        cast.op == "call_method" and cast.target == "float" and cast.args == (add,),
        square.op == "call_method" and square.target == "square" and square.args == (cast,),
        mean.op == "call_method" and mean.target == "mean" and mean.args == (square,) and mean.kwargs == {"dim": -1, "keepdim": True},
        add_eps.op == "call_function" and add_eps.target == operator.add and len(add_eps.args) == 2 and add_eps.args[0] is mean,
        rsqrt.op == "call_function" and rsqrt.target == torch.rsqrt and rsqrt.args == (add_eps,),
        cast_back.op == "call_method" and cast_back.target == "to" and cast_back.args == (rsqrt, torch.bfloat16),
        mul.op == "call_function" and mul.target == operator.mul and mul.args == (add, cast_back),
        mul_weight.op == "call_function" and mul_weight.target == operator.mul and mul_weight.args == (mul, weight),
    )
    if not all(checks):
        return None
    eps = add_eps.args[1]
    return (x, residual, weight, eps) if supported_epsilon(eps) else None


def supported_epsilon(eps):
    # The kernel adds eps to the variance in FP32.
    return (type(eps) is float and math.isfinite(eps)
            and 2.0 ** -126 <= eps <= float.fromhex("0x1.fffffep+127"))


def supported_residual_layout(x, residual, weight):
    if not all(isinstance(t, torch.Tensor) and t.layout == torch.strided and not t.is_nested
               for t in (x, residual, weight)):
        return False
    return (
        x.is_cuda and x.ndim == 2
        and all(type(dim) is int for t in (x, residual, weight) for dim in t.shape)
        and 0 < x.shape[0] and 0 < x.shape[1] <= 8192
        and residual.shape == x.shape and weight.shape == (x.shape[1],)
        and all(
            t.device == x.device and t.dtype == torch.bfloat16
            and t.is_contiguous() and not t.is_neg() and not t.is_conj()
            and (not torch.is_grad_enabled() or not t.requires_grad)
            for t in (x, residual, weight)
        )
    )


def supported_inference_context():
    return not torch.is_autocast_enabled("cuda") and not forward_ad_active()


def forward_ad_active():
    return torch.autograd.forward_ad._current_level >= 0


def requires_eager_fx(inputs):
    # Dynamo guards the tensor dispatch keys, including Negative and Conjugate.
    # Inductor can ignore these lazy view flags when it reads the backing storage.
    return forward_ad_active() or any(
        isinstance(value, torch.Tensor) and (value.is_neg() or value.is_conj())
        for value in inputs
    )


def original_forward(gm):
    # Capture the generated method before another pass edits a lazy FX graph.
    _LazyGraphModule.force_recompile(gm)
    return gm.forward


def preserve_forward_ad(compiled, eager):
    # Dynamo can reuse a cached frame after a forward-AD level or lazy-view
    # dispatch-key change. Inductor can ignore logical tensor view state.
    def run(*args):
        return eager(*args) if requires_eager_fx(args) else compiled(*args)

    return run


class MiniCompiler:
    def __init__(self):
        self.policy = json.loads((Path(__file__).parent / "results" / "policy.json").read_text())["policy"]
        self.matched = 0
        self.fallback = 0
        self.reasons = []

    def __call__(self, gm, example_inputs):
        eager = original_forward(gm)
        if requires_eager_fx(example_inputs):
            self.fallback += 1
            self.reasons.append("eager FX for forward-mode AD or lazy view")
            return eager

        eps = match_pattern(gm)
        shapes_ok = len(example_inputs) == 3 and supported_residual_layout(*example_inputs)
        shape_key = (f"{example_inputs[0].shape[0]}x{example_inputs[0].shape[1]}"
                     if shapes_ok else None)
        warps = self.policy.get(shape_key)
        context_ok = supported_inference_context()
        if eps is not None and warps is not None and context_ok:
            self.matched += 1

            def run(x, residual, weight):
                with torch.cuda.device(x.device):
                    return (fused_norm(x, residual, weight, eps, warps),)

            return preserve_forward_ad(run, eager)
        self.fallback += 1
        self.reasons.append(
            f"pattern={eps is not None} shapes={shapes_ok} policy={warps is not None} "
            f"inference_context={context_ok}"
        )
        return preserve_forward_ad(torch._inductor.compile(gm, example_inputs), eager)
