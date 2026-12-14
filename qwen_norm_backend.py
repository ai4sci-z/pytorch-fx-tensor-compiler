"""Lower the RMSNorm decomposition used by Qwen2 to Triton."""

import operator

import torch
import triton
import triton.language as tl
from torch.fx import Node

from minicompiler import (
    original_forward,
    preserve_forward_ad,
    requires_eager_fx,
    supported_epsilon,
    supported_inference_context,
)


@triton.jit
def _qwen_norm(X, W, Y, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < N
    x = tl.load(X + row * N + col, valid, other=0).to(tl.float32)
    weight = tl.load(W + col, valid, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / N + EPS)
    normalized = (x * inv).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row * N + col, normalized * weight, valid)


@torch.library.triton_op("minicompiler::qwen_norm", mutates_args={})
def qwen_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    width = x.shape[-1]
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    torch.library.wrap_triton(_qwen_norm)[(x.numel() // width,)](
        x.contiguous(), weight.contiguous(), out, width, eps,
        BLOCK=triton.next_power_of_2(width), num_warps=4,
    )
    return out


def _is_call(node, op, target, args=None, kwargs=None):
    return (
        isinstance(node, Node) and node.op == op and node.target == target
        and (args is None or node.args == args)
        and node.kwargs == ({} if kwargs is None else kwargs)
    )


def _match(weighted):
    """Walk backward from Qwen's weight multiply and validate every edge."""
    if not _is_call(weighted, "call_function", operator.mul) or len(weighted.args) != 2:
        return None
    weight, back = weighted.args
    if not isinstance(weight, Node) or weight.op != "placeholder":
        return None
    if not _is_call(back, "call_method", "to") or len(back.args) != 2 or back.args[1] != torch.bfloat16:
        return None
    normalized = back.args[0]
    if not _is_call(normalized, "call_function", operator.mul) or len(normalized.args) != 2:
        return None
    cast, rsqrt = normalized.args
    if not _is_call(cast, "call_method", "to") or len(cast.args) != 2 or cast.args[1] != torch.float32:
        return None
    if not _is_call(rsqrt, "call_function", torch.rsqrt) or len(rsqrt.args) != 1:
        return None
    add = rsqrt.args[0]
    if not _is_call(add, "call_function", operator.add) or len(add.args) != 2:
        return None
    mean, eps = add.args
    if not supported_epsilon(eps):
        return None
    if not _is_call(mean, "call_method", "mean", kwargs={"keepdim": True}):
        return None
    if len(mean.args) != 2 or mean.args[1] != -1:
        return None
    power = mean.args[0]
    if not _is_call(power, "call_method", "pow", args=(cast, 2)):
        return None
    x = cast.args[0]
    if not isinstance(x, Node):
        return None
    chain = (weighted, back, normalized, rsqrt, add, mean, power, cast)
    # Moving the input read to the final multiply is safe only if no other
    # operation can mutate the input or an alias between the original reads.
    if any(later.prev is not earlier for later, earlier in zip(chain, chain[1:])):
        return None
    if any(any(user not in chain for user in node.users) for node in chain[1:]):
        return None
    return x, weight, eps, chain


class QwenNormBackend:
    """Replace both norms inside a static BF16 decoder graph in inference mode."""

    def __init__(self):
        self.rewrites_per_graph = []

    def __call__(self, gm, example_inputs):
        eager = original_forward(gm)
        if requires_eager_fx(example_inputs):
            self.rewrites_per_graph.append(0)
            return eager

        count = 0
        if not torch.is_grad_enabled() and supported_inference_context():
            for node in list(gm.graph.nodes):
                match = _match(node)
                if match is None:
                    continue
                x, weight, eps, chain = match
                xv = x.meta.get("example_value")
                wv = weight.meta.get("example_value")
                if not _supported(xv, wv):
                    continue
                with gm.graph.inserting_before(node):
                    lowered = gm.graph.call_function(
                        torch.ops.minicompiler.qwen_norm.default, args=(x, weight, eps),
                    )
                lowered.meta = node.meta.copy()
                node.replace_all_uses_with(lowered)
                for dead in chain:
                    gm.graph.erase_node(dead)
                count += 1
        if count:
            gm.graph.lint()
            gm.recompile()
        self.rewrites_per_graph.append(count)
        return preserve_forward_ad(torch._inductor.compile(gm, example_inputs), eager)


def _supported(x, weight):
    return (
        isinstance(x, torch.Tensor) and isinstance(weight, torch.Tensor)
        and x.is_cuda and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.layout == weight.layout == torch.strided
        and not (x.is_nested or weight.is_nested)
        and x.ndim == 3 and all(type(dim) is int for dim in (*x.shape, *weight.shape))
        and 0 < x.shape[0] * x.shape[1] <= 2048
        and x.shape[-1] == 1536 and weight.shape == (1536,)
        and x.is_contiguous() and weight.is_contiguous()
        and not (x.is_neg() or x.is_conj() or weight.is_neg() or weight.is_conj())
    )
