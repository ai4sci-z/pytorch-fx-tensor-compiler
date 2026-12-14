"""Conservative FX subgraph rewrite followed by Inductor compilation."""
import json
from pathlib import Path

import torch
import triton

from minicompiler import (
    _fused_norm,
    match_residual_norm,
    original_forward,
    preserve_forward_ad,
    requires_eager_fx,
    supported_inference_context,
    supported_residual_layout,
)


@torch.library.triton_op("minicompiler::residual_rmsnorm", mutates_args={})
def residual_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                     eps: float, warps: int) -> torch.Tensor:
    n = x.shape[-1]
    out = torch.empty_like(x)
    torch.library.wrap_triton(_fused_norm)[(x.numel() // n,)](
        x, residual, weight, out, n, eps,
        BLOCK=triton.next_power_of_2(n), num_warps=warps)
    return out


class SubgraphBackend:
    def __init__(self):
        self.policy = json.loads((Path(__file__).parent / "results" / "policy.json").read_text())["policy"]
        self.rewritten = 0
        self.fallback = 0
        self.reasons = []

    def __call__(self, gm, example_inputs):
        eager = original_forward(gm)
        if requires_eager_fx(example_inputs):
            self.fallback += 1
            return eager
        if supported_inference_context() and self._rewrite(gm, example_inputs):
            self.rewritten += 1
        else:
            self.fallback += 1
        return preserve_forward_ad(torch._inductor.compile(gm, example_inputs), eager)

    def _rewrite(self, gm, example_inputs):
        nodes = list(gm.graph.nodes)
        placeholders = [node for node in nodes if node.op == "placeholder"]
        if len(placeholders) != len(example_inputs):
            return False
        values = dict(zip(placeholders, example_inputs))

        # This pass specializes placeholder metadata from graph entry. An earlier
        # operation might have changed that metadata through an alias.
        start = len(placeholders)
        region = nodes[start:start + 9]
        match = match_residual_norm(region)
        if match is None:
            return False
        x, residual, weight, eps = match
        xv, rv, wv = values[x], values[residual], values[weight]
        if not supported_residual_layout(xv, rv, wv):
            return False
        warps = self.policy.get(f"{xv.shape[0]}x{xv.shape[1]}")
        if warps is None:
            return False

        result = region[-1]
        with gm.graph.inserting_before(result):
            replacement = gm.graph.call_function(
                torch.ops.minicompiler.residual_rmsnorm.default,
                args=(x, residual, weight, eps, warps),
            )
        replacement.meta = result.meta.copy()
        result.replace_all_uses_with(replacement)
        for old in reversed(region):
            gm.graph.erase_node(old)
        gm.graph.lint()
        gm.recompile()
        return True
