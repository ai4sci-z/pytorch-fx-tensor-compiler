"""Dispatch a symbolic residual RMSNorm graph using guarded runtime shapes."""

from threading import Lock

import torch
from torch.nn import functional as F

from minicompiler import (MiniCompiler, fused_norm, match_pattern, requires_eager_fx,
                          original_forward, supported_inference_context,
                          supported_residual_layout)


SINGLETON_SHAPE = (1, 1536)
BUCKET_ROWS = 8


def residual_rmsnorm(x, residual, weight):
    y = x + residual
    variance = y.float().square().mean(dim=-1, keepdim=True)
    return (y * torch.rsqrt(variance + 1e-6).to(y.dtype)) * weight


class DynamicMiniCompiler(MiniCompiler):
    def __init__(self):
        super().__init__()
        self.compiles = 0
        self.fallback_compiles = 0
        self.inductor_compiles = 0
        self.triton_calls = 0
        self.inductor_calls = 0
        self.triton_shapes = set()

    def compile_residual_rmsnorm(self, *, bucket_singleton=True):
        """Compile the row-independent residual RMSNorm operation."""
        compiled = torch.compile(residual_rmsnorm, backend=self, dynamic=True, fullgraph=True)
        if not bucket_singleton:
            return compiled

        def run(x, residual, weight):
            if (supported_inference_context() and supported_residual_layout(x, residual, weight)
                    and x.shape == SINGLETON_SHAPE):
                # Pad before Dynamo so the single row reuses the non-singleton graph.
                pad = (0, 0, 0, BUCKET_ROWS - SINGLETON_SHAPE[0])
                return compiled(F.pad(x, pad), F.pad(residual, pad), weight)[:1]
            return compiled(x, residual, weight)

        return run

    def __call__(self, gm, example_inputs):
        self.compiles += 1
        eager = original_forward(gm)
        placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
        ignored = {
            node for node, value in zip(placeholders, example_inputs)
            if isinstance(value, torch.SymInt) and not node.users
        }
        positions = tuple(i for i, node in enumerate(placeholders) if node not in ignored)
        eps = match_pattern(gm, ignored_placeholders=ignored)
        dispatch = (eps is not None and len(placeholders) == len(example_inputs)
                    and all(isinstance(example_inputs[i], torch.Tensor) for i in positions))
        if dispatch:
            self.matched += 1
        else:
            self.fallback += 1
            self.reasons.append("unsupported FX graph")

            fallback = eager if requires_eager_fx(example_inputs) else self._compile_inductor(gm, example_inputs)

            def run_inductor(*args):
                self.inductor_calls += 1
                return eager(*args) if requires_eager_fx(args) else fallback(*args)

            return run_inductor

        # Give the deferred fallback its own Dynamo guards. Inductor can add shape
        # constraints during lowering that the outer compiled frame never saw.
        fallback = None
        fallback_lock = Lock()

        def run(*args):
            nonlocal fallback
            x, residual, weight = (args[i] for i in positions)
            if requires_eager_fx(args):
                self.inductor_calls += 1
                return eager(*args)
            if supported_residual_layout(x, residual, weight) and supported_inference_context():
                rows, width = x.shape
                warps = self.policy.get(f"{rows}x{width}")
                if warps is not None:
                    self.triton_calls += 1
                    self.triton_shapes.add((rows, width, warps))
                    with torch.cuda.device(x.device):
                        return (fused_norm(x, residual, weight, eps, warps),)

            if fallback is None:
                with fallback_lock:
                    if fallback is None:
                        fallback_graph = torch.fx.GraphModule(gm, gm.graph)
                        fallback = torch.compile(fallback_graph, backend=self._compile_deferred,
                                                 dynamic=True, fullgraph=True)
            self.inductor_calls += 1
            return fallback(*args)

        return run

    def _compile_deferred(self, gm, example_inputs):
        self.fallback_compiles += 1
        return self._compile_inductor(gm, example_inputs)

    def _compile_inductor(self, gm, example_inputs):
        self.inductor_compiles += 1
        return torch._inductor.compile(gm, example_inputs)
