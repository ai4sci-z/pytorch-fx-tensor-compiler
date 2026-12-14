"""Compile Qwen2.5 prefill and decode for inference."""

import torch

from qwen_projection_backend import QwenProjectionBackend


class QwenInferenceCompiler:
    """Compile a forward function closed over an eval-mode Qwen2.5 model.

    Move the model to CUDA and freeze its parameters before creating the compiler.
    The caller owns the KV cache, supplies the mask and positions, and calls
    prefill and decode in inference mode.
    """

    def __init__(self, model, *, fuse_qkv=True, grouped_attention=True,
                 split_kv=False, trace_attention=False):
        self.fuse_qkv = fuse_qkv
        self.backend = QwenProjectionBackend(
            model.model.layers, qkv=fuse_qkv, decode_only=True, decode_gemv=True,
            grouped_decode=grouped_attention, split_kv=split_kv, trace_attention=trace_attention,
        )

    def prepare_shared_storage(self):
        """Pack a newly loaded model in place before compiling or entering inference mode."""
        self.backend.prepare_shared_storage()

    def compile(self, forward):
        """Return (prefill, decode) callables with the signature of forward."""
        prefill = torch.compile(forward, backend="inductor", fullgraph=True, dynamic=False)
        decode = torch.compile(forward, backend=self.backend, fullgraph=True, dynamic=False)
        return prefill, decode
