"""CUDA Graph replay for a fixed-shape Qwen decode callable."""

import torch


class CudaGraphDecode:
    """Capture one decode step and its greedy argmax in a private graph pool.

    Construct in inference mode after prefill and before entering the token loop.
    Keep the cache and model tensor storage fixed for the life of the graph.
    The warmup advances the cache. Reset it and run prefill again before replay.
    Construct and replay on the same CUDA device and caller stream. Outputs
    alias the replay buffers until the next replay.
    """

    def __init__(self, decode, ids, position_ids, mask):
        inputs = (ids, position_ids, mask)
        device = ids.device
        if (not torch.is_inference_mode_enabled() or device.type != "cuda"
                or device.index != torch.cuda.current_device()
                or any(tensor.device != device or tensor.layout != torch.strided for tensor in inputs)):
            raise ValueError("Capture requires strided inputs on the current CUDA device in inference mode")
        # Retain the callable and its captured model state for the graph's lifetime.
        self._decode = decode
        self.inputs = tuple(tensor.clone() for tensor in inputs)
        self.device = device
        self.stream = torch.cuda.current_stream(device)
        self.graph = torch.cuda.CUDAGraph()

        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(self.stream)
        with torch.cuda.stream(capture_stream):
            decode(*self.inputs).argmax(dim=-1)

        with torch.cuda.graph(self.graph, stream=capture_stream):
            self.logits = decode(*self.inputs)
            self.tokens = self.logits.argmax(dim=-1)
        self.stream.wait_stream(capture_stream)

    def __call__(self, ids, position_ids, mask):
        if (not torch.is_inference_mode_enabled() or torch.cuda.current_device() != self.device.index
                or torch.cuda.current_stream(self.device) != self.stream):
            raise ValueError("Replay requires inference mode and the device and stream used for capture")
        inputs = (ids, position_ids, mask)
        if any(
            source.shape != target.shape or source.dtype != target.dtype
            or source.device != target.device or source.layout != target.layout
            for source, target in zip(inputs, self.inputs)
        ):
            raise ValueError("Replay input shape, dtype and device must match the capture")
        for source, target in zip(inputs, self.inputs):
            target.copy_(source)
        self.graph.replay()
        return self.logits, self.tokens
