"""Pack Qwen decoder projections into larger GEMMs for frozen BF16 inference."""

import operator
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.fx import Graph, GraphModule, Node
from torch._guards import detect_fake_mode

from minicompiler import (original_forward, preserve_forward_ad, requires_eager_fx,
                          supported_inference_context)
from qwen_gemv import supports_gemv
from qwen_grouped_attention import rewrite_grouped_decode_sdpa


_VIEW_METHODS = {"view", "reshape", "transpose", "contiguous"}
_READ_ONLY_FUNCTIONS = {
    torch.cat, F.linear, F.scaled_dot_product_attention,
    operator.add, operator.getitem, operator.mul, operator.neg,
}


@dataclass(frozen=True)
class ProjectionGroup:
    layers: tuple

    @property
    def parameters(self):
        return tuple(layer.weight for layer in self.layers) + tuple(
            layer.bias for layer in self.layers if layer.bias is not None
        )


def _pack(group):
    weights = torch.cat([layer.weight for layer in group.layers], dim=0)
    biases = [layer.bias for layer in group.layers]
    return weights, torch.cat(biases, dim=0) if biases[0] is not None else None


def _read_only(node):
    if node.op == "call_method":
        return node.target in _VIEW_METHODS
    if node.op != "call_function" or node.kwargs.get("out") is not None:
        return False
    if node.target is F.silu:
        inplace = node.args[1] if len(node.args) == 2 else node.kwargs.get("inplace", False)
        return inplace is False
    return node.target in _READ_ONLY_FUNCTIONS


def _safe_projection_uses(projection):
    # A slice of a packed output can have padding between token rows. Follow
    # its Qwen consumers until a fresh linear output or a cache write's source.
    pending = [(projection, False)]
    checked = set()
    while pending:
        node, matching_layout = pending.pop()
        if (node, matching_layout) in checked:
            continue
        checked.add((node, matching_layout))
        for user in node.users:
            if user.op == "call_method" and user.target == "index_copy_":
                if len(user.args) == 4 and user.args[3] is node and user.args[0] is not node:
                    continue
                return False
            if not _read_only(user):
                return False
            if user.target is F.linear:
                if user.args[0] is node:
                    continue
                return False
            if user.op == "call_method":
                if user.args[0] is not node:
                    return False
                if user.target == "view" and len(user.args) == 2 and isinstance(user.args[1], torch.dtype):
                    return False
                if user.target == "view" and not matching_layout:
                    value = node.meta.get("example_value")
                    out = user.meta.get("example_value")
                    if not (
                        node is projection
                        and isinstance(value, torch.Tensor) and isinstance(out, torch.Tensor)
                        and out.ndim >= value.ndim
                        and all(type(dim) is int for dim in (*out.shape, *value.shape))
                        and out.shape[:value.ndim - 1] == value.shape[:-1]
                    ):
                        return False
                pending.append((user, matching_layout or user.target == "contiguous"))
            else:
                pending.append((user, False))
    return True


def _regular_frozen_parameter(param):
    return (
        type(param) is torch.nn.Parameter and not param.requires_grad
        and not torch.is_inference(param) and not param.is_neg()
        and param.layout == torch.strided and param.is_contiguous()
    )


def _owns_storage(param):
    return (
        param.storage_offset() == 0
        and param.untyped_storage().nbytes() == param.numel() * param.element_size()
    )


def _packable(group):
    weights = tuple(layer.weight for layer in group.layers)
    biases = tuple(layer.bias for layer in group.layers)
    if not all(_regular_frozen_parameter(param) for param in group.parameters):
        return False
    first = weights[0]
    return all(
        weight.shape == (layer.out_features, layer.in_features)
        and all(weight.shape)
        and weight.shape[1:] == first.shape[1:]
        and weight.dtype == first.dtype and weight.device == first.device
        and (bias is None if biases[0] is None else
             bias is not None and bias.shape == weight.shape[:1]
             and bias.dtype == first.dtype and bias.device == first.device)
        for layer, weight, bias in zip(group.layers, weights, biases)
    )


def _match(graph_nodes, node_indices, placeholders, indices, group, *, decode_only):
    if not _packable(group):
        return None
    expected = [id(param) for param in group.parameters]
    if len(set(expected)) != len(expected) or not all(key in indices for key in expected):
        return None
    versions = tuple(param._version for param in group.parameters)
    nodes = []
    for layer in group.layers:
        weight = placeholders[indices[id(layer.weight)]]
        bias = placeholders[indices[id(layer.bias)]] if layer.bias is not None else None
        if len(weight.users) != 1:
            return None
        node = next(iter(weight.users))
        if not (
            node.op == "call_function" and node.target is F.linear and not node.kwargs
            and len(node.args) == 3 and node.args[1:] == (weight, bias)
            and (bias is None or tuple(bias.users) == (node,))
        ):
            return None
        nodes.append(node)
    x = nodes[0].args[0]
    if not isinstance(x, Node) or any(node.args[0] is not x for node in nodes):
        return None
    positions = [node_indices[node] for node in nodes]
    if not all(_read_only(node) for node in graph_nodes[min(positions) + 1:max(positions)]):
        return None
    if not all(_safe_projection_uses(node) for node in nodes):
        return None
    xv = x.meta.get("example_value")
    if not (
        isinstance(xv, torch.Tensor) and xv.is_cuda and xv.dtype == torch.bfloat16
        and xv.ndim == 3 and all(type(dim) is int for dim in xv.shape)
        and 0 < xv.shape[0] * xv.shape[1] <= 2048 and xv.shape[-1] == 1536
        and (not decode_only or xv.shape[1] == 1)
        and group.layers[0].weight.device == xv.device
        and group.layers[0].weight.dtype == xv.dtype
    ):
        return None
    return nodes, tuple(indices[key] for key in expected), versions


def _storage_signature(tensor):
    # Keep a storage reference so a replacement cannot recycle its address
    # while a guarded packed copy is still live.
    return (tensor.untyped_storage(), tensor.storage_offset(), tensor.shape,
            tensor.stride(), tensor.dtype, tensor.is_neg())


class QwenProjectionBackend:
    """Compile the original module and pack its frozen projections once per version.

    Create after moving the decoder to its inference device and disabling gradients
    on its parameters. Copies are guarded by parameter version and storage.
    Update copied parameters through version-tracked PyTorch operations.
    Shared allocations observe in-place value updates.
    Recreate the backend after replacing parameters or moving the decoder.
    """

    def __init__(self, layer, *, qkv=True, gate_up=True, decode_only=False,
                 autotune_gemm=False, decode_gemv=False, grouped_decode=False,
                 split_kv=False, trace_attention=False):
        self.groups = []
        self.decode_only = decode_only
        self.autotune_gemm = autotune_gemm
        self.decode_gemv = decode_gemv
        self.grouped_decode = grouped_decode
        if split_kv and not grouped_decode:
            raise ValueError("Split-KV lowering requires the grouped attention pass")
        self.split_kv = split_kv
        self.attention_decisions = [] if trace_attention else None
        self.layers = tuple(layer) if isinstance(layer, torch.nn.ModuleList) else (layer,)
        for decoder in self.layers:
            attn, mlp = decoder.self_attn, decoder.mlp
            if qkv:
                self.groups.append(ProjectionGroup((attn.q_proj, attn.k_proj, attn.v_proj)))
            if gate_up:
                self.groups.append(ProjectionGroup((mlp.gate_proj, mlp.up_proj)))
        self.packed = {}
        self.shared_storage = {}
        self.rewrites_per_graph = []
        self.gemv_per_graph = []
        self.grouped_attention_per_graph = []
        self.pack_ms = []
        self.packed_bytes = []

    @torch.no_grad()
    def prepare_shared_storage(self):
        """Give each frozen parameter a view of its group's packed allocation.

        Run on a newly loaded model before compiling or handing its parameters
        to callers. Native linear, state_dict and in-place value updates still
        use the original Parameter objects. After moving the model or replacing
        parameters, construct and prepare a new backend.
        """
        if self.packed or self.rewrites_per_graph or len(self.shared_storage) == len(self.groups):
            raise ValueError("Prepare shared storage once before compiling")
        if torch.is_inference_mode_enabled():
            raise ValueError("Prepare shared storage before entering inference mode")
        if not all(_packable(group) for group in self.groups):
            raise ValueError("Packing requires compatible, contiguous, frozen projections")
        unprepared = [
            (index, group) for index, group in enumerate(self.groups)
            if index not in self.shared_storage
        ]
        parameters = [param for _, group in unprepared for param in group.parameters]
        storages = {param.untyped_storage() for param in parameters}
        projected = {id(param) for param in parameters}
        decoder_tensors = (
            tensor for layer in self.layers
            for tensor in (*layer.parameters(), *layer.buffers())
            if id(tensor) not in projected and tensor.layout == torch.strided
        )
        for index, (_, signatures) in self.shared_storage.items():
            if tuple(map(_storage_signature, self.groups[index].parameters)) != signatures:
                raise ValueError("A prepared projection changed before the retry")
        if (not all(_owns_storage(param) for param in parameters)
                or len(storages) != len(parameters)
                or any(tensor.untyped_storage() in storages for tensor in decoder_tensors)):
            raise ValueError("Projected parameters must have independent allocations")
        # Finish one allocation at a time. A retry can skip groups that
        # already point to their packed storage.
        storages.clear()
        for index, group in unprepared:
            weights, biases = _pack(group)
            offset = 0
            for layer in group.layers:
                section = slice(offset, offset + layer.out_features)
                layer.weight.set_(weights[section])
                if biases is not None:
                    layer.bias.set_(biases[section])
                offset = section.stop
            self.shared_storage[index] = (weights, biases), tuple(
                _storage_signature(param) for param in group.parameters
            )

    def __call__(self, gm, example_inputs):
        eager = original_forward(gm)
        decisions = None
        if self.attention_decisions is not None:
            decisions = []
            self.attention_decisions.append(decisions)
        eager_only = requires_eager_fx(example_inputs)
        if eager_only or torch.is_grad_enabled() or not supported_inference_context():
            self.rewrites_per_graph.append(0)
            self.gemv_per_graph.append(0)
            self.grouped_attention_per_graph.append(0)
            if eager_only:
                return eager
            return preserve_forward_ad(torch._inductor.compile(gm, example_inputs), eager)

        graph_nodes = tuple(gm.graph.nodes)
        node_indices = {node: i for i, node in enumerate(graph_nodes)}
        placeholders = [node for node in graph_nodes if node.op == "placeholder"]
        indices = {id(value): i for i, value in enumerate(example_inputs)}
        fake_mode = detect_fake_mode(example_inputs)
        matches = []
        claimed_sites = set()
        if fake_mode is not None and len(placeholders) == len(example_inputs):
            for index, group in enumerate(self.groups):
                shared = self.shared_storage.get(index)
                if shared is not None and (
                    not _packable(group) or tuple(map(_storage_signature, group.parameters)) != shared[1]
                ):
                    continue
                match = _match(graph_nodes, node_indices, placeholders, indices, group,
                               decode_only=self.decode_only)
                if match is not None and claimed_sites.isdisjoint(match[0]):
                    matches.append((index, group, match))
                    claimed_sites.update(match[0])
        self.rewrites_per_graph.append(len(matches))
        if not matches and not self.grouped_decode:
            self.gemv_per_graph.append(0)
            self.grouped_attention_per_graph.append(0)
            return preserve_forward_ad(torch._inductor.compile(gm, example_inputs), eager)

        graph = Graph()
        copied = {}
        result = graph.graph_copy(gm.graph, copied)
        graph.output(result)
        grouped_count = 0
        if self.grouped_decode:
            grouped_count = rewrite_grouped_decode_sdpa(
                graph, graph_nodes, copied, split_kv=self.split_kv, decisions=decisions,
            )
        self.grouped_attention_per_graph.append(grouped_count)
        if not matches and not grouped_count:
            self.gemv_per_graph.append(0)
            return preserve_forward_ad(torch._inductor.compile(gm, example_inputs), eager)
        gemv_count = 0
        if self.decode_gemv:
            for node in graph_nodes:
                if node in claimed_sites:
                    continue
                if node.op != "call_function" or node.target is not F.linear or node.kwargs:
                    continue
                if len(node.args) == 3 and node.args[2] is None:
                    x, weight, _ = node.args
                    if isinstance(x, Node) and isinstance(weight, Node) and supports_gemv(
                        x.meta.get("example_value"), weight.meta.get("example_value"), None,
                    ):
                        copied[node].target = torch.ops.minicompiler.qwen_gemv.default
                        gemv_count += 1
        first_operation = next(node for node in graph.nodes if node.op != "placeholder")
        packed_inputs = []
        guards = []
        shared_guards = []
        for group_index, group, (nodes, positions, versions) in matches:
            parameters = group.parameters
            cached = self.packed.get(group_index)
            shared = self.shared_storage.get(group_index)
            signatures = tuple(map(_storage_signature, parameters))
            if shared is not None:
                packed = shared[0]
                shared_guards.extend(zip(positions, parameters, signatures))
            elif cached is None or cached[:2] != (versions, signatures) or any(
                previous is not current for previous, current in zip(cached[2], parameters)
            ):
                torch.cuda.synchronize(parameters[0].device)
                started = time.perf_counter()
                packed = _pack(group)
                torch.cuda.synchronize(parameters[0].device)
                self.pack_ms.append((time.perf_counter() - started) * 1000)
                self.packed_bytes.append(sum(t.numel() * t.element_size() for t in packed if t is not None))
                self.packed[group_index] = versions, signatures, parameters, packed
            else:
                packed = cached[3]
            with graph.inserting_before(first_operation):
                weight = graph.placeholder(f"packed_weight_{group_index}")
                bias = None if packed[1] is None else graph.placeholder(f"packed_bias_{group_index}")
            packed_inputs.extend(tensor for tensor in packed if tensor is not None)

            rewrite_sites = {copied[node] for node in nodes}
            first_site = next(node for node in graph.nodes if node in rewrite_sites)
            x_node = nodes[0].args[0]
            linear = F.linear
            if self.decode_gemv and supports_gemv(x_node.meta.get("example_value"), *packed):
                linear = torch.ops.minicompiler.qwen_gemv.default
                gemv_count += 1
            with graph.inserting_before(first_site):
                combined = graph.call_function(linear, args=(copied[x_node], weight, bias))
            offset = 0
            for original, layer in zip(nodes, group.layers):
                node = copied[original]
                with graph.inserting_before(node):
                    out = graph.call_function(
                        operator.getitem, args=(combined, (..., slice(offset, offset + layer.out_features)))
                    )
                node.replace_all_uses_with(out)
                graph.erase_node(node)
                offset += layer.out_features
            if shared is None:
                guards.extend(zip(positions, parameters, versions, signatures))

        kept = []
        shared_positions = {index for index, _, _ in shared_guards}
        for index, placeholder in enumerate(placeholders):
            node = copied[placeholder]
            if index in shared_positions and not node.users:
                graph.erase_node(node)
            else:
                kept.append(index)

        rewritten = GraphModule(gm, graph)
        rewritten.graph.lint()
        self.gemv_per_graph.append(gemv_count)
        # The new inputs belong to this backend and have fixed weight shapes.
        # Fakeify just these tensors to avoid introducing Dynamo guard sources
        # for new parameters, while preserving symbols on the original inputs.
        static_weights = [fake_mode.from_tensor(tensor, static_shapes=True) for tensor in packed_inputs]
        options = {"max_autotune_gemm": True} if self.autotune_gemm else None
        compiled = torch._inductor.compile(
            rewritten, [*(example_inputs[i] for i in kept), *static_weights], options=options,
        )

        # Preserve the original graph for inputs that fail the packing guards.
        def run(*args):
            if not torch.is_grad_enabled() and supported_inference_context() and all(
                args[index] is param and not param.requires_grad and param._version == version
                and _storage_signature(param) == signature
                for index, param, version, signature in guards
            ) and all(
                args[index] is param and not param.requires_grad and _storage_signature(param) == signature
                for index, param, signature in shared_guards
            ):
                return compiled(*(args[i] for i in kept), *packed_inputs)
            return gm.forward(*args)

        return preserve_forward_ad(run, eager)
