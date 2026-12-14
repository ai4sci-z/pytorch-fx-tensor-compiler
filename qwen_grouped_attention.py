"""Remove repeated KV heads in fixed-shape, masked Qwen decoding."""

import operator

import torch
import torch.nn.functional as F
from torch.fx import Node

from qwen_split_attention import split_gqa_attention, supports_split_gqa


def grouped_decode_sdpa(query, key, value, mask, scale):
    # With one query token and a mask shared across heads, six query rows
    # in each KV group are equivalent to six separate query heads.
    batch = query.shape[0]
    queries = query.reshape(batch, 2, 6, 128)
    result = F.scaled_dot_product_attention(queries, key, value, attn_mask=mask, scale=scale)
    return result.reshape(batch, 12, 1, 128)


def _repeat_source(node, expected_shape):
    if not isinstance(node, Node) or node.op != "call_method" or node.target != "reshape":
        return None
    batch, _, length, width = expected_shape
    if node.kwargs or node.args[1:] != (batch, 12, length, width):
        return None
    expanded = node.args[0]
    if (not isinstance(expanded, Node) or expanded.op != "call_method"
            or expanded.target != "expand" or expanded.kwargs
            or expanded.args[1:] != (batch, 2, 6, length, width)):
        return None
    source = expanded.args[0]
    if (not isinstance(source, Node) or source.op != "call_function"
            or source.target != operator.getitem or source.kwargs
            or len(source.args) != 2 or source.args[1] != (
                slice(None), slice(None), None, slice(None), slice(None),
            )):
        return None
    key_or_value = source.args[0]
    tensor = _example(key_or_value)
    if tensor is None or tensor.shape != expected_shape or tensor.stride(-1) != 1:
        return None
    return key_or_value, (source, expanded, node)


def _example(node):
    tensor = node.meta.get("example_value") if isinstance(node, Node) else None
    if (isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided and tensor.is_cuda and not tensor.is_neg()
            and all(type(size) is int for size in tensor.shape)):
        return tensor
    return None


def _match_attention(node):
    if (node.op != "call_function" or node.target is not F.scaled_dot_product_attention
            or len(node.args) != 3):
        return None, "unsupported_call"
    options = node.kwargs
    if (set(options) != {"attn_mask", "dropout_p", "scale", "is_causal"}
            or options["dropout_p"] != 0.0 or options["is_causal"] is not False
            or options["scale"] != 128 ** -0.5):
        return None, "unsupported_sdpa_options"
    query, repeated_key, repeated_value = node.args
    query_tensor = _example(query)
    mask = options["attn_mask"]
    mask_tensor = _example(mask)
    if (query_tensor is None or query_tensor.ndim != 4 or query_tensor.shape[1:] != (12, 1, 128)
            or query_tensor.dtype != torch.bfloat16 or query_tensor.stride(-1) != 1
            or mask_tensor is None or mask_tensor.ndim != 4 or mask_tensor.dtype != torch.bool
            or mask_tensor.device != query_tensor.device or not mask_tensor.is_contiguous()):
        return None, "unsupported_query_or_mask_metadata"
    batch, length = query_tensor.shape[0], mask_tensor.shape[-1]
    if mask_tensor.shape != (1, 1, 1, length):
        return None, "mask_not_shared"
    expected_shape = (batch, 2, length, 128)
    key_repeat = _repeat_source(repeated_key, expected_shape)
    value_repeat = _repeat_source(repeated_value, expected_shape)
    if key_repeat is None or value_repeat is None:
        return None, "unsupported_kv_repeat"
    key, key_chain = key_repeat
    value, value_chain = value_repeat
    for tensor in map(_example, (key, value)):
        if tensor is None or tensor.device != query_tensor.device or tensor.dtype != query_tensor.dtype:
            return None, "incompatible_kv_dtype_or_device"
    return ((query, key, value, mask, options["scale"]), key_chain + value_chain), None


def match_grouped_decode_sdpa(node):
    match, _ = _match_attention(node)
    if match is None:
        return None
    query, _, _, mask, _ = match[0]
    return match if grouped_decode_shape(_example(query).shape[0], _example(mask).shape[-1]) else None


def grouped_decode_shape(batch, capacity):
    return (batch == 1 and capacity >= 2048) or (batch in (8, 32) and capacity >= 257)


def rewrite_grouped_decode_sdpa(graph, graph_nodes, copied, *, split_kv=False, decisions=None):
    count = 0
    positions = {node: index for index, node in enumerate(graph_nodes)}
    for node in graph_nodes:
        if node.op != "call_function" or node.target is not F.scaled_dot_product_attention:
            continue
        decision = {"node": node.name, "lowering": "original"}
        if decisions is not None:
            decisions.append(decision)
        match, reason = _match_attention(node)
        if match is None:
            decision["reason"] = reason
            continue
        (query, key, value, mask, scale), repeat_nodes = match
        first = min(positions[repeat] for repeat in repeat_nodes)
        # A repeated tensor can own a copy of its data. Do not bypass
        # that copy if another operation could mutate the underlying KV.
        if set(graph_nodes[first:positions[node]]) != set(repeat_nodes):
            decision["reason"] = "intervening_operation"
            continue
        batch, capacity = _example(query).shape[0], _example(mask).shape[-1]
        decision.update(batch=batch, capacity=capacity)
        use_split = (
            split_kv and batch == 1 and 2048 <= capacity <= 16511
            and supports_split_gqa(*map(_example, (query, key, value, mask)), scale)
        )
        if not use_split and not grouped_decode_shape(batch, capacity):
            decision["reason"] = "outside_shape_policy"
            continue
        rewritten = copied[node]
        rewritten.target = split_gqa_attention if use_split else grouped_decode_sdpa
        rewritten.args = (copied[query], copied[key], copied[value], copied[mask], scale)
        rewritten.kwargs = {"split_size": 64} if use_split else {}
        decision.update(
            lowering="triton_split_kv" if use_split else "grouped_sdpa",
            reason="matched_static_decode",
        )
        if decisions is not None:
            decision["before"] = [original.format_node() for original in (*repeat_nodes, node)]
            decision["after"] = rewritten.format_node()
        for original in reversed(graph_nodes[first:positions[node]]):
            repeat = copied[original]
            if not repeat.users:
                graph.erase_node(repeat)
        count += 1
    return count
