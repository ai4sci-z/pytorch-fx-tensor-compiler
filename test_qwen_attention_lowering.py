"""Verify attention lowering and fallback against the original FX graph on CUDA."""

import operator

import torch
import torch.nn.functional as F
from torch.fx import Graph, GraphModule

from qwen_grouped_attention import rewrite_grouped_decode_sdpa


SCALE = 128 ** -0.5


def build_case(batch, capacity, *, per_head=False, mutation=False, live_repeat=False):
    q = torch.randn((batch, 12, 1, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((batch, 2, capacity, 128), device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    allowed = torch.arange(capacity, device=q.device) % 3 != 0
    mask = allowed.view(1, 1, 1, capacity)
    if per_head:
        mask = mask.repeat(1, 12, 1, 1)
        mask[:, 1] = ~mask[:, 1]

    graph = Graph()
    inputs = []
    for name, value in zip(("query", "key", "value", "mask"), (q, k, v, mask)):
        placeholder = graph.placeholder(name)
        placeholder.meta["example_value"] = value
        inputs.append(placeholder)
    query, key, value, mask_node = inputs

    def repeat(source):
        rank_five = graph.call_function(operator.getitem, (
            source, (slice(None), slice(None), None, slice(None), slice(None)),
        ))
        expanded = graph.call_method("expand", (rank_five, batch, 2, 6, capacity, 128))
        return graph.call_method("reshape", (expanded, batch, 12, capacity, 128))

    repeated_key, repeated_value = repeat(key), repeat(value)
    if mutation:
        graph.call_method("zero_", (key,))
    attention = graph.call_function(F.scaled_dot_product_attention, (query, repeated_key, repeated_value), {
        "attn_mask": mask_node, "dropout_p": 0.0, "scale": SCALE, "is_causal": False,
    })
    graph.output((attention, repeated_key) if live_repeat else attention)
    return GraphModule({}, graph), (q, k, v, mask)


def check_case(batch, capacity, expected, reason, *, split=True, **options):
    original, inputs = build_case(batch, capacity, **options)
    original_ir = str(original.graph)
    rewritten = Graph()
    copied = {}
    rewritten.output(rewritten.graph_copy(original.graph, copied))
    decisions = []
    count = rewrite_grouped_decode_sdpa(
        rewritten, tuple(original.graph.nodes), copied, split_kv=split, decisions=decisions,
    )
    assert str(original.graph) == original_ir
    assert count == int(expected != "original"), decisions
    assert len(decisions) == 1, decisions
    assert (decisions[0]["lowering"], decisions[0]["reason"]) == (expected, reason), decisions
    rewritten.lint()
    candidate = GraphModule({}, rewritten)
    repeat_count = sum(node.target == "expand" for node in rewritten.nodes)
    expected_repeats = 2 if expected == "original" else int(options.get("live_repeat", False))
    assert repeat_count == expected_repeats, rewritten
    reference = original(*(tensor.clone() for tensor in inputs))
    actual = candidate(*inputs)
    if expected == "original":
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, reference, rtol=.02, atol=.003)


@torch.inference_mode()
def main():
    torch.manual_seed(741)
    check_case(1, 2051, "triton_split_kv", "matched_static_decode")
    check_case(1, 2051, "grouped_sdpa", "matched_static_decode", split=False)
    check_case(8, 513, "grouped_sdpa", "matched_static_decode", live_repeat=True)
    check_case(1, 513, "original", "outside_shape_policy")
    check_case(1, 2051, "original", "mask_not_shared", per_head=True)
    check_case(1, 2051, "original", "intervening_operation", mutation=True)
    print("Attention lowering, live uses, and conservative fallback passed")


if __name__ == "__main__":
    main()
