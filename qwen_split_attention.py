"""Split the static Qwen decode cache across Triton programs."""

import math

import torch
import triton
import triton.language as tl


_HEADS = 12
_KV_HEADS = 2
_HEADS_PER_GROUP = 6
_HEAD_DIM = 128
_SPLIT_SIZES = (64, 128, 256)
_MAX_CAPACITY = 32768


@triton.jit
def _attention_partitions(
    Query, Key, Value, Mask, Numerators, Maxima, Denominators,
    CAPACITY: tl.constexpr, SPLITS: tl.constexpr, SCALE: tl.constexpr,
    Q_HEAD_STRIDE: tl.constexpr,
    K_HEAD_STRIDE: tl.constexpr, K_TOKEN_STRIDE: tl.constexpr,
    V_HEAD_STRIDE: tl.constexpr, V_TOKEN_STRIDE: tl.constexpr,
    SPLIT_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, GROUP_SIZE: tl.constexpr,
):
    split = tl.program_id(0)
    group = tl.program_id(1)
    rows = tl.arange(0, 16)
    dims = tl.arange(0, HEAD_DIM)
    tokens = split * SPLIT_SIZE + tl.arange(0, SPLIT_SIZE)
    heads = group * GROUP_SIZE + rows
    valid_tokens = tl.load(Mask + tokens, tokens < CAPACITY, other=0) != 0
    has_tokens = tl.sum(valid_tokens.to(tl.int32), 0) > 0

    if has_tokens:
        query = tl.load(
            Query + heads[:, None] * Q_HEAD_STRIDE + dims[None, :],
            rows[:, None] < GROUP_SIZE, other=0,
        )
        key = tl.load(
            Key + group * K_HEAD_STRIDE
            + dims[:, None] + tokens[None, :] * K_TOKEN_STRIDE,
            valid_tokens[None, :], other=0,
        )
        scores = tl.dot(query, key) * SCALE
        scores = tl.where(valid_tokens[None, :], scores, -float("inf"))
        row_max = tl.max(scores, 1)
        probabilities = tl.exp(scores - row_max[:, None])
        denominator = tl.sum(probabilities, 1)
        value = tl.load(
            Value + group * V_HEAD_STRIDE
            + tokens[:, None] * V_TOKEN_STRIDE + dims[None, :],
            valid_tokens[:, None], other=0,
        )
        numerator = tl.dot(probabilities.to(value.dtype), value)
    else:
        row_max = tl.full((16,), -float("inf"), tl.float32)
        denominator = tl.full((16,), 0, tl.float32)
        numerator = tl.full((16, HEAD_DIM), 0, tl.float32)

    slots = heads * SPLITS + split
    tl.store(Maxima + slots, row_max, rows < GROUP_SIZE)
    tl.store(Denominators + slots, denominator, rows < GROUP_SIZE)
    tl.store(
        Numerators + slots[:, None] * HEAD_DIM + dims[None, :],
        numerator, rows[:, None] < GROUP_SIZE,
    )


@triton.jit
def _merge_partitions(
    Numerators, Maxima, Denominators, Output, SPLITS: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr, HEAD_DIM: tl.constexpr, DIM_BLOCK: tl.constexpr,
):
    head = tl.program_id(0)
    splits = tl.arange(0, SPLIT_BLOCK)
    dims = tl.program_id(1) * DIM_BLOCK + tl.arange(0, DIM_BLOCK)
    slots = head * SPLITS + splits
    maxima = tl.load(Maxima + slots, splits < SPLITS, other=-float("inf"))
    denominators = tl.load(Denominators + slots, splits < SPLITS, other=0)

    # Masked partitions contribute zero. Use a finite shift for all-masked rows.
    row_max = tl.max(maxima, 0)
    shift = tl.where(row_max == -float("inf"), 0.0, row_max)
    weights = tl.exp(maxima - shift)
    denominator = tl.sum(weights * denominators, 0)
    partials = tl.load(
        Numerators + slots[:, None] * HEAD_DIM + dims[None, :],
        splits[:, None] < SPLITS, other=0,
    )
    numerator = tl.sum(weights[:, None] * partials, 0)
    output = numerator / tl.where(denominator == 0, 1.0, denominator)
    tl.store(Output + head * HEAD_DIM + dims, output)


def supports_split_gqa(query, key, value, mask, scale=None):
    tensors = (query, key, value, mask)
    if not all(
        isinstance(tensor, torch.Tensor) and tensor.ndim == 4
        and tensor.device.type == "cuda" and tensor.device == query.device
        and tensor.layout == torch.strided and not tensor.is_neg()
        and tensor.stride(-1) == 1
        and all(type(size) is int for size in tensor.shape)
        and all(type(stride) is int for stride in tensor.stride())
        for tensor in tensors
    ):
        return False
    capacity = key.shape[2]
    return (
        0 < capacity <= _MAX_CAPACITY
        and query.shape == (1, _HEADS, 1, _HEAD_DIM)
        and key.shape == value.shape == (1, _KV_HEADS, capacity, _HEAD_DIM)
        and mask.shape == (1, 1, 1, capacity) and mask.is_contiguous()
        and mask.dtype == torch.bool
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and (scale is None or (type(scale) in (float, int) and math.isfinite(scale)))
    )


@torch.library.triton_op("minicompiler::qwen_split_gqa", mutates_args={})
def _split_gqa(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    mask: torch.Tensor, scale: float, split_size: int,
) -> torch.Tensor:
    capacity = key.shape[2]
    splits = triton.cdiv(capacity, split_size)
    numerators = torch.empty(
        (_HEADS, splits, _HEAD_DIM), device=query.device, dtype=torch.float32,
    )
    maxima = torch.empty((_HEADS, splits), device=query.device, dtype=torch.float32)
    denominators = torch.empty_like(maxima)
    output = torch.empty_like(query, memory_format=torch.contiguous_format)
    torch.library.wrap_triton(_attention_partitions)[(splits, _KV_HEADS)](
        query, key, value, mask, numerators, maxima, denominators,
        capacity, splits, scale, query.stride(1),
        key.stride(1), key.stride(2), value.stride(1), value.stride(2),
        split_size, _HEAD_DIM, _HEADS_PER_GROUP, num_warps=4,
    )
    dim_block = 32
    torch.library.wrap_triton(_merge_partitions)[(_HEADS, _HEAD_DIM // dim_block)](
        numerators, maxima, denominators, output,
        splits, triton.next_power_of_2(splits), _HEAD_DIM, dim_block, num_warps=4,
    )
    return output


def split_gqa_attention(query, key, value, mask, scale=None, split_size=128):
    if type(split_size) is not int or split_size not in _SPLIT_SIZES:
        raise ValueError(f"split_size must be one of {_SPLIT_SIZES}")
    if not supports_split_gqa(query, key, value, mask, scale):
        raise ValueError("unsupported split-KV attention inputs")
    if scale is None:
        scale = _HEAD_DIM ** -0.5
    return _split_gqa(query, key, value, mask, float(scale), split_size)
