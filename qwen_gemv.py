"""Lower the single-token Qwen projection shapes to a Triton BF16 GEMV."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# (output features, input features, has bias) -> output rows per program.
ROW_TILES = {
    (2048, 1536, True): 2,
    (1536, 1536, False): 2,
    (17920, 1536, False): 4,
    (1536, 8960, False): 2,
}


@triton.jit
def _gemv(X, W, Bias, Y, N: tl.constexpr, K: tl.constexpr,
          BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, HAS_BIAS: tl.constexpr):
    row = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    col = tl.arange(0, BLOCK_K)
    x = tl.load(X + col, col < K, other=0).to(tl.float32)
    weights = tl.load(
        W + row[:, None] * K + col[None, :],
        (row[:, None] < N) & (col[None, :] < K),
        other=0,
    ).to(tl.float32)
    result = tl.sum(weights * x[None, :], 1)
    if HAS_BIAS:
        result += tl.load(Bias + row, row < N, other=0).to(tl.float32)
    tl.store(Y + row, result, row < N)


@torch.library.triton_op("minicompiler::qwen_gemv", mutates_args={})
def qwen_gemv(x: torch.Tensor, weight: torch.Tensor,
              bias: torch.Tensor | None) -> torch.Tensor:
    if not supports_gemv(x, weight, bias):
        return F.linear(x, weight, bias)
    n, k = weight.shape
    tile = ROW_TILES[n, k, bias is not None]
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    torch.library.wrap_triton(_gemv)[(triton.cdiv(n, tile),)](
        x, weight, x if bias is None else bias, out,
        n, k, tile, triton.next_power_of_2(k), bias is not None, num_warps=4,
    )
    return out


def supports_gemv(x, weight, bias):
    tensors = (x, weight) if bias is None else (x, weight, bias)
    if not all(
        isinstance(tensor, torch.Tensor) and tensor.device.type == "cuda"
        and tensor.device == x.device and tensor.dtype == torch.bfloat16
        and tensor.layout == torch.strided and tensor.is_contiguous() and not tensor.is_neg()
        and all(type(dim) is int for dim in tensor.shape)
        for tensor in tensors
    ):
        return False
    if x.ndim != 3 or weight.ndim != 2:
        return False
    n, k = weight.shape
    return (x.shape == (1, 1, k) and (n, k, bias is not None) in ROW_TILES
            and (bias is None or bias.shape == (n,)))
