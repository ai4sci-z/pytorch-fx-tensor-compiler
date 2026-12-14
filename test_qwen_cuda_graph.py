"""Verify fixed-buffer replay and guards on a single CUDA device."""

import torch

from qwen_cuda_graph import CudaGraphDecode


def assert_rejected(replay, *inputs):
    try:
        replay(*inputs)
    except ValueError:
        return
    raise AssertionError("Invalid graph replay input or context was accepted")


def main():
    with torch.inference_mode():
        ids = torch.tensor([[2]], device="cuda")
        position = torch.tensor([[3]], device="cuda")
        mask = torch.tensor([[[[True, False]]]], device="cuda")
        state = torch.zeros_like(ids)

        def decode(token, index, allowed):
            state.add_(token)
            return torch.cat((state + index, allowed[..., 0, 0].to(token.dtype)), dim=-1)

        replay = CudaGraphDecode(decode, ids, position, mask)
        state.zero_()
        logits, token = replay(ids, position, mask)
        assert logits.tolist() == [[5, 1]]
        assert token.tolist() == [0]
        previous = logits.clone()
        logits, token = replay(ids + 1, position + 1, ~mask)
        assert logits.tolist() == [[9, 0]]
        assert token.tolist() == [0]
        assert previous.tolist() == [[5, 1]]

        assert_rejected(replay, ids.cpu(), position, mask)
        assert_rejected(replay, ids, position.float(), mask)
        assert_rejected(replay, ids, position.flatten(), mask)
        with torch.cuda.stream(torch.cuda.Stream()):
            assert_rejected(replay, ids, position, mask)
    assert_rejected(replay, ids, position, mask)
    print("Graph replay cache progression and input guards passed")


if __name__ == "__main__":
    main()
