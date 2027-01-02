import torch
from einops import einsum, rearrange


class RotaryPositionalEmbedding(torch.nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        super().__init__()

        assert d_k % 2 == 0

        pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        inv_freq = theta ** -(torch.arange(d_k // 2, device=device) * 2 / d_k)

        angles = einsum(pos, inv_freq, "max_seq_len, half_d_k -> max_seq_len half_d_k")

        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        x_pairs = rearrange(x, "... (half_d_k two) -> ... half_d_k two", two=2)
        x_even = x_pairs[..., 0]  # ..., half_d_k
        x_odd = x_pairs[..., 1]  # ..., half_d_k

        cos = self.cos[token_positions].to(x.dtype)  # seq_len, half_d_k
        sin = self.sin[token_positions].to(x.dtype)  # seq_len, half_d_k
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        return rearrange([out_even, out_odd], "two ... half_d_k -> ... (half_d_k two)")
