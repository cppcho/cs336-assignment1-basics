import einops
import torch


class RMSNorm(torch.nn.Module):
    def __init__(
        self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        memo:
        x is in shape (batch_size, sequence_length, d_model)

        e.g.
        let x has shape (2, 3, 4)
        - 2 batch
        - each sequence has 3 tokens
        - each token has 4 embeddings

        inv_rms has shape (2, 3, 1)
        - 2 batch, each have 3 tokens, each token has a single 1/RMS(a) value

        x * inv_rms -> each token embeddings (4) is multiply with their 1/RMS(a) (1 is boardcasted to 4 in the last dimension)

        * self_weight -> each embedding has its weight -> multiply by them
        """
        in_dtype = x.dtype
        x = x.to(torch.float32)

        mean_sq = einops.reduce(x.pow(2), "... d_model -> ... 1", "mean")
        inv_rms = torch.rsqrt(mean_sq + self.eps)

        result = x * inv_rms * self.weight

        return result.to(in_dtype)
