from math import sqrt

import einops
import torch
from jaxtyping import Bool, Float

from cs336_basics.utils import softmax


def scaled_dot_product_attention(
    Q: Float[torch.Tensor, " ... queries d_k"],
    K: Float[torch.Tensor, " ... keys d_k"],
    V: Float[torch.Tensor, " ... keys d_v"],
    mask: Bool[torch.Tensor, " ... queries keys"] | None = None,
) -> Float[torch.Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... keys d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    scores = einops.einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / sqrt(Q.size(-1))
    if mask is not None:
        scores = torch.where(mask, scores, float("-inf"))
    return einops.einsum(softmax(scores, dim=-1), V, "... queries keys, ... keys d_v -> ... queries d_v")
