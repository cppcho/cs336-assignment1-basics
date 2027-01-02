import base64
import json
import os

import torch


def load_bpe(filepath: str | os.PathLike) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    vocab = {int(k): base64.b64decode(v) for k, v in data["vocab"].items()}
    merges = [(base64.b64decode(a), base64.b64decode(b)) for a, b in data["merges"]]
    return vocab, merges


def save_bpe(filepath: str | os.PathLike, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]]) -> None:
    def bytes_encoder(obj):
        if isinstance(obj, bytes):
            return base64.b64encode(obj).decode("ascii")
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump({"vocab": vocab, "merges": merges}, f, default=bytes_encoder, indent=2)


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    y = torch.exp(x - torch.amax(x, dim, keepdim=True))
    return y / torch.sum(y, dim=dim, keepdim=True)
