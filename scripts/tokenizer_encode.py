from pathlib import Path

import numpy as np

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.utils import load_bpe


def encode_ts():
    base = Path(__file__).parent.parent.resolve()
    p = base / "artifacts/TinyStoriesV2-GPT4-train_bpe.json"
    vocab, merges = load_bpe(p)
    t = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

    print("encoding data/TinyStoriesV2-GPT4-train.txt")
    with open(base / "data/TinyStoriesV2-GPT4-train.txt", encoding="utf-8") as f:
        arr = np.fromiter(t.encode_iterable(f), dtype=np.uint16)
        np.save(base / "artifacts/TinyStoriesV2-GPT4-train_tokens.npy", arr)

    print("encoding data/TinyStoriesV2-GPT4-valid.txt")
    with open(base / "data/TinyStoriesV2-GPT4-valid.txt", encoding="utf-8") as f:
        arr = np.fromiter(t.encode_iterable(f), dtype=np.uint16)
        np.save(base / "artifacts/TinyStoriesV2-GPT4-valid_tokens.npy", arr)


def encode_owt():
    base = Path(__file__).parent.parent.resolve()
    p = base / "artifacts/owt_train_bpe.json"
    vocab, merges = load_bpe(p)
    t = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

    print("encoding data/owt_train.txt")
    with open(base / "data/owt_train.txt", encoding="utf-8") as f:
        arr = np.fromiter(t.encode_iterable(f), dtype=np.uint16)
        np.save(base / "artifacts/owt_train_tokens.npy", arr)

    print("encoding data/owt_valid.txt")
    with open(base / "data/owt_valid.txt", encoding="utf-8") as f:
        arr = np.fromiter(t.encode_iterable(f), dtype=np.uint16)
        np.save(base / "artifacts/owt_valid_tokens.npy", arr)


if __name__ == "__main__":
    encode_ts()
    encode_owt()
