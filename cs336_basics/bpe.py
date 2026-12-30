import os
from pathlib import Path
import regex

"""Given the path to an input corpus, run train a BPE tokenizer and
output its vocabulary and merges.

Args:
    input_path (str | os.PathLike): Path to BPE tokenizer training data.
    vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
    special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
        These strings will never be split into multiple tokens, and will always be
        kept as a single token. If these special tokens occur in the `input_path`,
        they are treated as any other string.

Returns:
    tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        vocab:
            The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
            to bytes (token bytes)
        merges:
            BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
            representing that <token1> was merged with <token2>.
            Merges are ordered by order of creation.
"""
def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    print(f"input_path=#{input_path}, vocab_size=#{vocab_size}, special_tokens=#{special_tokens}")

    content = Path(input_path).read_text(encoding="utf-8")

    # handle special tokens
    parts = [ content ] 
    if special_tokens:
        p = "|".join(regex.escape(d) for d in sorted(special_tokens, key=len, reverse=True))
        parts = regex.split(p, content)

    # https://github.com/openai/tiktoken/pull/234/changes

    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    vocab: dict[int, bytes] = {}
    merges: list[tuple[bytes, bytes]] = []

    # Initial vocabs (256 bytes + special tokens)
    count = 0
    for t in special_tokens:
        vocab[count] = t.encode('utf-8')
        count += 1

    for i in range(256):
        vocab[count] = bytes([i])
        count += 1

    
    # split the text into pretokens (list of bytes -> count)
    pretokens: dict[tuple[bytes, ...], int] = dict()
    for part in parts:
        for match in regex.finditer(PAT, part):
            k = tuple(bytes([b]) for b in match.group().encode('utf-8'))
            if k not in pretokens:
                pretokens[k] = 0
            pretokens[k] += 1

    print(pretokens)

    # 1. pretokenize list (pre-token in bytes list -> count) 
    # 2. freq list: pair -> count
    # 3. add largest count to the vocab
    # 4. update the pretoken list 
    # 5. update the freq list
    
    return vocab, merges


