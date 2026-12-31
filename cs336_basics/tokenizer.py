from collections.abc import Iterable, Iterator

from cs336_basics.bpe import str_to_pretokens
from cs336_basics.utils import load_bpe


class Tokenizer:
    vocab: dict[int, bytes]
    merges: list[tuple[bytes, bytes]]
    special_tokens: list[str] | None

    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None
    ):
        """Given a vocabulary, a list of merges, and a list of special tokens,
        return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

        Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
            special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
                be split into multiple tokens, and will always be kept as a single token.

        Returns:
            A BPE tokenizer that uses the provided vocab, merges, and special tokens.
        """
        if special_tokens:
            for st in special_tokens:
                assert st.encode("utf-8") in vocab.values()

        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens

        self.vocab_to_ids = {self.vocab[k]: k for k in self.vocab}

    @classmethod
    def from_file(cls, bpe_filepath: str, special_tokens: list[str] | None = None):
        vocab, merges = load_bpe(bpe_filepath)
        return Tokenizer(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        pretokens = str_to_pretokens(text, self.special_tokens or [])
        pretoken_bytes: list[tuple[bytes, ...]] = []

        for p in pretokens:
            # if p is special_tokens, no need to break it to individual bytes as it is already a valid token
            if self.special_tokens and p in self.special_tokens:
                pretoken_bytes.append((p.encode("utf-8"),))
            else:
                pretoken_bytes.append(tuple(bytes([b]) for b in p.encode("utf-8")))

        for a, b in self.merges:
            tmp_pretoken_bytes = []
            for pb in pretoken_bytes:
                tmp = []
                i = 0
                while i < len(pb):
                    if i < len(pb) - 1 and pb[i] == a and pb[i + 1] == b:
                        tmp.append(a + b)
                        i += 1
                    else:
                        tmp.append(pb[i])
                    i += 1
                tmp_pretoken_bytes.append(tuple(tmp))
            pretoken_bytes = tmp_pretoken_bytes

        result = []
        for pb in pretoken_bytes:
            for b in pb:
                result.append(self.vocab_to_ids[b])
        return result

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for s in iterable:
            yield from self.encode(s)

    def decode(self, ids: list[int]) -> str:
        return b"".join([self.vocab[id] for id in ids]).decode("utf-8", errors="replace")
