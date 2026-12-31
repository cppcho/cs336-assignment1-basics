from collections.abc import Iterable, Iterator

from cs336_basics.bpe import str_to_pretokens
from cs336_basics.utils import load_bpe


class Tokenizer:
    vocab: dict[int, bytes]
    special_tokens: list[str] | None
    merge_ranks: dict[tuple[bytes, bytes], int]
    pretoken_to_ids_cache: dict[str, list[int]]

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
        self.special_tokens = special_tokens
        self.vocab_to_ids = {self.vocab[k]: k for k in self.vocab}
        self.merges_ranks = {v: i for i, v in enumerate(merges)}
        self.pretoken_to_ids_cache = {}

    @classmethod
    def from_file(cls, bpe_filepath: str, special_tokens: list[str] | None = None):
        vocab, merges = load_bpe(bpe_filepath)
        return Tokenizer(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        pretokens = str_to_pretokens(text, self.special_tokens or [])
        result = []
        for p in pretokens:
            if p in self.pretoken_to_ids_cache:
                result.extend(self.pretoken_to_ids_cache[p])
                continue

            # if p is special_tokens, no need to break it to individual bytes as it is already a valid token
            if self.special_tokens and p in self.special_tokens:
                pb = [p.encode("utf-8")]
            else:
                pb = [bytes([b]) for b in p.encode("utf-8")]

            while True:
                min_rank, ii = -1, -1
                for i in range(len(pb) - 1):
                    if (pb[i], pb[i + 1]) in self.merges_ranks:
                        rank = self.merges_ranks[pb[i], pb[i + 1]]
                        if min_rank == -1 or rank < min_rank:
                            min_rank, ii = rank, i
                if ii < 0:
                    break
                tmp = []
                if ii > 0:
                    tmp.extend(pb[:ii])
                tmp.append(pb[ii] + pb[ii + 1])
                if ii < len(pb) - 2:
                    tmp.extend(pb[ii + 2 :])
                pb = tmp

            ids = [self.vocab_to_ids[b] for b in pb]
            result.extend(ids)
            self.pretoken_to_ids_cache[p] = ids

        return result

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for s in iterable:
            yield from self.encode(s)

    def decode(self, ids: list[int]) -> str:
        return b"".join([self.vocab[id] for id in ids]).decode("utf-8", errors="replace")
