import concurrent
import concurrent.futures
import itertools
import os
from collections import defaultdict
from typing import BinaryIO

import regex

# https://github.com/openai/tiktoken/pull/234/changes
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
ENDOFTEXT = "<|endoftext|>"
TARGET_CHUNK_SIZE = 32 * 1024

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
    num_workers: int,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab: dict[int, bytes] = {}
    merges: list[tuple[bytes, bytes]] = []

    def add_vocab(v: bytes):
        vocab[len(vocab)] = v

    # Initial vocabs (256 bytes + special tokens)
    for t in special_tokens:
        add_vocab(t.encode("utf-8"))

    for i in range(256):
        add_vocab(bytes([i]))

    # split the text into pre-tokens (list of bytes -> count)
    pretoken_list: list[tuple[bytes, ...]] = []  # index is stable
    pretoken_id_to_counts: dict[int, int] = defaultdict(int)  # index and value is stable
    pair_to_pretoken_ids: dict[tuple[bytes, bytes], set[int]] = defaultdict(set)
    pair_counts: dict[tuple[bytes, bytes], int] = defaultdict(int)

    pretoken_counts = _pretokenize_file(input_path, special_tokens, num_workers)
    for p, c in pretoken_counts.items():
        pretoken_list.append(tuple(bytes([b]) for b in p.encode("utf-8")))
        i = len(pretoken_list) - 1
        pretoken_id_to_counts[i] = c

    # pair to count
    for pi, c in pretoken_id_to_counts.items():
        p = pretoken_list[pi]
        for i in range(len(p) - 1):
            pair = (p[i], p[i + 1])
            pair_counts[pair] += c
            pair_to_pretoken_ids[pair].add(pi)

    while len(vocab) < vocab_size and pair_counts:
        # find pair with the largest count, preferring the lexicographically greater pair
        # TODO: maybe use max heap
        most_common_pair, _ = max(
            pair_counts.items(),
            key=lambda item: (item[1], item[0]),
        )

        add_vocab(most_common_pair[0] + most_common_pair[1])
        merges.append(most_common_pair)

        # Update the pretoken_counts
        target_pretoken_ids = list(pair_to_pretoken_ids[most_common_pair])
        for target_pretoken_id in target_pretoken_ids:
            pretoken = pretoken_list[target_pretoken_id]
            tmp = []
            i = 0
            while i < len(pretoken):
                if (
                    i < len(pretoken) - 1
                    and pretoken[i] == most_common_pair[0]
                    and pretoken[i + 1] == most_common_pair[1]
                ):
                    tmp.append(most_common_pair[0] + most_common_pair[1])
                    i += 1
                else:
                    tmp.append(pretoken[i])
                i += 1

            # minus the counts of those pairs in the target pretoken
            for i in range(len(pretoken) - 1):
                pair = pretoken[i], pretoken[i + 1]
                pair_counts[pair] -= pretoken_id_to_counts[target_pretoken_id]
                pair_to_pretoken_ids[pair].discard(target_pretoken_id)
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]

            pretoken_list[target_pretoken_id] = tuple(tmp)
            # add the new pairs
            for i in range(len(tmp) - 1):
                pair = (tmp[i], tmp[i + 1])
                pair_counts[pair] += pretoken_id_to_counts[target_pretoken_id]
                pair_to_pretoken_ids[pair].add(target_pretoken_id)

    return vocab, merges


def _pretokenize_file(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    num_workers: int,
) -> dict[str, int]:
    pretoken_counts: dict[str, int] = defaultdict(int)

    boundaries = []
    with open(input_path, "rb") as f:
        file_size = _file_size(f)
        if ENDOFTEXT not in special_tokens or num_workers <= 1:
            boundaries.append(0)
            boundaries.append(file_size)
        else:
            num_chunks = max(file_size // TARGET_CHUNK_SIZE, num_workers)
            boundaries = _find_chunk_boundaries(f, num_chunks, ENDOFTEXT.encode("utf-8"))

    if len(boundaries) > 2:
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
            chunk_dicts = executor.map(
                _pretokenize_file_chunk,
                itertools.repeat(input_path),
                boundaries[:-1],
                boundaries[1:],
                itertools.repeat(special_tokens),
            )
            for chunk_dict in chunk_dicts:
                for pt, c in chunk_dict.items():
                    pretoken_counts[pt] += c
    elif len(boundaries) == 2:
        pretoken_counts = _pretokenize_file_chunk(input_path, boundaries[0], boundaries[1], special_tokens)

    return pretoken_counts


def _pretokenize_file_chunk(
    input_path: str | os.PathLike,
    start: int,
    end: int,
    special_tokens: list[str],
) -> dict[str, int]:
    chunk = ""
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

    # handle special tokens
    parts = [chunk]
    if special_tokens:
        p = "|".join(regex.escape(d) for d in sorted(special_tokens, key=len, reverse=True))
        parts = regex.split(p, chunk)

    result: dict[str, int] = defaultdict(int)
    for part in parts:
        for match in regex.finditer(PAT, part):
            result[match.group()] += 1
    return result


def str_to_pretokens(s: str, special_tokens: list[str]) -> list[str]:
    parts = [s]
    if special_tokens:
        p = "(" + "|".join(regex.escape(d) for d in sorted(special_tokens, key=len, reverse=True)) + ")"
        parts = regex.split(p, s)

    pretokens = []
    for part in parts:
        if not part:
            continue
        if part in special_tokens:
            pretokens.append(part)
        else:
            pretokens.extend(regex.findall(PAT, part))
    return pretokens


def _file_size(file: BinaryIO) -> int:
    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)
    return file_size


def _find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    file_size = _file_size(file)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))
