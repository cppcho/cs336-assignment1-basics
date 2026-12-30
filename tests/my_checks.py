from .adapters import run_train_bpe
from .common import FIXTURES_PATH
from cs336_basics.bpe import find_chunk_boundaries

def test_train_bpe(tmp_path):
    content = """
low low low low low 
lower lower widest widest widest
newest newest newest newest newest newest
    """.strip()

    p = tmp_path / "test.txt"
    p.write_text(content, encoding="utf-8")

    vocab, merges = run_train_bpe(
            input_path = p,
            vocab_size=500,
            special_tokens=["<|endoftext|>"],
            )

    print(vocab)
    print(merges)

    assert True

def test_find_chunk_boundaries(tmp_path):
    content = """
low low low low low<|endoftext|>
lower lower widest widest widest<|endoftext|>
newest newest newest newest newest newest<|endoftext|>
    """.strip()

    p = tmp_path / "test.txt"
    p.write_text(content, encoding="utf-8")

    desired_num_chunks = 4
    with open(p, "rb") as f:
        boundaries = find_chunk_boundaries(f, desired_num_chunks, b"<|endoftext|>")
        print(boundaries)

    assert True
