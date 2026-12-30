from .adapters import run_train_bpe
from .common import FIXTURES_PATH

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
