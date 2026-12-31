from cs336_basics.bpe import str_to_pretokens

from .adapters import run_train_bpe


def test_train_bpe(tmp_path):
    content = """
low low low low low 
lower lower widest widest widest
newest newest newest newest newest newest
    """.strip()

    p = tmp_path / "test.txt"
    p.write_text(content, encoding="utf-8")

    vocab, merges = run_train_bpe(
        input_path=p,
        vocab_size=500,
        special_tokens=["<|endoftext|>"],
    )

    assert b"low" in vocab.values()
    assert b"lower" in vocab.values()
    assert b"newest" in vocab.values()
    assert (b"e", b"st") in merges


def test_str_to_pretokens():
    s = """
    hello how are you?<|endoftext|>abc
    """.strip()

    pretokens = str_to_pretokens(s, special_tokens=["<|endoftext|>"])

    assert pretokens == ["hello", " how", " are", " you", "?", "<|endoftext|>", "abc"]
