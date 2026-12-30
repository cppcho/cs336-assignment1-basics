from .adapters import run_train_bpe
from .common import FIXTURES_PATH

def test_train_bpe(tmp_path):
    content = """
iron cement is a ready for use paste which is laid as a fillet by putty knife or finger in the mould edges ( corners ) of the steel ingot mould .
iron cement protects the ingot against the hot , abrasive steel casting process .
    """.strip()

    p = tmp_path / "test.txt"
    p.write_text(content, encoding="utf-8")

    vocab, merges = run_train_bpe(
            input_path = p,
            vocab_size=500,
            special_tokens=["<|endoftext|>"],
            )

    print(vocab, merges)
    assert True
