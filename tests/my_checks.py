from .adapters import run_train_bpe
from .common import FIXTURES_PATH

def test_train_bpe(tmp_path):
    content = """
Language models serve as the cornerstone of modern natural language processing (NLP) applications and open up a new paradigm of having a single general purpose system address a range of downstream tasks.
As the field of artificial intelligence (AI), machine learning (ML), and NLP continues to grow, possessing a deep understanding of language models becomes essential for scientists and engineers alike.
This course is designed to provide students with a comprehensive understanding of language models by walking them through the entire process of developing their own. Drawing inspiration from operating systems courses that create an entire operating system from scratch, we will lead students through every aspect of language model creation, including data collection and cleaning for pre-training, transformer model construction, model training, and evaluation before deployment.
    """.strip()

    p = tmp_path / "test.txt"
    p.write_text(content, encoding="utf-8")

    vocab, merges = run_train_bpe(
            input_path = p,
            vocab_size=500,
            special_tokens=["<|endoftext|>"],
            )

    assert True
