import argparse
import resource
import sys
import time
from pathlib import Path

from cs336_basics.bpe import train_bpe
from cs336_basics.utils import save_bpe


def get_peak_rss_mb() -> tuple[float, float]:
    self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if sys.platform == "darwin":
        return self_rss / (1024 * 1024), children_rss / (1024 * 1024)
    return self_rss / 1024, children_rss / (1024 * 1024)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # main logic
    print(f"input_path: {args.input_path}")
    print(f"output_dir: {args.output_dir}")
    print(f"vocab_size: {args.vocab_size}")
    print(f"num_workers: {args.num_workers}")
    print(f"special_tokens: {', '.join(args.special_tokens)}")

    start_wall = time.perf_counter()
    start_cpu = time.process_time()

    vocab, merges = train_bpe(
        input_path=args.input_path,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
        num_workers=args.num_workers,
    )

    wall_time = time.perf_counter() - start_wall
    cpu_time = time.process_time() - start_cpu

    peak_rss_mb, peak_children_rss_mb = get_peak_rss_mb()

    save_bpe(args.output_dir / "bpe.json", vocab, merges)

    print(f"Wall clock time         : {wall_time:.4f} s")
    print(f"CPU time                : {cpu_time:.4f} s")
    print(f"Peak OS RSS (self)      : {peak_rss_mb:.2f} MB")
    print(f"Peak OS RSS (children)  : {peak_children_rss_mb:.2f} MB")
    print(f"Saved output to         : {args.output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-path",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs"),
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--special-tokens",
        nargs="+",
        default=["<|endoftext|>"],
    )
    parser.add_argument("--num-workers", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    main()
