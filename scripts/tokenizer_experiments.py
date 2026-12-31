import time
from pathlib import Path

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.utils import load_bpe


def tokenize_ts():
    print("tokenize_ts")
    p = Path(__file__).parent.parent.resolve() / "artifacts/TinyStoriesV2-GPT4-train_bpe.json"
    vocab, merges = load_bpe(p)
    t = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

    texts = [
        "u don't have to be scared of the loud dog, I'll protect you\". The mole felt so safe with the little girl. She was very kind and the mole soon came to trust her. He leaned against her and she kept him safe. The mole had found his best friend.",
        """Once upon a time, in a warm and sunny place, there was a big pit. A little boy named Tom liked to play near the pit. One day, Tom lost his red ball. He was very sad.
Tom asked his friend, Sam, to help him search for the ball. They looked high and low, but they could not find the ball. Tom said, "I think my ball fell into the pit."
Sam and Tom went close to the pit. They were scared, but they wanted to find the red ball. They looked into the pit, but it was too dark to see. Tom said, "We must go in and search for my ball."
They went into the pit to search. It was dark and scary. They could not find the ball. They tried to get out, but the pit was too deep. Tom and Sam were stuck in the pit. They called for help, but no one could hear them. They were sad and scared, and they never got out of the pit.""",
        "Kanger SUBVOD Full Sub Ohm Kit\n\nMade with, the Kanger SUBVOD is. Not only is it, the Kanger SUBVOD kitneeded for- not to mention it's a really good looking ecig,• 1300mAh integrated battery cell• 18mm diameter• Can fire 0.4Ω coils• Single button operation system• Micro USB charging port (Charges at 500mAh)• Passthrough technology (Can vape while the battery is being charged)• Numerous safety and protection systems• Threaded top filling system (Sealed with double o-rings)• Adjustable air flow to fit your preferred inhalation strength• 18mm diameter | 3.2ml Capacity | Pyrex glass tank• Configured for SSOCC and Clapton coil heads (Crisp and clear flavor delivery)• Gold plated 510 connection• Changeable 510 drip trip (Can use any drip tip you want)With the SUBVOD, Kanger brought together elements from several of their most successful ecigarettes. In addition to the, the SUBVOD kit features theand, the Toptank Nano is also equipped with anthat lets you choose how much air flows through the system, thereby allowing you to. Compact, lightweight and very attractive,",
    ]

    return tokenize(t, texts)


def tokenize_owt():
    print("tokenize_owt")
    p = Path(__file__).parent.parent.resolve() / "artifacts/owt_train_bpe.json"
    vocab, merges = load_bpe(p)
    t = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

    texts = [
        "u don't have to be scared of the loud dog, I'll protect you\". The mole felt so safe with the little girl. She was very kind and the mole soon came to trust her. He leaned against her and she kept him safe. The mole had found his best friend.",
        """Once upon a time, in a warm and sunny place, there was a big pit. A little boy named Tom liked to play near the pit. One day, Tom lost his red ball. He was very sad.
Tom asked his friend, Sam, to help him search for the ball. They looked high and low, but they could not find the ball. Tom said, "I think my ball fell into the pit."
Sam and Tom went close to the pit. They were scared, but they wanted to find the red ball. They looked into the pit, but it was too dark to see. Tom said, "We must go in and search for my ball."
They went into the pit to search. It was dark and scary. They could not find the ball. They tried to get out, but the pit was too deep. Tom and Sam were stuck in the pit. They called for help, but no one could hear them. They were sad and scared, and they never got out of the pit.""",
        "Kanger SUBVOD Full Sub Ohm Kit\n\nMade with, the Kanger SUBVOD is. Not only is it, the Kanger SUBVOD kitneeded for- not to mention it's a really good looking ecig,• 1300mAh integrated battery cell• 18mm diameter• Can fire 0.4Ω coils• Single button operation system• Micro USB charging port (Charges at 500mAh)• Passthrough technology (Can vape while the battery is being charged)• Numerous safety and protection systems• Threaded top filling system (Sealed with double o-rings)• Adjustable air flow to fit your preferred inhalation strength• 18mm diameter | 3.2ml Capacity | Pyrex glass tank• Configured for SSOCC and Clapton coil heads (Crisp and clear flavor delivery)• Gold plated 510 connection• Changeable 510 drip trip (Can use any drip tip you want)With the SUBVOD, Kanger brought together elements from several of their most successful ecigarettes. In addition to the, the SUBVOD kit features theand, the Toptank Nano is also equipped with anthat lets you choose how much air flows through the system, thereby allowing you to. Compact, lightweight and very attractive,",
    ]
    return tokenize(t, texts)


def tokenize(t: Tokenizer, texts: list[str]):
    for text in texts:
        encoded = t.encode(text)
        decoded = t.decode(encoded)
        print("=" * 10)
        # print(f"text:            {text}")
        print(f"text bytes:      {len(text.encode('utf-8'))}")
        # print(f"encoded:         {encoded})")
        # print(f"decoded:         {decoded})")
        print(f"token count:     {len(encoded)}")
        print(f"bytes per token: {len(text.encode('utf-8')) / len(encoded)}")


def measure_throughput():
    p = Path(__file__).parent.parent.resolve() / "artifacts/owt_train_bpe.json"
    vocab, merges = load_bpe(p)
    t = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

    # filename = "TinyStoriesV2-GPT4-valid.txt"
    filename = "owt_valid.txt"
    p = Path(__file__).parent.parent.resolve() / "data" / filename

    filesize = p.stat().st_size

    start_wall = time.perf_counter()

    print(f"start tokenizing {filename} ({filesize})")

    all_ids = []
    with open(p, encoding="utf-8") as f:
        all_ids = list(t.encode_iterable(f))

    wall_time = time.perf_counter() - start_wall

    print(t._pretoken_to_ids.cache_info())

    print(f"all_ids len:        {len(all_ids)}")
    print(f"Wall clock time:    {wall_time:.4f} s")
    print(f"bytes/s:            {filesize / wall_time}")


if __name__ == "__main__":
    # tokenize_ts()
    # tokenize_owt()
    measure_throughput()
