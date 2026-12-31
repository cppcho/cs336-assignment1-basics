import json
import base64

def main():
    with open("outputs/owt-train/bpe.json", encoding="utf-8") as f:
        data = json.load(f)

        max_s = bytes()
        for b in data["vocab"].values():
            s = base64.b64decode(b)
            if len(s) > len(max_s):
                max_s = s

        print(max_s.decode("utf-8", errors="replace"))
        print(len(max_s))


if __name__ == "__main__":
    main()

