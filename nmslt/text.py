"""Stage 2: German target sentences, vocabulary and the two frozen test subsets.

Reads the PHOENIX-2014-T corpus files (`PHOENIX-2014-T.<split>.corpus.csv`, '|' separated,
with a header containing `name` and `translation`) and writes:
  data/text/<split>.tsv          video_name <TAB> lower-cased sentence
  data/text/vocab.json           word list built from TRAIN only (+ special tokens)
  data/subsets/negation.txt      test video names whose reference contains a negation word
  data/subsets/numeral.txt       test video names whose reference contains a number
Run this BEFORE any training, so the subsets cannot be tuned on results.

  python -m nmslt.text --annotations data/annotations
  python -m nmslt.text --annotations "D:/PHOENIX-2014-T/annotations/manual"
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]

NEGATION = {"nicht", "kein", "keine", "keinen", "keiner", "keinem", "keines", "nichts", "nie", "niemals"}
NUMBER_WORDS = {
    # "ein" left out: it is also the article "a"
    "null", "eins", "zwei", "drei", "vier", "fuenf", "fünf", "sechs", "sieben", "acht", "neun",
    "zehn", "elf", "zwoelf", "zwölf", "dreizehn", "vierzehn", "fuenfzehn", "fünfzehn", "sechzehn",
    "siebzehn", "achtzehn", "neunzehn", "zwanzig", "dreissig", "dreißig", "vierzig", "fuenfzig",
    "fünfzig", "hundert", "tausend",
}
_ORDINAL_RE = re.compile(r"^(\w+)(ten|ter|tes|te|sten|ster|stes|ste)$")


def tokenize(sentence: str) -> list[str]:
    """PHOENIX translations are already space-tokenised; lower-case and split."""
    return sentence.strip().lower().split()


def detokenize(tokens: list[str]) -> str:
    return " ".join(tokens)


def read_corpus(path: Path) -> list[tuple[str, str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        header = [h.strip().lower() for h in next(reader)]
        try:
            i_name, i_tr = header.index("name"), header.index("translation")
        except ValueError as e:
            raise ValueError(f"{path}: expected columns 'name' and 'translation', got {header}") from e
        for r in reader:
            if len(r) > max(i_name, i_tr):
                rows.append((r[i_name].strip(), r[i_tr].strip()))
    return rows


def find_corpus_files(ann_dir: Path) -> dict[str, Path]:
    files = {}
    for split in ("train", "dev", "test"):
        hits = sorted(Path(ann_dir).rglob(f"*{split}.corpus.csv"))
        if not hits:
            raise FileNotFoundError(f"No *{split}.corpus.csv under {ann_dir}")
        files[split] = hits[0]
    return files


def has_number(tokens: list[str]) -> bool:
    for t in tokens:
        if any(ch.isdigit() for ch in t) or t in NUMBER_WORDS:
            return True
        m = _ORDINAL_RE.match(t)  # e.g. "zwanzigsten", "dritten" style ordinals
        if m and m.group(1) in NUMBER_WORDS:
            return True
    return False


def build_vocab(train_sentences: list[list[str]], min_freq: int = 1) -> list[str]:
    c = Counter(t for s in train_sentences for t in s)
    words = sorted(w for w, n in c.items() if n >= min_freq)
    return SPECIALS + words


class Vocab:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}
        self.pad, self.bos, self.eos, self.unk = (self.stoi[s] for s in SPECIALS)

    @classmethod
    def load(cls, path) -> "Vocab":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.bos] + [self.stoi.get(t, self.unk) for t in tokens] + [self.eos]

    def decode(self, ids) -> list[str]:
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i in (self.bos, self.pad):
                continue
            out.append(self.itos[i])
        return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--out", default="data")
    ap.add_argument("--min_freq", type=int, default=1)
    args = ap.parse_args(argv)

    files = find_corpus_files(Path(args.annotations))
    out = Path(args.out)
    (out / "text").mkdir(parents=True, exist_ok=True)
    (out / "subsets").mkdir(parents=True, exist_ok=True)
    data = {}
    for split, path in files.items():
        rows = read_corpus(path)
        data[split] = [(n, tokenize(s)) for n, s in rows]
        with open(out / "text" / f"{split}.tsv", "w", encoding="utf-8") as f:
            for n, toks in data[split]:
                f.write(f"{n}\t{detokenize(toks)}\n")
        print(f"{split}: {len(rows)} sentences from {path}")

    vocab = build_vocab([t for _, t in data["train"]], args.min_freq)
    with open(out / "text" / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    print(f"vocabulary: {len(vocab) - len(SPECIALS)} word types from train (+{len(SPECIALS)} specials)")

    neg = [n for n, t in data["test"] if NEGATION & set(t)]
    num = [n for n, t in data["test"] if has_number(t)]
    (out / "subsets" / "negation.txt").write_text("\n".join(neg) + "\n", encoding="utf-8")
    (out / "subsets" / "numeral.txt").write_text("\n".join(num) + "\n", encoding="utf-8")
    print(f"test subsets frozen: negation={len(neg)}, numeral={len(num)} of {len(data['test'])}")


if __name__ == "__main__":
    main()
