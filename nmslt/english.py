"""German -> English for DISPLAY ONLY (demo screens, examples in the paper).

The sign language model is trained on PHOENIX-2014-T, whose sentences are German, so it
outputs German and all scores (BLEU-4, chrF) are computed on German. For people who do not
read German, this module adds an automatic English translation underneath, using the free,
offline MarianMT model Helsinki-NLP/opus-mt-de-en (Apache 2.0, downloaded once from
Hugging Face, a few hundred MB, runs on CPU).

Always label it as "automatic translation": it can add its own mistakes.

  python -m nmslt.english "am tag regen im norden"
"""
from __future__ import annotations

import sys
from functools import lru_cache

MODEL = "Helsinki-NLP/opus-mt-de-en"


class EnglishTranslator:
    def __init__(self, model_name: str = MODEL, device: str | None = None):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self.tok = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self._cache: dict[str, str] = {}

    def __call__(self, sentences: list[str], batch_size: int = 16) -> list[str]:
        import torch

        todo = [s for s in dict.fromkeys(sentences) if s and s not in self._cache]
        for i in range(0, len(todo), batch_size):
            chunk = todo[i:i + batch_size]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True).to(self.device)
            with torch.no_grad():
                out = self.model.generate(**enc, num_beams=4, max_new_tokens=128)
            for src, en in zip(chunk, self.tok.batch_decode(out, skip_special_tokens=True)):
                self._cache[src] = en
        return [self._cache.get(s, "") if s else "" for s in sentences]

    def one(self, sentence: str) -> str:
        return self([sentence])[0]


@lru_cache(maxsize=1)
def get_translator() -> EnglishTranslator | None:
    """Return a translator, or None (with a message) if it cannot be loaded; demos then show German only."""
    try:
        return EnglishTranslator()
    except ImportError:
        print("[english] 'transformers' / 'sentencepiece' not installed: run  pip install transformers sentencepiece\n"
              "          English lines are skipped; German output is unaffected.", file=sys.stderr)
    except Exception as e:  # no internet on first use, disk full, ...
        print(f"[english] could not load {MODEL} ({e}).\n"
              "          The first run needs internet to download the model once. German output is unaffected.",
              file=sys.stderr)
    return None


if __name__ == "__main__":
    tr = get_translator()
    if tr is None:
        sys.exit(1)
    for s in sys.argv[1:] or ["am tag regen im norden", "morgen ist es nicht kalt"]:
        print(f"{s}  ->  {tr.one(s)}")
