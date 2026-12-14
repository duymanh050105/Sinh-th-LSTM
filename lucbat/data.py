"""Từ điển ký tự và đọc dữ liệu thơ."""
import json
from pathlib import Path

import torch

PAD, BOS, EOS = "\u0000", "\u0002", "\u0003"


class Vocab:
    def __init__(self, itos):
        self.itos = itos
        self.stoi = {c: i for i, c in enumerate(itos)}

    @classmethod
    def build(cls, text):
        return cls([PAD, BOS, EOS] + sorted(set(text) - {PAD, BOS, EOS, "\n"}) + ["\n"])

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    def __len__(self):
        return len(self.itos)

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if self.itos[i] not in (PAD, BOS, EOS))


def read_poems(path):
    """Các đoạn thơ cách nhau một dòng trống."""
    text = Path(path).read_text(encoding="utf-8").strip()
    return [p for p in text.split("\n\n") if p.strip()]


def poems_to_stream(poems, vocab):
    """Nối các đoạn thành một chuỗi id: BOS thơ EOS BOS thơ EOS ..."""
    ids = []
    for p in poems:
        ids += [vocab.stoi[BOS], *vocab.encode(p), vocab.stoi[EOS]]
    return torch.tensor(ids, dtype=torch.long)
