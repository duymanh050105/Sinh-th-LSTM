"""Từ điển ký tự và dataset cửa sổ trượt cho mô hình ngôn ngữ mức ký tự."""
from pathlib import Path

import torch
from torch.utils.data import Dataset

BOS, EOS, PAD = "\u0002", "\u0003", "\u0000"


class Vocab:
    def __init__(self, chars):
        self.itos = [PAD, BOS, EOS] + [c for c in chars if c not in (PAD, BOS, EOS)]
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, text):
        return cls(sorted(set(text) - {PAD, BOS, EOS, "\n"}) + ["\n"])

    def __len__(self):
        return len(self.itos)

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if self.itos[i] not in (PAD, BOS, EOS))


def read_poems(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    return [p for p in text.split("\n\n") if p.strip()]


def poems_to_stream(poems, vocab):
    """Nối các bài thành một chuỗi id: BOS thơ EOS BOS thơ EOS ..."""
    ids = []
    for p in poems:
        ids.append(vocab.stoi[BOS])
        ids.extend(vocab.encode(p))
        ids.append(vocab.stoi[EOS])
    return torch.tensor(ids, dtype=torch.long)


class WindowDataset(Dataset):
    """x = stream[i:i+L], y = stream[i+1:i+L+1] (dự đoán ký tự kế tiếp ở mọi vị trí)."""

    def __init__(self, stream, seq_len, stride=None):
        self.stream, self.seq_len = stream, seq_len
        self.stride = stride or seq_len // 2
        self.n = max(0, (len(stream) - seq_len - 1) // self.stride)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        return self.stream[i:i + self.seq_len], self.stream[i + 1:i + self.seq_len + 1]
