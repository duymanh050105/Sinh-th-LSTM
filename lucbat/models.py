"""Các mô hình ngôn ngữ mức ký tự: LSTM, GRU, RNN thuần.

Giao diện: forward(x, hidden=None) -> (logits, hidden), với x là (batch, độ dài) id ký tự.
Khi sinh thơ, `hidden` (trạng thái nhớ) được truyền lại ở mỗi bước.
"""
import torch.nn as nn

ARCHS = ("lstm", "gru", "rnn")


class RNNLM(nn.Module):
    """Embedding -> LSTM/GRU/RNN thuần (tanh) nhiều tầng -> Linear."""

    def __init__(self, kind, vocab_size, embed_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[kind]
        self.rnn = rnn(embed_size, hidden_size, num_layers, batch_first=True,
                       dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        out, hidden = self.rnn(self.drop(self.embed(x)), hidden)
        return self.fc(self.drop(out)), hidden


def build_model(arch, vocab_size, p):
    """p: dict thông số của mô hình (xem `models:` trong config.yaml)."""
    if arch not in ARCHS:
        raise ValueError(f"mô hình không hợp lệ: {arch}")
    return RNNLM(arch, vocab_size, p["embed_size"], p["hidden_size"], p["num_layers"], p["dropout"])
