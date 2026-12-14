"""Các mô hình ngôn ngữ mức ký tự: LSTM, GRU, RNN thuần, Transformer.

Cùng giao diện: forward(x, hidden=None) -> (logits, hidden), với x là (batch, độ dài) id ký tự.
Khi sinh thơ, `hidden` được truyền lại ở mỗi bước (RNN: trạng thái nhớ; Transformer: các ký tự đã sinh).
"""
import torch
import torch.nn as nn

ARCHS = ("lstm", "gru", "rnn", "transformer")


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


class TransformerLM(nn.Module):
    """Embedding ký tự + vị trí -> các khối self-attention có mặt nạ nhân quả -> Linear (kiểu GPT)."""

    def __init__(self, vocab_size, d_model, num_heads, ff_size, num_layers, dropout, max_len):
        super().__init__()
        self.max_len = max_len
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, ff_size, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x, hidden=None):
        if hidden is not None:                       # sinh từng bước: nối vào ngữ cảnh trước đó
            x = torch.cat([hidden, x], 1)
        x = x[:, -self.max_len:]                     # chỉ nhìn tối đa max_len ký tự gần nhất
        t = x.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device)
        h = self.drop(self.embed(x) + self.pos(torch.arange(t, device=x.device)))
        h = self.norm(self.blocks(h, mask=mask, is_causal=True))
        return self.fc(h), x


def build_model(arch, vocab_size, p):
    """p: dict thông số của mô hình (xem `models:` trong config.yaml)."""
    if arch in ("lstm", "gru", "rnn"):
        return RNNLM(arch, vocab_size, p["embed_size"], p["hidden_size"], p["num_layers"], p["dropout"])
    if arch == "transformer":
        return TransformerLM(vocab_size, p["d_model"], p["num_heads"], p["ff_size"],
                             p["num_layers"], p["dropout"], p["max_len"])
    raise ValueError(f"mô hình không hợp lệ: {arch}")
