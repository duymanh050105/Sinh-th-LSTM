"""Phần dùng chung cho huấn luyện và đánh giá: chia batch, đo loss/acc, nạp checkpoint."""
from pathlib import Path

import torch
import torch.nn as nn

from .data import Vocab, poems_to_stream, read_poems
from .models import build_model


def load_stream(path, vocab, device):
    """Đọc một file thơ thành chuỗi id (uint8) nằm sẵn trên `device`."""
    return poems_to_stream(read_poems(path), vocab).to(torch.uint8).to(device)


def make_batches(stream, seq_len, stride, batch_size, shuffle, device):
    """Sinh (x, y) với y = x dịch 1 ký tự (dự đoán ký tự kế tiếp)."""
    n = (len(stream) - seq_len - 1) // stride
    starts = torch.arange(n, device=device) * stride
    if shuffle:
        starts = starts[torch.randperm(n, device=device)]
    offs = torch.arange(seq_len + 1, device=device)
    for i in range(0, n - batch_size + 1, batch_size):  # bỏ batch lẻ cuối
        chunk = stream[starts[i:i + batch_size, None] + offs[None, :]].long()
        yield chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate(model, stream, seq_len, device):
    """Trả về (loss trung bình mỗi ký tự, độ chính xác ký tự)."""
    model.eval()
    tot_loss = tot_correct = tot = 0
    for x, y in make_batches(stream, seq_len, seq_len, 256, False, device):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _ = model(x)
        tot_loss += nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                                y.reshape(-1), reduction="sum").item()
        tot_correct += (logits.argmax(-1) == y).sum().item()
        tot += y.numel()
    return tot_loss / tot, tot_correct / tot


def load_checkpoint(path, device):
    """Trả về (model ở chế độ eval, vocab, checkpoint). vocab.json nằm cạnh file checkpoint."""
    ck = torch.load(path, map_location=device)
    vocab = Vocab.load(Path(path).parent / "vocab.json")
    # checkpoint LSTM cũ không có "arch"/"params": thông số nằm trong "cfg", lớp RNN tên "lstm"
    model = build_model(ck.get("arch", "lstm"), len(vocab), ck.get("params", ck["cfg"])).to(device)
    model.load_state_dict({k.replace("lstm.", "rnn.", 1): v for k, v in ck["model"].items()})
    return model.eval(), vocab, ck
