"""Sinh thơ lục bát từng ký tự, có ràng buộc 6/8 tiếng và hỗ trợ thơ tàng đầu."""
import torch

from .data import BOS, EOS
from .rules import clean_line


def sample(logits, temperature, top_k):
    logits = logits / max(temperature, 1e-5)
    if top_k:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[-1], float("-inf"))
    return torch.multinomial(torch.softmax(logits, -1), 1).item()


@torch.no_grad()
def generate(model, vocab, device, seed="", heads=None, couplets=2, temperature=0.8,
             top_k=20, constrain=True, max_word_len=7):
    """Trả về danh sách câu. Ràng buộc: câu lục 6 tiếng, câu bát 8 tiếng.

    seed: câu mở đầu do người dùng đưa vào; heads: các tiếng mở đầu từng câu (thơ tàng đầu).
    """
    sp, nl = vocab.stoi[" "], vocab.stoi["\n"]
    forbidden = [vocab.stoi[c] for c in (BOS, EOS, "\u0000")]
    n_lines = len(heads) if heads else couplets * 2
    hidden, lines = None, []

    def feed(ids):
        nonlocal hidden
        out, hidden = model(torch.tensor([ids], device=device), hidden)
        return out[0, -1]

    logits = feed([vocab.stoi[BOS]])
    if seed:
        logits = feed(vocab.encode(clean_line(seed) + "\n"))
        lines.extend(clean_line(seed).split("\n"))
    while len(lines) < n_lines:
        target = 6 if len(lines) % 2 == 0 else 8
        line, nsp, wlen = "", 0, 0
        if heads:  # tàng đầu: ép tiếng đầu câu
            head = clean_line(heads[len(lines)])
            logits = feed(vocab.encode(head))
            line, nsp, wlen = head, head.count(" "), len(head.split()[-1])
        for _ in range(80):
            lg = logits.clone()
            lg[forbidden] = float("-inf")
            if constrain:
                if nsp >= target - 1:   # đang ở tiếng cuối: không được thêm tiếng mới
                    lg[sp] = float("-inf")
                    if wlen == 0:
                        lg[nl] = float("-inf")
                else:                   # chưa đủ tiếng: không được xuống dòng
                    lg[nl] = float("-inf")
                    if wlen == 0:
                        lg[sp] = float("-inf")
                if wlen >= max_word_len and nsp >= target - 1:
                    lg[:] = float("-inf")
                    lg[nl] = 0.0
            i = sample(lg, temperature, top_k)
            if i == nl:
                break
            ch = vocab.itos[i]
            line += ch
            nsp, wlen = (nsp + 1, 0) if ch == " " else (nsp, wlen + 1)
            logits = feed([i])
        lines.append(line.strip())
        logits = feed([nl])
    return lines
