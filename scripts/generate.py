"""Sinh thơ lục bát từ mô hình đã huấn luyện.

Ví dụ:
  python scripts/generate.py --couplets 2
  python scripts/generate.py --seed "trăng thu" --couplets 3 --temperature 0.8
  python scripts/generate.py --acrostic "mùa xuân" --temperature 0.8   (mỗi tiếng mở đầu một câu)
Mặc định ép đúng nhịp 6-8 tiếng; thêm --free để tắt ràng buộc.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lucbat.data import BOS, EOS, Vocab  # noqa: E402
from lucbat.model import PoetryLSTM  # noqa: E402
from lucbat.rules import clean_line, check_luc_bat  # noqa: E402


def load(ckpt, device):
    ck = torch.load(ckpt, map_location=device)
    cfg = ck["cfg"]
    vocab = Vocab(json.loads((Path(ckpt).parent / "vocab.json").read_text(encoding="utf-8")))
    vocab.itos = json.loads((Path(ckpt).parent / "vocab.json").read_text(encoding="utf-8"))
    vocab.stoi = {c: i for i, c in enumerate(vocab.itos)}
    model = PoetryLSTM(len(vocab), cfg["embed_size"], cfg["hidden_size"],
                       cfg["num_layers"], 0.0).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), vocab


def sample(logits, temperature, top_k):
    logits = logits / max(temperature, 1e-5)
    if top_k:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[-1], float("-inf"))
    return torch.multinomial(torch.softmax(logits, -1), 1).item()


@torch.no_grad()
def generate(model, vocab, device, seed="", heads=None, couplets=2, temperature=0.8,
             top_k=20, constrain=True, max_word_len=7):
    """Trả về danh sách câu. Ràng buộc: câu lục 6 tiếng, câu bát 8 tiếng."""
    sp, nl = vocab.stoi[" "], vocab.stoi["\n"]
    bos, eos = vocab.stoi[BOS], vocab.stoi[EOS]
    forbidden = [vocab.stoi[c] for c in (BOS, EOS, "\u0000")]
    n_lines = len(heads) if heads else couplets * 2
    hidden, lines = None, []

    def feed(ids):
        nonlocal hidden
        x = torch.tensor([ids], device=device)
        out, hidden = model(x, hidden)
        return out[0, -1]

    logits = feed([bos])
    if seed:  # câu mở đầu do người dùng đưa vào
        ids = vocab.encode(clean_line(seed) + "\n")
        logits = feed(ids)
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
            if ch == " ":
                nsp, wlen = nsp + 1, 0
            else:
                wlen += 1
            logits = feed([i])
        lines.append(line.strip())
        logits = feed([nl])
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/best.pt"))
    ap.add_argument("--seed", default="", help="câu mở đầu (nên là câu lục 6 tiếng)")
    ap.add_argument("--acrostic", default="", help="các tiếng mở đầu từng câu, cách nhau bằng dấu cách")
    ap.add_argument("--couplets", type=int, default=2, help="số cặp lục-bát")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--n", type=int, default=1, help="số bài sinh ra")
    ap.add_argument("--free", action="store_true", help="không ép nhịp 6-8")
    ap.add_argument("--rng", type=int, help="seed ngẫu nhiên")
    args = ap.parse_args()

    if args.rng is not None:
        torch.manual_seed(args.rng)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = load(args.ckpt, device)
    heads = args.acrostic.split() if args.acrostic else None
    for k in range(args.n):
        lines = generate(model, vocab, device, args.seed, heads, args.couplets,
                         args.temperature, args.top_k, not args.free)
        print("\n".join(lines))
        if len(lines) % 2 == 0:
            ok, why = check_luc_bat([clean_line(l) for l in lines])
            print(f"[kiểm tra luật: {'đúng' if ok else 'sai (' + why + ')'}]")
        if k < args.n - 1:
            print()


if __name__ == "__main__":
    main()
