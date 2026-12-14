"""Sinh thơ lục bát từ mô hình đã huấn luyện.

Ví dụ:
  python scripts/generate.py --couplets 2
  python scripts/generate.py --model gru --seed "trăng thu" --couplets 3 --temperature 0.8
  python scripts/generate.py --acrostic "mùa xuân" --temperature 0.8   (mỗi tiếng mở đầu một câu)
Mặc định ép đúng nhịp 6-8 tiếng; thêm --free để tắt ràng buộc.
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lucbat.engine import load_checkpoint  # noqa: E402
from lucbat.generation import generate  # noqa: E402
from lucbat.models import ARCHS  # noqa: E402
from lucbat.rules import check_luc_bat, clean_line  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # in được tiếng Việt trên Windows (mặc định cp1252)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=ARCHS, default="lstm")
    ap.add_argument("--ckpt", help="đường dẫn checkpoint (mặc định checkpoints/<model>/best.pt)")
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
    model, vocab, _ = load_checkpoint(args.ckpt or ROOT / "checkpoints" / args.model / "best.pt", device)
    heads = args.acrostic.split() or None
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
