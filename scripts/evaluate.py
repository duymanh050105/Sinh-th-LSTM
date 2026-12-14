"""Đánh giá và so sánh các mô hình đã huấn luyện.

Chạy:  python scripts/evaluate.py [--models lstm gru transformer] [--n 200] [--couplets 2 4]
Với mỗi mô hình (cần có checkpoints/<model>/best.pt):
  1. loss, perplexity, độ chính xác ký tự trên tập val và test;
  2. sinh n bài (ép 6/8 tiếng và tự do) rồi đếm tỉ lệ bài đúng luật lục bát, lỗi đầu tiên gặp,
     và tỉ lệ vi phạm từng loại luật tính độc lập trên mọi cặp.
Cuối cùng in bảng so sánh. Dùng --n 0 để bỏ qua bước 2.
"""
import argparse
import collections
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lucbat.engine import evaluate, load_checkpoint, load_stream  # noqa: E402
from lucbat.generation import generate  # noqa: E402
from lucbat.models import ARCHS  # noqa: E402
from lucbat.rules import check_luc_bat, clean_line, is_bang, rhyme_of  # noqa: E402


def violations(lines):
    """Đếm độc lập từng loại vi phạm. Trả về (số_cặp, Counter)."""
    words = [l.split() for l in lines]
    c = collections.Counter()
    for i in range(0, len(lines) - 1, 2):
        luc, bat = words[i], words[i + 1]
        if len(luc) != 6 or len(bat) != 8:
            c["sai_so_tieng"] += 1
            continue  # thiếu/thừa tiếng thì không xét vần, thanh
        if rhyme_of(luc[5]) != rhyme_of(bat[5]):
            c["sai_van_luc_bat"] += 1
        if not (is_bang(luc[5]) and is_bang(bat[5]) and is_bang(bat[7])):
            c["sai_thanh"] += 1
        if i + 3 < len(lines) and len(words[i + 2]) == 6 \
                and rhyme_of(bat[7]) != rhyme_of(words[i + 2][5]):
            c["sai_van_bat_luc"] += 1
    return len(lines) // 2, c


def rule_rate(model, vocab, device, args, couplets, constrain):
    torch.manual_seed(args.rng)
    ok_n, first, viol, pairs = 0, collections.Counter(), collections.Counter(), 0
    for _ in range(args.n):
        lines = [clean_line(l) for l in generate(model, vocab, device, "", None, couplets,
                                                 args.temperature, args.top_k, constrain)]
        lines = [l for l in lines if l] or [""]
        ok, why = check_luc_bat(lines) if len(lines) % 2 == 0 else (False, "so_cau_le")
        ok_n += ok
        first[why] += 1
        p, v = violations(lines)
        pairs += p
        viol.update(v)
    print(f"  [{'ép 6/8' if constrain else 'tự do '}] {couplets} cặp ({2 * couplets} câu): "
          f"đúng luật {ok_n}/{args.n} = {100 * ok_n / args.n:.1f}%")
    print("     lỗi đầu tiên: " + (", ".join(f"{w}={c}" for w, c in first.most_common() if w != "ok") or "không"))
    print(f"     vi phạm trên mọi cặp (tổng {pairs} cặp): " +
          (", ".join(f"{w}={100 * c / pairs:.1f}%" for w, c in sorted(viol.items())) or "không"))
    return 100 * ok_n / args.n


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # in được tiếng Việt trên Windows (mặc định cp1252)
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=ARCHS, default=list(ARCHS))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints"), help="thư mục chứa <model>/best.pt")
    ap.add_argument("--n", type=int, default=200, help="số bài sinh mỗi cấu hình (0 = bỏ qua)")
    ap.add_argument("--couplets", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--rng", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in args.models:
        path = Path(args.ckpt_dir) / name / "best.pt"
        if not path.exists():
            print(f"[bỏ qua] chưa có {path}\n")
            continue
        model, vocab, ck = load_checkpoint(path, device)
        row = {"model": name, "params": sum(p.numel() for p in model.parameters()), "epoch": ck["epoch"]}
        print(f"=== {name} (epoch {ck['epoch']}, {row['params']:,} tham số)")
        for split in ("val", "test"):
            stream = load_stream(ROOT / ck["cfg"]["data_dir"] / f"{split}.txt", vocab, device)
            loss, acc = evaluate(model, stream, ck["cfg"]["seq_len"], device)
            print(f"  {split:5s}: loss {loss:.4f} | ppl {math.exp(loss):.3f} | acc {acc:.4f}")
            if split == "test":
                row |= {"loss": loss, "ppl": math.exp(loss), "acc": acc}
        if args.n:
            for constrain in (True, False):
                for k in args.couplets:
                    rate = rule_rate(model, vocab, device, args, k, constrain)
                    if constrain:
                        row[f"luat_{k}"] = rate
        rows.append(row)
        print()

    if rows:
        ks = [f"luat_{k}" for k in args.couplets] if args.n else []
        print("=== So sánh (loss/ppl/acc trên test; đúng luật khi ép 6/8, %)")
        print(f"{'mô hình':12s}{'epoch':>6s}{'tham số':>12s}{'loss':>8s}{'ppl':>8s}{'acc':>8s}" +
              "".join(f"{k.replace('luat_', 'luật ') + ' cặp':>12s}" for k in ks))
        for r in rows:
            print(f"{r['model']:12s}{r['epoch']:6d}{r['params']:12,d}{r['loss']:8.4f}{r['ppl']:8.3f}"
                  f"{r['acc']:8.4f}" + "".join(f"{r[k]:11.1f}%" for k in ks))


if __name__ == "__main__":
    main()
