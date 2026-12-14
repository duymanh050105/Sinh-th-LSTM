"""Gộp + lọc thơ lục bát từ nhiều nguồn -> data/processed/{train,val,test}.txt

Nguồn:
  fsoft     data/raw/fsoft/poems_dataset.csv        (fsoft-ailab/Poem-Generator)
  phamson02 data/raw/phamson02/poems_dataset.csv    (phamson02/vietnamese-poetry-corpus)
(truongpdd/vietnamese_poetry trùng 100% với fsoft nên không dùng.)

Chạy: python scripts/prepare_data.py [--loose]
Mỗi đoạn thơ cách nhau một dòng trống; mỗi dòng là một câu thơ.
"""
import argparse
import collections
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lucbat.rules import clean_line, segment_luc_bat  # noqa: E402

SOURCES = [
    ("fsoft", "data/raw/fsoft/poems_dataset.csv", "luc bat"),
    ("phamson02", "data/raw/phamson02/poems_dataset.csv", "lục bát"),
]


def read_source(path, genre):
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["genre"] == genre:
                yield row["content"]


def couplets_of(seg):
    lines = seg.split("\n")
    return [(lines[i], lines[i + 1]) for i in range(0, len(lines), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/processed"))
    ap.add_argument("--loose", action="store_true", help="bỏ kiểm tra thanh bằng/trắc")
    ap.add_argument("--min-couplets", type=int, default=2, help="số cặp tối thiểu mỗi đoạn")
    ap.add_argument("--max-seen", type=float, default=0.5,
                    help="bỏ đoạn nếu hơn tỉ lệ này số cặp đã xuất hiện trước đó")
    ap.add_argument("--min-word-freq", type=int, default=2,
                    help="bỏ đoạn chứa tiếng xuất hiện <= số lần này (nhiều khả năng gõ sai)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    csv.field_size_limit(10**9)
    stats = collections.Counter()

    # 1) cắt đoạn hợp lệ, khử trùng theo cặp; mỗi đoạn mang `gid` = id bài gốc
    seen, kept, gid = set(), [], 0
    for name, path, genre in SOURCES:
        p = ROOT / path
        if not p.exists():
            print(f"[bo qua] khong thay {path}")
            continue
        for content in read_source(p, genre):
            gid += 1
            lines = [clean_line(l) for l in content.splitlines()]
            lines = [l for l in lines if l]
            segs = segment_luc_bat(lines, strict_tone=not args.loose,
                                   min_couplets=args.min_couplets)
            stats[f"{name}:bai"] += 1
            if not segs:
                stats[f"{name}:bai_bi_loai"] += 1
            for seg in segs:
                cps = couplets_of(seg)
                if sum(c in seen for c in cps) / len(cps) > args.max_seen:
                    stats[f"{name}:doan_trung"] += 1
                    continue
                seen.update(cps)
                kept.append((gid, seg))
                stats[f"{name}:doan_giu"] += 1

    # 2) lọc nhiễu: chữ số, câu lặp, tiếng hiếm (nhiều khả năng gõ sai)
    freq = collections.Counter(w for _, seg in kept for w in seg.split())
    clean = []
    for g, seg in kept:
        lines = seg.split("\n")
        words = seg.split()
        if any(w.isdigit() or any(ch.isdigit() for ch in w) for w in words):
            stats["loc:co_chu_so"] += 1
        elif any(ch in "fjwz" for ch in seg):
            stats["loc:chu_cai_nuoc_ngoai"] += 1
        elif len(set(lines)) < len(lines):
            stats["loc:lap_cau"] += 1
        elif any(len(set(l.split())) <= 2 for l in lines):
            stats["loc:cau_lap_tieng"] += 1
        elif any(freq[w] <= args.min_word_freq for w in words):
            stats["loc:tieng_hiem"] += 1
        else:
            clean.append((g, seg))

    # 3) chia train/val/test THEO BÀI GỐC (tránh rò rỉ giữa các đoạn cùng bài)
    gids = sorted({g for g, _ in clean})
    rng = random.Random(args.seed)
    rng.shuffle(gids)
    k = max(1, len(gids) // 20)
    group_split = {}
    for i, g in enumerate(gids):
        group_split[g] = "test" if i < k else "val" if i < 2 * k else "train"
    splits = {"train": [], "val": [], "test": []}
    for g, seg in clean:
        splits[group_split[g]].append(seg)
    # 3b) bỏ khỏi val/test mọi đoạn có cặp đã xuất hiện trong train (bài trùng giữa các nguồn)
    train_cps = {c for seg in splits["train"] for c in couplets_of(seg)}
    for name in ("val", "test"):
        before = len(splits[name])
        splits[name] = [seg for seg in splits[name]
                        if not any(c in train_cps for c in couplets_of(seg))]
        stats[f"loc:{name}_trung_train"] += before - len(splits[name])
    for items in splits.values():
        rng.shuffle(items)

    for k_, v in sorted(stats.items()):
        print(f"{k_:28s} {v}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        (out / f"{name}.txt").write_text("\n\n".join(items) + "\n", encoding="utf-8")
        print(f"{name}: {len(items)} đoạn")


if __name__ == "__main__":
    main()
