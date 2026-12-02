"""Huấn luyện LSTM mức ký tự trên thơ lục bát.

Chạy:  python scripts/train.py [--epochs 100] [--resume]
Lưu:   checkpoints/last.pt (mỗi epoch), checkpoints/best.pt (val loss thấp nhất),
       checkpoints/vocab.json, checkpoints/log.csv
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lucbat.data import Vocab, read_poems, poems_to_stream  # noqa: E402
from lucbat.model import PoetryLSTM  # noqa: E402


def make_batches(stream, seq_len, stride, batch_size, shuffle, device):
    """stream: tensor uint8 trên device. Sinh (x, y) với y = x dịch 1 ký tự."""
    n = (len(stream) - seq_len - 1) // stride
    starts = torch.arange(n, device=device) * stride
    if shuffle:
        starts = starts[torch.randperm(n, device=device)]
    offs = torch.arange(seq_len + 1, device=device)
    for i in range(0, n - batch_size + 1, batch_size):  # bỏ batch lẻ cuối
        idx = starts[i:i + batch_size, None] + offs[None, :]
        chunk = stream[idx].long()
        yield chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate(model, stream, cfg, device):
    model.eval()
    tot_loss = tot_correct = tot = 0
    for x, y in make_batches(stream, cfg["seq_len"], cfg["seq_len"], 256, False, device):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                           y.reshape(-1), reduction="sum")
        tot_loss += loss.item()
        tot_correct += (logits.argmax(-1) == y).sum().item()
        tot += y.numel()
    return tot_loss / tot, tot_correct / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, help="giới hạn số bước mỗi epoch (để chạy thử)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.epochs:
        cfg["epochs"] = args.epochs
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckdir = ROOT / cfg["checkpoint_dir"]
    ckdir.mkdir(exist_ok=True)

    data_dir = ROOT / cfg["data_dir"]
    train_poems, val_poems = read_poems(data_dir / "train.txt"), read_poems(data_dir / "val.txt")
    vocab = Vocab.build("\n\n".join(train_poems))
    (ckdir / "vocab.json").write_text(json.dumps(vocab.itos, ensure_ascii=False), encoding="utf-8")
    train_s = poems_to_stream(train_poems, vocab).to(torch.uint8).to(device)
    val_s = poems_to_stream(val_poems, vocab).to(torch.uint8).to(device)
    print(f"device={device} | vocab={len(vocab)} | train={len(train_s):,} ký tự | val={len(val_s):,}")

    model = PoetryLSTM(len(vocab), cfg["embed_size"], cfg["hidden_size"],
                       cfg["num_layers"], cfg["dropout"]).to(device)
    print(f"tham số: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = (len(train_s) - cfg["seq_len"] - 1) // cfg["stride"] // cfg["batch_size"]
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup = min(500, total_steps // 10)

    def lr_at(step):  # warmup tuyến tính rồi cosine về 5% lr
        if step < warmup:
            return cfg["lr"] * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return cfg["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_val, step = 0, float("inf"), 0
    log_path = ckdir / "log.csv"
    if args.resume and (ckdir / "last.pt").exists():
        ck = torch.load(ckdir / "last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_val, step = ck["epoch"], ck["best_val"], ck["step"]
        print(f"tiếp tục từ epoch {start_epoch}, best_val={best_val:.4f}")
    elif log_path.exists():
        log_path.unlink()
    if not log_path.exists():
        log_path.write_text("epoch,train_loss,val_loss,val_ppl,val_acc,lr,seconds\n")

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for bi, (x, y) in enumerate(make_batches(train_s, cfg["seq_len"], cfg["stride"],
                                                 cfg["batch_size"], True, device)):
            if bi >= steps_per_epoch:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, _ = model(x)
            loss = nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                               y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            step += 1
            run += loss.item()
            n += 1
            if bi % 200 == 0:
                print(f"  epoch {epoch + 1} bước {bi}/{steps_per_epoch} loss {run / n:.4f}", flush=True)
        val_loss, val_acc = evaluate(model, val_s, cfg, device)
        secs = time.time() - t0
        print(f"epoch {epoch + 1}/{cfg['epochs']} | train {run / n:.4f} | val {val_loss:.4f} "
              f"(ppl {math.exp(val_loss):.2f}, acc {val_acc:.3f}) | {secs:.0f}s", flush=True)
        with open(log_path, "a") as f:
            f.write(f"{epoch + 1},{run / n:.5f},{val_loss:.5f},{math.exp(val_loss):.4f},"
                    f"{val_acc:.4f},{lr_at(step):.6f},{secs:.0f}\n")
        state = {"model": model.state_dict(), "cfg": cfg, "epoch": epoch + 1}
        if val_loss < best_val:
            best_val = val_loss
            torch.save(state | {"val_loss": val_loss}, ckdir / "best.pt")
            print(f"  -> lưu best.pt (val {val_loss:.4f})", flush=True)
        torch.save(state | {"opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "best_val": best_val, "step": step}, ckdir / "last.pt")


if __name__ == "__main__":
    main()
