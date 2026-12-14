"""Huấn luyện mô hình ngôn ngữ mức ký tự trên thơ lục bát.

Chạy:  python scripts/train.py --model lstm|gru|rnn|transformer [--epochs 100] [--resume]
Lưu vào checkpoints/<model>/: best.pt (val loss thấp nhất), last.pt (mỗi epoch),
                              vocab.json, log.csv
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lucbat.data import Vocab, poems_to_stream, read_poems  # noqa: E402
from lucbat.engine import evaluate, load_stream, make_batches  # noqa: E402
from lucbat.models import ARCHS, build_model  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=ARCHS, default="lstm")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--patience", type=int, help="early stopping: số epoch không cải thiện val loss (0 = tắt)")
    ap.add_argument("--max-steps", type=int, help="giới hạn số bước mỗi epoch (để chạy thử)")
    return ap.parse_args()


def make_lr_schedule(lr0, total_steps):
    """Warmup tuyến tính rồi giảm cosine về 5% lr."""
    warmup = min(500, total_steps // 10)

    def lr_at(step):
        if step < warmup:
            return lr0 * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return lr0 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    return lr_at


def train_one_epoch(model, opt, scaler, stream, cfg, lr_at, step, steps_per_epoch, device, epoch):
    """Huấn luyện một epoch. Trả về (loss trung bình, số bước đã chạy tính đến hết epoch)."""
    model.train()
    total_loss, n = 0.0, 0
    batches = make_batches(stream, cfg["seq_len"], cfg["stride"], cfg["batch_size"], True, device)
    for bi, (x, y) in enumerate(batches):
        if bi >= steps_per_epoch:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        step += 1
        total_loss += loss.item()
        n += 1
        if bi % 200 == 0:
            print(f"  epoch {epoch + 1} bước {bi}/{steps_per_epoch} loss {total_loss / n:.4f}", flush=True)
    return total_loss / n, step


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg["epochs"] = args.epochs or cfg["epochs"]
    arch, params, lr0 = args.model, cfg["models"][args.model], cfg["lr"][args.model]
    assert arch != "transformer" or cfg["seq_len"] <= params["max_len"], "max_len phải >= seq_len"
    patience = args.patience if args.patience is not None else cfg.get("early_stop_patience", 0)

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckdir = ROOT / cfg["checkpoint_dir"] / arch
    ckdir.mkdir(parents=True, exist_ok=True)

    # dữ liệu
    data_dir = ROOT / cfg["data_dir"]
    train_poems = read_poems(data_dir / "train.txt")
    vocab = Vocab.build("\n\n".join(train_poems))
    vocab.save(ckdir / "vocab.json")
    train_s = poems_to_stream(train_poems, vocab).to(torch.uint8).to(device)
    val_s = load_stream(data_dir / "val.txt", vocab, device)
    print(f"mô hình={arch} | device={device} | vocab={len(vocab)} | "
          f"train={len(train_s):,} ký tự | val={len(val_s):,}")

    # mô hình, optimizer, lịch lr
    model = build_model(arch, len(vocab), params).to(device)
    print(f"tham số: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    steps_per_epoch = (len(train_s) - cfg["seq_len"] - 1) // cfg["stride"] // cfg["batch_size"]
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    lr_at = make_lr_schedule(lr0, steps_per_epoch * cfg["epochs"])

    # tiếp tục huấn luyện (nếu có) hoặc bắt đầu log mới
    start_epoch, best_val, step, bad_epochs = 0, float("inf"), 0, 0
    log_path = ckdir / "log.csv"
    if args.resume and (ckdir / "last.pt").exists():
        ck = torch.load(ckdir / "last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_val, step = ck["epoch"], ck["best_val"], ck["step"]
        bad_epochs = ck.get("bad_epochs", 0)
        print(f"tiếp tục từ epoch {start_epoch}, best_val={best_val:.4f}")
    elif log_path.exists():
        log_path.unlink()
    if not log_path.exists():
        log_path.write_text("epoch,train_loss,val_loss,val_ppl,val_acc,lr,seconds\n")

    for epoch in range(start_epoch, cfg["epochs"]):
        t0 = time.time()
        train_loss, step = train_one_epoch(model, opt, scaler, train_s, cfg, lr_at, step,
                                           steps_per_epoch, device, epoch)
        val_loss, val_acc = evaluate(model, val_s, cfg["seq_len"], device)
        secs = time.time() - t0
        vram = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
        print(f"epoch {epoch + 1}/{cfg['epochs']} | train {train_loss:.4f} | val {val_loss:.4f} "
              f"(ppl {math.exp(val_loss):.2f}, acc {val_acc:.3f}) | {secs:.0f}s | VRAM đỉnh {vram:.2f} GB",
              flush=True)
        with open(log_path, "a") as f:
            f.write(f"{epoch + 1},{train_loss:.5f},{val_loss:.5f},{math.exp(val_loss):.4f},"
                    f"{val_acc:.4f},{lr_at(step):.6f},{secs:.0f}\n")

        # lưu checkpoint
        state = {"model": model.state_dict(), "arch": arch, "params": params, "cfg": cfg,
                 "epoch": epoch + 1}
        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            torch.save(state | {"val_loss": val_loss}, ckdir / "best.pt")
            print(f"  -> lưu best.pt (val {val_loss:.4f})", flush=True)
        else:
            bad_epochs += 1
        torch.save(state | {"opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "best_val": best_val, "step": step, "bad_epochs": bad_epochs},
                   ckdir / "last.pt")

        if patience and bad_epochs >= patience:
            print(f"early stopping: {bad_epochs} epoch không cải thiện val loss "
                  f"(tốt nhất {best_val:.4f}), dừng ở epoch {epoch + 1}", flush=True)
            break


if __name__ == "__main__":
    main()
