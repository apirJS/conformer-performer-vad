#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train Conformer(+Performer) VAD on pre-generated .npy features/labels.

- Reads train.csv / val.csv from data_dir
- AMP mixed precision + gradient accumulation (fits ~4GB VRAM)
- Per-step metrics on tqdm (loss, acc, prec, rec, F1, throughput, LR, mem)
- Cosine / Inverse-Sqrt LR scheduler with warmup (or --sched none)
- Saves timestamped checkpoints + latest.ckpt + best_model.pth + best.ckpt
"""
import argparse, os, math, csv, json, time
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from performer_pytorch import (
    SelfAttention as PerformerSelfAttention,
)  # FAVOR+ linear attention

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def set_seed(seed=42):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------- Data ----------
class NPYDataset(Dataset):
    def __init__(self, manifest_csv: Path):
        df = pd.read_csv(manifest_csv)
        self.rows = df.to_dict("records")
        self.root = manifest_csv.parent

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            # Load with memory mapping for efficiency
            f = np.load(
                self.root / r["feature_path"], allow_pickle=False, mmap_mode="r"
            )
            y = np.load(self.root / r["label_path"], allow_pickle=False, mmap_mode="r")

            # Guard against corrupted npy
            if not np.isfinite(f).all() or not np.isfinite(y).all():
                return None, None

            # Create writable copy before converting to tensor to avoid warning
            # This is necessary because mmap_mode="r" creates read-only arrays
            return torch.from_numpy(np.array(f)).float(), torch.from_numpy(np.array(y)).long()
        except Exception as e:
            print(f"Error loading {r['feature_path']}: {e}")
            return None, None


def pad_collate(batch):
    batch = [b for b in batch if b[0] is not None]
    if not batch:
        return None, None, None
    n = len(batch)
    n_mels = batch[0][0].shape[0]
    T = max(x[0].shape[1] for x in batch)
    feats = torch.zeros(n, T, n_mels)  # [B, T, n_mels]
    labels = torch.zeros(n, T)
    masks = torch.zeros(n, T, dtype=torch.bool)
    for i, (f, y) in enumerate(batch):
        t = f.shape[1]
        feats[i, :t] = f.t()  # [T, n_mels]

        # Handle mismatched dimensions safely
        if len(y) > t:
            # Truncate labels if longer than features
            labels[i, :t] = y[:t]
        else:
            # Use all available labels if shorter or equal
            labels[i, : len(y)] = y

        masks[i, :t] = True
    return feats, labels, masks


# ---------- Model ----------
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.swish = Swish()
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, T, D]
        y = self.ln(x)
        y = y.transpose(1, 2)  # [B, D, T]
        y = self.pw1(y)
        y = self.glu(y)  # [B, D, T]
        y = self.dw(y)
        y = self.bn(y)
        y = self.swish(y)
        y = self.pw2(y)
        y = y.transpose(1, 2)  # [B, T, D]
        return self.dropout(y)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(self.ln(x))


class ConformerPerformerBlock(nn.Module):
    def __init__(
        self,
        d_model=192,
        n_heads=4,
        d_ff=4 * 192,
        kernel_size=31,
        dropout=0.1,
        nb_features=None,
    ):
        super().__init__()
        self.ff1 = FeedForward(d_model, d_ff, dropout)
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = PerformerSelfAttention(
            dim=d_model,
            heads=n_heads,
            causal=False,
            dropout=dropout,
            nb_features=nb_features,
        )
        self.conv = ConformerConvModule(d_model, kernel_size, dropout)
        self.ff2 = FeedForward(d_model, d_ff, dropout)
        self.final_ln = nn.LayerNorm(d_model)  # Final LayerNorm per Conformer paper

    def forward(self, x, mask=None):
        # Macaron-FFN (half-step)
        x = x + 0.5 * self.ff1(x)

        # ---- Performer attention in FP32 to avoid FP16 overflow ----
        h = self.attn_ln(x)
        # disable autocast locally, compute attention in float32
        with torch.autocast(device_type=h.device.type, enabled=False):
            a = self.attn(h.float(), mask=mask)
        a = a.to(x.dtype)
        x = x + a

        # Convolution module (safe under autocast)
        x = x + self.conv(x)

        # Second FFN (half-step)
        x = x + 0.5 * self.ff2(x)

        # Final LayerNorm per Conformer paper specification
        x = self.final_ln(x)
        return x


class VADConformerPerformer(nn.Module):
    def __init__(
        self,
        n_mels=64,
        d_model=192,
        n_heads=4,
        d_ff=768,
        n_layers=8,
        kernel_size=31,
        dropout=0.1,
        nb_features=None,
    ):
        super().__init__()
        self.inp = nn.Linear(n_mels, d_model)
        self.inp_dropout = nn.Dropout(dropout)  # Per Conformer paper - dropout after input projection
        self.layers = nn.ModuleList(
            [
                ConformerPerformerBlock(
                    d_model, n_heads, d_ff, kernel_size, dropout, nb_features
                )
                for _ in range(n_layers)
            ]
        )
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 1)

    def forward(self, feats, mask):
        # feats: [B, T, n_mels]; mask: [B, T]=True for valid
        x = self.inp(feats)  # [B, T, D]
        x = self.inp_dropout(x)  # Apply dropout after input projection (per Conformer paper)
        for blk in self.layers:
            x = blk(x, mask=mask)
        x = self.ln(x)
        logits = self.out(x).squeeze(-1)  # [B, T]
        return logits


# ---------- Metrics ----------
def bin_metrics_from_logits(
    logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, thr: float = 0.5
) -> Dict[str, float]:
    with torch.no_grad():
        if logits.isnan().any() or labels.isnan().any():
            return {"acc": 0.0, "prec": 0.0, "rec": 0.0, "f1": 0.0}
        probs = torch.sigmoid(logits)
        m = mask.bool()
        if m.sum() == 0:
            return {"acc": 0.0, "prec": 0.0, "rec": 0.0, "f1": 0.0}
        p = (probs[m] >= thr).float()
        y = labels[m]
        tp = (p * y).sum().item()
        fp = (p * (1 - y)).sum().item()
        fn = ((1 - p) * y).sum().item()
        tn = (((1 - p) * (1 - y))).sum().item()
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
        return {"acc": acc, "prec": prec, "rec": rec, "f1": f1}


def eer_from_logits(
    logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor
) -> float:
    with torch.no_grad():
        if logits.isnan().any() or labels.isnan().any():
            return 1.0
        m = mask.bool()
        if m.sum() == 0:
            return 0.5
        scores = torch.sigmoid(logits[m]).cpu().numpy()
        y = labels[m].cpu().numpy()
        P = y.sum()
        N = (1 - y).sum()
        if P == 0 or N == 0:
            return 0.5
        idx = np.argsort(scores)
        scores_sorted = scores[idx]
        y_sorted = y[idx]
        best_diff = 1e9
        eer = 1.0
        tps, fps = P, N
        for i in range(len(scores_sorted)):
            if y_sorted[i] == 1:
                tps -= 1
            else:
                fps -= 1
            fpr = fps / N
            fnr = 1 - (tps / P)
            d = abs(fpr - fnr)
            if d < best_diff:
                best_diff = d
                eer = (fpr + fnr) / 2.0
        return float(eer)


# ---------- Scheduler helpers ----------
def build_scheduler(opt, name: str, warmup_steps: int, total_steps: int, min_lr: float):
    name = (name or "none").lower()
    if name == "none":
        return None

    base_lr = opt.param_groups[0]["lr"]
    min_lr_ratio = (
        float(min_lr) / float(base_lr) if (min_lr is not None and min_lr > 0) else 0.0
    )

    if name == "cosine":

        def lr_lambda(step_idx: int):
            step = max(0, step_idx)
            if warmup_steps > 0 and step < warmup_steps:
                return (step + 1) / float(max(1, warmup_steps))
            if total_steps <= warmup_steps:
                return 1.0
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            cos = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cos

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    if name == "invsqrt":

        def lr_lambda(step_idx: int):
            step = max(1, step_idx + 1)
            if warmup_steps > 0 and step <= warmup_steps:
                return step / float(max(1, warmup_steps))
            return (warmup_steps**0.5) / (step**0.5)

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    raise ValueError(f"Unknown scheduler '{name}'")


# ---------- Train ----------
def run_epoch(
    model,
    loader,
    opt,
    scaler,
    device,
    grad_accum=1,
    print_every=50,
    step_csv: Optional[Path] = None,
    batch_csv: Optional[Path] = None,
    epoch_idx: int = 1,
    scheduler=None,
):
    model.train()
    crit = nn.BCEWithLogitsLoss(reduction="none")
    opt.zero_grad(set_to_none=True)
    total_loss = 0.0
    opt_steps_this_epoch = 0

    # Optional CSV logging
    csv_writer = None
    csv_file = None
    if step_csv is not None:
        step_csv.parent.mkdir(parents=True, exist_ok=True)
        is_new = not step_csv.exists()
        csv_file = open(step_csv, "a", newline="")
        csv_writer = csv.writer(csv_file)
        if is_new:
            csv_writer.writerow(
                [
                    "epoch",
                    "step",
                    "opt_step",
                    "loss",
                    "acc",
                    "prec",
                    "rec",
                    "f1",
                    "lr",
                    "frames",
                    "samples_per_sec",
                    "frames_per_sec",
                    "gpu_mem_gb",
                ]
            )

    # Optional batch CSV logging
    batch_csv_writer = None
    batch_csv_file = None
    if batch_csv is not None:
        batch_csv.parent.mkdir(parents=True, exist_ok=True)
        is_new_batch = not batch_csv.exists()
        batch_csv_file = open(batch_csv, "a", newline="")
        batch_csv_writer = csv.writer(batch_csv_file)
        if is_new_batch:
            batch_csv_writer.writerow(
                [
                    "epoch",
                    "batch",
                    "loss",
                    "acc",
                    "prec",
                    "rec",
                    "f1",
                    "lr",
                    "frames",
                    "batch_size",
                    "gpu_mem_gb",
                ]
            )

    pbar = tqdm(loader, desc="Train", dynamic_ncols=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    opt_steps = 0

    for step, (feats, labels, mask) in enumerate(pbar, start=1):
        if feats is None:
            continue

        feats, labels, mask = feats.to(device), labels.to(device), mask.to(device)
        frames = int(mask.sum().item())
        micro_bs = feats.size(0)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(feats, mask)

            # sanitize logits (defensive)
            if not torch.isfinite(logits).all():
                print(f"Non-finite logits at step {step}; sanitizing.")
                logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)

            loss_mat = crit(logits, labels)
            loss = (loss_mat * mask.float()).sum() / (mask.float().sum() + 1e-9)

        if torch.isnan(loss):
            print(f"Warning: NaN loss at step {step}. Skipping.")
            opt.zero_grad(set_to_none=True)
            continue

        scaler.scale(loss / grad_accum).backward()

        did_opt_step = False
        if (step % grad_accum == 0) or (step == len(loader)):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            opt_steps += 1
            opt_steps_this_epoch += 1
            did_opt_step = True
            # step scheduler AFTER optimizer step
            if scheduler is not None:
                scheduler.step()

        # ----- per-step metrics -----
        with torch.no_grad():
            m = bin_metrics_from_logits(logits, labels, mask, thr=0.5)
            dt = max(1e-6, time.perf_counter() - t0)
            sps = micro_bs / dt
            fps = frames / dt
            lr = opt.param_groups[0]["lr"]
            mem_gb = 0.0
            if device.type == "cuda":
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

        # tqdm postfix every print_every micro-batches
        if (step % print_every == 0) or (step == len(loader)):
            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "f1": f"{m['f1']:.3f}",
                    "P": f"{m['prec']:.3f}",
                    "R": f"{m['rec']:.3f}",
                    "acc": f"{m['acc']:.3f}",
                    "sps": f"{sps:.1f}",
                    "fps": f"{fps/1e3:.1f}k",
                    "lr": f"{lr:.2e}",
                    "mem": f"{mem_gb:.2f}G" if device.type == "cuda" else "cpu",
                }
            )

        # optional CSV log per micro-batch (step-level)
        if csv_writer is not None:
            csv_writer.writerow(
                [
                    epoch_idx,
                    step,
                    opt_steps if did_opt_step else "",
                    float(loss.item()),
                    float(m["acc"]),
                    float(m["prec"]),
                    float(m["rec"]),
                    float(m["f1"]),
                    float(lr),
                    int(frames),
                    float(sps),
                    float(fps),
                    float(mem_gb),
                ]
            )

        # optional CSV log per batch
        if batch_csv_writer is not None:
            batch_csv_writer.writerow(
                [
                    epoch_idx,
                    step,
                    float(loss.item()),
                    float(m["acc"]),
                    float(m["prec"]),
                    float(m["rec"]),
                    float(m["f1"]),
                    float(lr),
                    int(frames),
                    int(micro_bs),
                    float(mem_gb),
                ]
            )

        total_loss += float(loss.item())
        t0 = time.perf_counter()  # reset for next step throughput

    if csv_file is not None:
        csv_file.close()
    if batch_csv_file is not None:
        batch_csv_file.close()

    return total_loss / max(1, len(loader)), opt_steps_this_epoch


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    crit = nn.BCEWithLogitsLoss(reduction="none")
    total_loss = 0.0
    all_logits = []
    all_labels = []
    all_masks = []
    for feats, labels, mask in tqdm(loader, desc="Val", dynamic_ncols=True):
        if feats is None:
            continue
        feats, labels, mask = feats.to(device), labels.to(device), mask.to(device)
        logits = model(feats, mask)
        if not torch.isfinite(logits).all():
            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
        loss = (crit(logits, labels) * mask.float()).sum() / (mask.float().sum() + 1e-9)
        total_loss += float(loss.item())
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
        all_masks.append(mask.cpu())

    if not all_logits:
        return {
            "loss": float("nan"),
            "f1": 0,
            "eer": 1.0,
            "acc": 0,
            "prec": 0,
            "rec": 0,
        }

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    masks = torch.cat(all_masks)
    metrics = bin_metrics_from_logits(logits, labels, masks, 0.5)
    metrics["eer"] = eer_from_logits(logits, labels, masks)
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_dir",
        type=Path,
        default="D:/belajar/audio/vad/1.0.0/datasets",
        help="Directory containing train.csv/val.csv and features/, labels/",
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default="D:/belajar/audio/vad/1.0.0/training-results-small",
    )
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument(
        "--grad_accum", type=int, default=2, help="Accumulate steps to fit VRAM"
    )
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_heads", type=int, default=2)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--kernel_size", type=int, default=31)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--nb_features",
        type=int,
        default=None,
        help="Performer random features; None = d_model // 2 (recommended)",
    )
    ap.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to checkpoint file to resume training from",
    )
    ap.add_argument(
        "--print_every",
        type=int,
        default=50,
        help="Update tqdm postfix every N micro-batches",
    )
    ap.add_argument(
        "--log_steps_csv",
        type=Path,
        default=None,
        help="If set, append per-step metrics to this CSV file",
    )
    ap.add_argument(
        "--log_batches_csv",
        type=Path,
        default="D:/belajar/audio/vad/1.0.0/training-results/train_log_small_64.csv",
        help="If set, append per-batch metrics to this CSV file",
    )
    ap.add_argument(
        "--keep_last_k",
        type=int,
        default=0,
        help="Keep only last K epoch checkpoints (<=0 disables)",
    )

    # Scheduler args
    ap.add_argument(
        "--sched",
        type=str,
        default="cosine",
        choices=["none", "cosine", "invsqrt"],
        help="LR scheduler: none | cosine | invsqrt",
    )
    ap.add_argument(
        "--warmup_steps", type=int, default=2000, help="Warmup steps for scheduler"
    )
    ap.add_argument(
        "--min_lr", type=float, default=1e-5, help="Final/min LR for cosine scheduler"
    )

    args = ap.parse_args()
    set_seed(args.seed)

    args.data_dir = Path(args.data_dir)
    args.out_dir = Path(args.out_dir)
    if args.resume is not None:
        args.resume = Path(args.resume)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Auto-resume from latest.ckpt if not specified
    if args.resume is None:
        auto = args.out_dir / "latest.ckpt"
        if auto.exists():
            print(f"Auto-resume: found {auto}")
            args.resume = auto

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = NPYDataset(args.data_dir / "train.csv")
    val_ds = NPYDataset(args.data_dir / "val.csv")
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=pad_collate,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=pad_collate,
        num_workers=0,
    )

    # Apply d_model // 2 rule for nb_features if not specified
    nb_features = (
        args.nb_features if args.nb_features is not None else args.d_model // 2
    )

    model = VADConformerPerformer(
        n_mels=64,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=4 * args.d_model,
        n_layers=args.n_layers,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        nb_features=nb_features,
    ).to(device)

    # Log model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    print(f"Performer nb_features: {nb_features} (d_model={args.d_model})")

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-6
    )
    scaler = torch.amp.GradScaler("cuda")

    # Compute steps for schedulers (optimizer steps, not micro-batches)
    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_opt_steps_all = args.epochs * steps_per_epoch

    best = {"f1": -1.0, "eer": 1.0}
    start_epoch = 1
    global_opt_steps_done = 0

    # Placeholder scheduler (built after resume so last_epoch is correct)
    scheduler = None

    # Resume (if requested or auto)
    if args.resume:
        if not args.resume.exists():
            print(f"Error: Checkpoint {args.resume} not found!")
            return
        print(f"Loading checkpoint from {args.resume}")
        try:
            # Allow pathlib.WindowsPath for compatibility with older checkpoints
            import pathlib

            torch.serialization.add_safe_globals(
                [pathlib.WindowsPath, pathlib.PosixPath]
            )
            checkpoint = torch.load(
                args.resume, map_location=device, weights_only=False
            )

            # Warn if arch args differ
            saved_args = checkpoint.get("args", {})
            mismatch = []
            for k in ["d_model", "n_heads", "n_layers", "kernel_size", "nb_features"]:
                if str(saved_args.get(k)) != str(getattr(args, k)):
                    mismatch.append(
                        f"{k}: saved={saved_args.get(k)} vs run={getattr(args, k)}"
                    )
            if mismatch:
                print(
                    "Architecture args differ from checkpoint:\n  "
                    + "\n  ".join(mismatch)
                )

            model.load_state_dict(checkpoint["model"])
            print(f"Loaded model (epoch {checkpoint.get('epoch', '?')})")

            if "opt" in checkpoint:
                opt.load_state_dict(checkpoint["opt"])
                print("Loaded optimizer")
            if "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
                print("Loaded scaler")

            start_epoch = checkpoint.get("epoch", 0) + 1
            global_opt_steps_done = checkpoint.get(
                "global_opt_steps", (start_epoch - 1) * steps_per_epoch
            )

            # best metrics
            if "val" in checkpoint:
                v = checkpoint["val"]
                if (
                    "f1" in v
                    and "eer" in v
                    and not math.isnan(v["f1"])
                    and not math.isnan(v["eer"])
                ):
                    best = {"f1": v["f1"], "eer": v["eer"]}
                    print(f"Loaded best: F1={best['f1']:.4f}, EER={best['eer']:.4f}")

            # also check best_metrics.json
            best_json = args.out_dir / "best_metrics.json"
            if best_json.exists():
                try:
                    with open(best_json, "r") as f:
                        v2 = json.load(f)
                    if (
                        "f1" in v2
                        and "eer" in v2
                        and not math.isnan(v2["f1"])
                        and not math.isnan(v2["eer"])
                    ):
                        if (v2["f1"] > best["f1"]) or (
                            abs(v2["f1"] - best["f1"]) < 1e-6
                            and v2["eer"] < best["eer"]
                        ):
                            best = {"f1": v2["f1"], "eer": v2["eer"]}
                            print(
                                f"Updated best from file: F1={best['f1']:.4f}, EER={best['eer']:.4f}"
                            )
                except Exception as e:
                    print(f"Warning: could not load best_metrics.json: {e}")

            print(
                f"Resuming from epoch {start_epoch}, global_opt_steps_done={global_opt_steps_done}"
            )

        except Exception as e:
            print(f"Error loading checkpoint: {e}\nStarting from scratch.")
            start_epoch = 1
            global_opt_steps_done = 0

    # Build scheduler AFTER computing resume information
    scheduler = build_scheduler(
        opt,
        name=args.sched,
        warmup_steps=args.warmup_steps,
        total_steps=total_opt_steps_all,
        min_lr=args.min_lr,
    )
    if scheduler is not None:
        # Set last_epoch to the correct value so next step() will be at the right position
        # Setting to global_opt_steps_done (not -1) because we haven't stepped yet in this session
        scheduler.last_epoch = int(global_opt_steps_done)
        print(
            f"Scheduler: {args.sched} | warmup={args.warmup_steps} | total_steps={total_opt_steps_all} | min_lr={args.min_lr}"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        tr_loss, opt_steps_epoch = run_epoch(
            model,
            train_loader,
            opt,
            scaler,
            device,
            grad_accum=args.grad_accum,
            print_every=args.print_every,
            step_csv=args.log_steps_csv,
            batch_csv=args.log_batches_csv,
            epoch_idx=epoch,
            scheduler=scheduler,
        )
        global_opt_steps_done += opt_steps_epoch

        val = evaluate(model, val_loader, device)
        print(
            f"train_loss={tr_loss:.4f} | val_loss={val['loss']:.4f} "
            f"F1={val['f1']:.4f} Acc={val['acc']:.4f} P={val['prec']:.4f} R={val['rec']:.4f} EER={val['eer']:.4f}"
        )

        # save checkpoint
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_name = f"checkpoint_epoch_{epoch:03d}_{timestamp}.ckpt"

        # Convert Path objects to strings for safe serialization
        ckpt_args = vars(args).copy()
        for key, value in ckpt_args.items():
            if isinstance(value, Path):
                ckpt_args[key] = str(value)

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "args": ckpt_args,
            "val": val,
            "global_opt_steps": global_opt_steps_done,
        }

        checkpoint_path = args.out_dir / checkpoint_name
        torch.save(ckpt, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_name}")

        # keep only last K
        if args.keep_last_k and args.keep_last_k > 0:
            ckpts = sorted(args.out_dir.glob("checkpoint_epoch_*.ckpt"))
            for p in ckpts[: -args.keep_last_k]:
                try:
                    p.unlink()
                except:
                    pass

        # latest.ckpt for easy resume
        torch.save(ckpt, args.out_dir / "latest.ckpt")

        # best by F1, tie-break by lower EER
        if not math.isnan(val["f1"]) and not math.isnan(val["eer"]):
            is_better = (val["f1"] > best["f1"]) or (
                abs(val["f1"] - best["f1"]) < 1e-6 and val["eer"] < best["eer"]
            )
            if is_better:
                best = {"f1": val["f1"], "eer": val["eer"]}
                best_model_name = f"best_model_epoch_{epoch:03d}_f1_{val['f1']:.4f}_eer_{val['eer']:.4f}.pth"
                torch.save(model.state_dict(), args.out_dir / best_model_name)
                torch.save(model.state_dict(), args.out_dir / "best_model.pth")
                with open(args.out_dir / "best_metrics.json", "w") as f:
                    json.dump(val, f, indent=2)
                # also save a full resumable best checkpoint
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(),
                        "args": ckpt_args,
                        "val": val,
                        "global_opt_steps": global_opt_steps_done,
                    },
                    args.out_dir / "best.ckpt",
                )
                print(f"New best: {best_model_name}")


if __name__ == "__main__":
    main()
