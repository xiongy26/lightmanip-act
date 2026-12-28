"""Train ACT on act_apple_plate_v1.npz. Self-contained PyTorch, no LeRobot.

Defaults are sized for an RTX 4060 Ti 16GB:
  batch 16, bf16 autocast, shared ResNet18 backbone, chunk 30 @10Hz.
If you hit CUDA OOM, lower --batch-size to 8 (and optionally raise
--grad-accum to 2 to keep the effective batch).

Examples:
  python train_act.py                          # default run
  python train_act.py --steps 20000            # shorter pilot
  python train_act.py --resume outputs/last.pt # continue training
  python train_act.py --no-pretrained          # offline, no weight download
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import ACTDataset, compute_stats, load_npz, split_episodes
from model import ACT


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/act_apple_plate_v1.npz")
    p.add_argument("--out", default="outputs")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--chunk-size", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4, help="transformer LR")
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-3,
                   help="raised from 1e-4: 106-demo run overfit (train l1 0.005 vs val 0.039)")
    p.add_argument("--kl-weight", type=float, default=10.0)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=2,
                   help="Windows-safe default; set 0 if workers misbehave, "
                        "4-8 on Linux with many cores")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true",
                   help="do not download ImageNet weights for ResNet18")
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--val-every", type=int, default=2500)
    p.add_argument("--log-every", type=int, default=100)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def color_jitter(images, strength=0.2):
    """Per-sample brightness/contrast jitter on normalized images.
    Applied in normalized space as an approximation; cheap and effective
    enough for sim-to-sim color robustness."""
    B = images.shape[0]
    device = images.device
    bright = (torch.rand(B, 1, 1, 1, 1, device=device) - 0.5) * 2 * strength
    contrast = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) - 0.5) * 2 * strength
    mean = images.mean(dim=(2, 3, 4), keepdim=True)
    return (images - mean) * contrast + mean + bright


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        state = batch["state"].to(device, non_blocking=True)
        actions = batch["actions"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, _, _ = model(images, state, actions=None)  # z = 0
        l1 = (pred.float() - actions).abs().mean(dim=-1)     # (B, chunk)
        total += (l1 * mask).sum().item()
        count += mask.sum().item()
    model.train()
    return total / max(count, 1)


def save_ckpt(path, model, opt, sched, step, args, stats, meta, best_val):
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "step": step,
        "args": vars(args),
        "stats": {k: v.tolist() for k, v in stats.items()},
        "meta": {k: meta[k] for k in ("task", "fps", "cameras",
                                       "image_size_wh", "state_names")
                 if k in meta},
        "best_val": best_val,
    }, path)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
             "  WARNING: no CUDA GPU found, training on CPU will be very slow"))

    episodes, meta = load_npz(args.data)
    train_idx, val_idx = split_episodes(len(episodes), args.val_frac, args.seed)
    stats = compute_stats(episodes, train_idx)
    print(f"episodes: {len(episodes)}  train {len(train_idx)}  val {len(val_idx)}")
    print(f"task: {meta.get('task')}  fps: {meta.get('fps')}  "
          f"cameras: {meta.get('cameras')}")

    train_ds = ACTDataset(episodes, train_idx, args.chunk_size, stats, augment=True)
    val_ds = ACTDataset(episodes, val_idx, args.chunk_size, stats)
    print(f"train samples: {len(train_ds)}  val samples: {len(val_ds)}")

    loader_kw = dict(num_workers=args.num_workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            **loader_kw)

    model = ACT(chunk_size=args.chunk_size,
                pretrained_backbone=not args.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params / 1e6:.1f}M")

    backbone_params = list(model.backbone.parameters())
    other_params = [p for n, p in model.named_parameters()
                    if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": args.lr},
        {"params": backbone_params, "lr": args.lr_backbone},
    ], weight_decay=args.weight_decay)

    def lr_at(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        t = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    os.makedirs(args.out, exist_ok=True)
    step, best_val = 0, float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        step, best_val = ckpt["step"], ckpt.get("best_val", float("inf"))
        print(f"resumed from {args.resume} at step {step}")

    model.train()
    data_iter = iter(train_loader)
    t0 = time.time()
    run_l1 = run_kl = run_n = 0.0
    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            images = batch["images"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            images = color_jitter(images)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                pred, mu, logvar = model(images, state, actions=actions)
            l1 = ((pred.float() - actions).abs().mean(dim=-1) * mask).sum() \
                / mask.sum()
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
            loss = (l1 + args.kl_weight * 1e-4 * kl) / args.grad_accum
            # NOTE: kl_weight follows ACT convention (beta=10); the 1e-4
            # factor rescales because our L1 is per-dimension mean while the
            # original sums over chunk*action_dim. Effective beta ~1e-3 on
            # mean-L1 scale. Tune with --kl-weight if posterior collapses.
            loss.backward()
            run_l1 += l1.item(); run_kl += kl.item(); run_n += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1

        if step % args.log_every == 0:
            elapsed = time.time() - t0
            print(f"step {step}/{args.steps}  l1 {run_l1 / run_n:.4f}  "
                  f"kl {run_kl / run_n:.2f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{elapsed / 60:.1f} min elapsed", flush=True)
            run_l1 = run_kl = run_n = 0.0
        if step % args.val_every == 0 or step == args.steps:
            val_l1 = validate(model, val_loader, device)
            print(f"  val l1 (z=0): {val_l1:.4f}  best: {best_val:.4f}", flush=True)
            if val_l1 < best_val:
                best_val = val_l1
                save_ckpt(os.path.join(args.out, "best.pt"), model, opt, sched,
                          step, args, stats, meta, best_val)
                print("  saved outputs/best.pt", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_ckpt(os.path.join(args.out, "last.pt"), model, opt, sched,
                      step, args, stats, meta, best_val)

    print(f"done in {(time.time() - t0) / 60:.1f} min. "
          f"best val l1 {best_val:.4f}. Checkpoints in {args.out}/")


if __name__ == "__main__":
    main()
