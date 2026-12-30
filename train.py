"""FGSF-Net training with budget tracking, mixed precision, and checkpoint resume."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fgsf.models import FGSFNet
from fgsf.metrics import compute_metrics, youdens_j_threshold
from fgsf.data import MemmapFaceDataset, SyntheticDataset, build_train_transform, build_val_transform


# ---------------------------------------------------------------------------
# Mixup
# ---------------------------------------------------------------------------
def mixup_data(x, y, alpha=0.8):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def mixup_criterion(criterion, logits, ya, yb, lam):
    return lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)


# ---------------------------------------------------------------------------
# Cosine schedule with linear warmup
# ---------------------------------------------------------------------------
def cosine_lr(epoch, warmup, total):
    if epoch < warmup:
        return 0.01 + 0.99 * epoch / max(warmup, 1)
    progress = (epoch - warmup) / max(total - warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Budget log
# ---------------------------------------------------------------------------
BUDGET_LOG = None


def log_budget(run_name, elapsed_min, run_dir):
    path = os.path.join(run_dir, 'budget.log')
    cumulative = 0.0
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 3:
                    try:
                        cumulative = float(parts[2])
                    except ValueError:
                        pass
    cumulative += elapsed_min
    with open(path, 'a') as f:
        f.write(f'{run_name},{elapsed_min:.1f},{cumulative:.1f}\n')
    return cumulative


# ---------------------------------------------------------------------------
# Train / val one epoch
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch, args):
    model.train()
    total_loss, n = 0.0, 0
    optimizer.zero_grad(set_to_none=True)

    for step, (imgs, labels, _) in enumerate(loader):
        imgs = imgs.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        labels = labels.cuda(non_blocking=True)
        if isinstance(labels, torch.Tensor) and labels.dtype != torch.long:
            labels = labels.long()

        if not args.no_mixup and args.mixup > 0:
            imgs, ya, yb, lam = mixup_data(imgs, labels, args.mixup)
        else:
            ya, yb, lam = labels, labels, 1.0

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, aux = model(imgs, labels=labels)
            loss = mixup_criterion(criterion, logits, ya, yb, lam) if lam < 1.0 else criterion(logits, ya)
            for v in aux.values():
                loss = loss + v
            loss = loss / args.grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % args.grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * args.grad_accum * imgs.size(0)
        n += imgs.size(0)

    return total_loss / max(n, 1)


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    all_scores, all_labels = [], []
    total_loss, n = 0.0, 0

    for imgs, labels, _ in loader:
        imgs = imgs.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        labels = labels.cuda(non_blocking=True).long()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(imgs)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), 1)[:, 1]
        all_scores.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        total_loss += loss.item() * imgs.size(0)
        n += imgs.size(0)

    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    metrics = compute_metrics(labels, scores)
    metrics['loss'] = total_loss / max(n, 1)
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    # arch
    p.add_argument('--ablation', default='full',
                   choices=['full', 'spatial_only', 'freq_only', 'no_fam'])
    p.add_argument('--freq_bands', default='high+low',
                   choices=['high+low', 'high', 'low', 'stage1_high'])
    p.add_argument('--hf_unshuffle', action='store_true')
    p.add_argument('--sym', default='paper', choices=['paper', 'bilateral', 'off'])
    p.add_argument('--mask_sup', type=float, default=0.0)
    p.add_argument('--sym_weight', type=float, default=0.1)
    p.add_argument('--grad_checkpoint', action='store_true')
    # training
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--lr_backbone', type=float, default=1e-5)
    p.add_argument('--weight_decay', type=float, default=0.03)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--grad_accum', type=int, default=1)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--warmup_epochs', type=int, default=5)
    p.add_argument('--label_smoothing', type=float, default=0.1)
    p.add_argument('--mixup', type=float, default=0.8)
    p.add_argument('--no_mixup', action='store_true')
    p.add_argument('--jpeg_aug', action='store_true')
    p.add_argument('--color_jitter', type=float, default=0.4)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    # data
    p.add_argument('--train_memmap', type=str, default=None)
    p.add_argument('--train_csv', type=str, default=None)
    p.add_argument('--val_memmap', type=str, default=None)
    p.add_argument('--val_csv', type=str, default=None)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--max_samples', type=int, default=0,
                   help='Limit training set size (0=use all)')
    # budget
    p.add_argument('--max_minutes', type=float, default=float('inf'))
    # checkpoint
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--run_name', type=str, default='run')
    p.add_argument('--run_dir', type=str, default='runs_ffpp')
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.empty_cache()

    out = os.path.join(args.run_dir, args.run_name)
    os.makedirs(out, exist_ok=True)

    # --- data ---
    if args.train_memmap and args.train_csv:
        train_tf = build_train_transform(args.color_jitter, args.jpeg_aug)
        train_ds = MemmapFaceDataset(args.train_memmap, args.train_csv, train_tf)
    else:
        print('[WARN] No data paths given, using synthetic dataset (46k)')
        train_ds = SyntheticDataset(46000)

    if args.val_memmap and args.val_csv:
        val_ds = MemmapFaceDataset(args.val_memmap, args.val_csv, build_val_transform())
    else:
        val_ds = SyntheticDataset(5600)

    if args.max_samples > 0 and len(train_ds) > args.max_samples:
        indices = torch.randperm(len(train_ds))[:args.max_samples].tolist()
        train_ds = torch.utils.data.Subset(train_ds, indices)
        print(f'Subsampled training set to {len(train_ds)} samples')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # --- model ---
    model = FGSFNet(
        num_classes=2, freq_bands=args.freq_bands, hf_unshuffle=args.hf_unshuffle,
        sym_mode=args.sym, mask_sup=args.mask_sup, mode=args.ablation,
        grad_ckpt=args.grad_checkpoint, sym_weight=args.sym_weight,
    ).cuda().to(memory_format=torch.channels_last)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Model: ablation={args.ablation} freq={args.freq_bands} sym={args.sym}  params={n_params/1e6:.1f}M')

    # --- optimizer (separate lr for pretrained backbones) ---
    backbone_names = {'spatial.swin.', 'fam.backbone.'}
    bb, new = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (bb if any(name.startswith(b) for b in backbone_names) else new).append(p)
    lr_bb = args.lr_backbone if args.lr_backbone is not None else args.lr
    optimizer = torch.optim.AdamW([
        {'params': bb, 'lr': lr_bb},
        {'params': new, 'lr': args.lr},
    ], weight_decay=args.weight_decay)

    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: cosine_lr(e, args.warmup_epochs, args.epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=False)

    # --- resume ---
    start_epoch, best_auc = 0, 0.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        sched.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = ckpt['epoch'] + 1
        best_auc = ckpt.get('best_auc', 0.0)
        print(f'Resumed from epoch {start_epoch}, best AUC {best_auc:.4f}')
        # validate loaded model and update best.pt if it outperforms
        print('  Validating loaded model on val set...')
        val_check = validate(model, val_loader, criterion)
        actual_auc = val_check['auc']
        print(f'  Loaded model val AUC: {actual_auc:.4f}')
        best_path = os.path.join(out, 'best.pt')
        old_best = 0.0
        if os.path.isfile(best_path):
            bp = torch.load(best_path, map_location='cpu', weights_only=False)
            old_best = bp.get('best_auc', 0.0)
            del bp
        if actual_auc > old_best:
            print(f'  Updating best.pt: {old_best:.4f} -> {actual_auc:.4f}')
            fix_ckpt = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=sched.state_dict(), scaler=scaler.state_dict(),
                            epoch=ckpt['epoch'], best_auc=actual_auc, args=ckpt['args'])
            torch.save(fix_ckpt, best_path)
        best_auc = max(best_auc, actual_auc)

    # --- timing first 200 iters (weights restored after) ---
    if start_epoch == 0:
        saved_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cnt = 0
        for imgs, labels, _ in train_loader:
            imgs = imgs.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            labels = labels.cuda(non_blocking=True).long()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, aux = model(imgs, labels=labels)
                loss = criterion(logits, labels)
                for v in aux.values():
                    loss = loss + v
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            cnt += 1
            if cnt >= 200:
                break
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        ips = cnt * args.batch_size / elapsed
        ep_min = len(train_ds) / ips / 60
        total_min = ep_min * args.epochs
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f'Timing: {cnt} iters, {ips:.1f} img/s, {ep_min:.1f} min/epoch, '
              f'{total_min:.0f} min projected ({args.epochs} ep), peak {peak:.2f} GB')
        model.load_state_dict(saved_state)
        del saved_state
        optimizer = torch.optim.AdamW([
            {'params': bb, 'lr': lr_bb},
            {'params': new, 'lr': args.lr},
        ], weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda e: cosine_lr(e, args.warmup_epochs, args.epochs))
        scaler = torch.amp.GradScaler(enabled=False)

    # --- train loop ---
    stale = 0
    t_start = time.perf_counter()
    log_lines = []

    for epoch in range(start_epoch, args.epochs):
        torch.cuda.empty_cache()
        elapsed_min = (time.perf_counter() - t_start) / 60
        if elapsed_min >= args.max_minutes:
            print(f'Budget reached: {elapsed_min:.1f} / {args.max_minutes} min')
            break

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, epoch, args)
        sched.step()
        val = validate(model, val_loader, criterion)

        line = (f'Epoch {epoch:3d}  train_loss={train_loss:.4f}  '
                f'val_loss={val["loss"]:.4f}  AUC={val["auc"]:.4f}  '
                f'ACC={val["acc"]:.4f}  F1={val["f1"]:.4f}  '
                f'time={elapsed_min:.1f}min')
        print(line)
        log_lines.append(line)

        # save last
        ckpt = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=sched.state_dict(), scaler=scaler.state_dict(),
                     epoch=epoch, best_auc=best_auc, args=vars(args))
        torch.save(ckpt, os.path.join(out, 'last.pt'))

        if val['auc'] > best_auc:
            best_auc = val['auc']
            ckpt['best_auc'] = best_auc
            torch.save(ckpt, os.path.join(out, 'best.pt'))
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f'Early stopping at epoch {epoch} (patience {args.patience})')
                break

    total_min = (time.perf_counter() - t_start) / 60
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(f'Done: {total_min:.1f} min, best AUC {best_auc:.4f}, peak {peak_gb:.2f} GB')

    # save results
    result = dict(run_name=args.run_name, best_auc=best_auc,
                  total_minutes=round(total_min, 1), peak_gb=round(peak_gb, 2),
                  final_epoch=epoch, args=vars(args))
    with open(os.path.join(out, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out, 'log.txt'), 'w') as f:
        f.write('\n'.join(log_lines))

    # budget log
    cum = log_budget(args.run_name, total_min, args.run_dir)
    print(f'Budget: this run {total_min:.1f} min, cumulative {cum:.1f} min')


if __name__ == '__main__':
    main()
