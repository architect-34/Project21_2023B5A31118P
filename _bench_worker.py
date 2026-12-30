"""Worker: benchmark a single config. Called by benchmark.py as a subprocess."""
import argparse
import gc
import json
import sys
import time
import os

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from fgsf.models import FGSFNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True)
    p.add_argument('--sym', default='off')
    p.add_argument('--freq', default='high+low')
    p.add_argument('--bs', type=int, required=True)
    p.add_argument('--ga', type=int, default=1)
    p.add_argument('--gc', action='store_true')
    p.add_argument('--iters', type=int, default=200)
    args = p.parse_args()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = FGSFNet(
        num_classes=2, freq_bands=args.freq, sym_mode=args.sym,
        mode=args.mode, grad_ckpt=args.gc,
    ).cuda().to(memory_format=torch.channels_last)
    model.train()

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.03)
    scaler = torch.amp.GradScaler()
    optimizer.zero_grad(set_to_none=True)

    n_params = sum(pp.numel() for pp in model.parameters() if pp.requires_grad)

    # warmup (3 iters)
    for _ in range(3):
        x = torch.randn(args.bs, 3, 224, 224, device='cuda').to(memory_format=torch.channels_last)
        y = torch.randint(0, 2, (args.bs,), device='cuda')
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, aux = model(x, labels=y)
            loss = criterion(logits, y)
            for v in aux.values():
                loss = loss + v
        scaler.scale(loss / args.ga).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # timed iterations
    start = time.perf_counter()
    for i in range(args.iters):
        x = torch.randn(args.bs, 3, 224, 224, device='cuda').to(memory_format=torch.channels_last)
        y = torch.randint(0, 2, (args.bs,), device='cuda')
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, aux = model(x, labels=y)
            loss = criterion(logits, y)
            for v in aux.values():
                loss = loss + v
        scaler.scale(loss / args.ga).backward()
        if (i + 1) % args.ga == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    peak = torch.cuda.max_memory_allocated() / 1024**3
    ips = args.iters * args.bs / elapsed
    print(json.dumps(dict(
        ips=round(ips, 1), peak_gb=round(peak, 2),
        bs=args.bs, ga=args.ga, gc=args.gc,
        params_m=round(n_params / 1e6, 1),
    )))


if __name__ == '__main__':
    main()
