"""Generate raw predictions (for ROC curves) and saliency overlays.

Saves:
  - D:/runs_ffpp/eval_results/predictions/<run>.npz  (labels, scores)
  - D:/runs_ffpp/eval_results/saliency_grid.png

Usage:
    python -I generate_roc_saliency.py
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fgsf.models import FGSFNet
from fgsf.data import MemmapFaceDataset, build_val_transform


def load_model(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    args = argparse.Namespace(**ckpt['args'])
    model = FGSFNet(
        num_classes=2,
        freq_bands=args.freq_bands,
        hf_unshuffle=getattr(args, 'hf_unshuffle', False),
        sym_mode='off',
        mask_sup=0.0,
        mode=args.ablation,
        grad_ckpt=False,
    ).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, args


@torch.no_grad()
def save_predictions(model, loader, out_path):
    all_scores, all_labels = [], []
    for imgs, labels, _ in loader:
        imgs = imgs.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(imgs)
        probs = torch.softmax(logits.float(), 1)[:, 1]
        all_scores.append(probs.cpu().numpy())
        all_labels.append(np.array(labels))
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    np.savez_compressed(out_path, scores=scores, labels=labels)
    return scores, labels


@torch.no_grad()
def generate_saliency(model, dataset, out_path, n_samples=8):
    """Generate saliency overlays for a few test images using the FAM module."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    indices = [0, 100, 500, 1000, 2000, 5000, 8000, 15000]
    indices = [i for i in indices if i < len(dataset)][:n_samples]

    fig, axes = plt.subplots(2, len(indices), figsize=(3 * len(indices), 6))
    if len(indices) == 1:
        axes = axes.reshape(2, 1)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    for col, idx in enumerate(indices):
        img_t, label, _ = dataset[idx]
        img_cuda = img_t.unsqueeze(0).cuda().to(memory_format=torch.channels_last)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            M = model.fam(img_cuda)

        img_np = img_t.permute(1, 2, 0).numpy() * std + mean
        img_np = np.clip(img_np, 0, 1)
        sal_np = M[0, 0].float().cpu().numpy()
        sal_up = np.array(
            F.interpolate(M.float(), size=(224, 224), mode='bilinear',
                          align_corners=False)[0, 0].cpu()
        )

        axes[0, col].imshow(img_np)
        axes[0, col].set_title('Real' if label == 0 else 'Fake', fontsize=10)
        axes[0, col].axis('off')

        axes[1, col].imshow(img_np)
        axes[1, col].imshow(sal_up, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        axes[1, col].set_title(f'Saliency', fontsize=10)
        axes[1, col].axis('off')

    fig.suptitle('FAM Saliency Overlays (Real vs Fake)', fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved saliency grid to {out_path}')


def main():
    models_dir = 'D:/runs_ffpp'
    test_memmap = 'D:/ffpp_data/memmaps/test.mmap'
    test_csv = 'D:/ffpp_data/memmaps/test.csv'
    pred_dir = 'D:/runs_ffpp/eval_results/predictions'
    os.makedirs(pred_dir, exist_ok=True)

    test_ds = MemmapFaceDataset(test_memmap, test_csv, build_val_transform())
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                             num_workers=0, pin_memory=True)

    target_runs = [
        'run1v3_full', 'run3v2_spatial', 'run4v2_nofam',
        'run5_freq_highlw', 'run6_freq_high', 'run7_freq_low', 'run8_freq_s1high',
    ]

    t0 = time.time()
    for run_name in target_runs:
        best_path = os.path.join(models_dir, run_name, 'best.pt')
        if not os.path.exists(best_path):
            print(f'  [{run_name}] No best.pt, skipping')
            continue

        out_path = os.path.join(pred_dir, f'{run_name}.npz')
        if os.path.exists(out_path):
            print(f'  [{run_name}] Already exists, skipping')
            continue

        print(f'  [{run_name}] Generating predictions...')
        model, args = load_model(best_path)
        save_predictions(model, test_loader, out_path)
        print(f'    Saved to {out_path}')

        if run_name == 'run1v3_full' and hasattr(model, 'fam'):
            print(f'  [{run_name}] Generating saliency overlays...')
            sal_path = os.path.join(models_dir, 'eval_results', 'saliency_grid.png')
            generate_saliency(model, test_ds, sal_path)

        del model
        torch.cuda.empty_cache()

    elapsed = (time.time() - t0) / 60
    print(f'\nTotal GPU time: {elapsed:.1f} min')

    budget_path = os.path.join(models_dir, 'budget.log')
    with open(budget_path) as f:
        last_line = f.readlines()[-1]
    prev_cum = float(last_line.strip().split(',')[2])
    new_cum = prev_cum + elapsed
    with open(budget_path, 'a') as f:
        f.write(f'roc_saliency,{elapsed:.1f},{new_cum:.1f}\n')
    print(f'Budget: {elapsed:.1f} min used, cumulative {new_cum:.1f} / 600 min')


if __name__ == '__main__':
    main()
