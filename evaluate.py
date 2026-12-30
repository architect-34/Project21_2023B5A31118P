"""Evaluate trained models on test sets. Produces results JSON + per-model scores.

Usage:
    python evaluate.py --models_dir D:/runs_ffpp \
        --test_memmap D:/ffpp_data/memmaps/test.mmap \
        --test_csv D:/ffpp_data/memmaps/test.csv \
        --out_dir D:/runs_ffpp/eval_results
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fgsf.models import FGSFNet
from fgsf.data import MemmapFaceDataset, build_val_transform
from fgsf.metrics import compute_metrics, bootstrap_auc, video_level_auc, youdens_j_threshold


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
    return model, args, ckpt


@torch.no_grad()
def predict(model, loader):
    all_scores, all_labels, all_indices = [], [], []
    for imgs, labels, indices in loader:
        imgs = imgs.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(imgs)
        probs = torch.softmax(logits.float(), 1)[:, 1]
        all_scores.append(probs.cpu().numpy())
        all_labels.append(np.array(labels))
        all_indices.append(np.array(indices))
    return np.concatenate(all_scores), np.concatenate(all_labels), np.concatenate(all_indices)


def evaluate_model(model, loader, csv_path, threshold=None):
    scores, labels, indices = predict(model, loader)

    rows = []
    with open(csv_path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    video_ids = np.array([rows[i]['video_id'].split('_')[0] for i in indices])
    methods = np.array([rows[i]['method'] for i in indices])

    if threshold is None:
        threshold = youdens_j_threshold(labels, scores)

    overall = compute_metrics(labels, scores, threshold)
    vid_auc = video_level_auc(labels, scores, video_ids)
    boot_mean, boot_lo, boot_hi = bootstrap_auc(labels, scores, video_ids)
    overall['vid_auc'] = vid_auc
    overall['boot_auc_mean'] = boot_mean
    overall['boot_auc_95ci'] = [boot_lo, boot_hi]

    per_method = {}
    for m in sorted(set(methods)):
        mask = methods == m
        if mask.sum() > 0 and len(np.unique(labels[mask])) == 2:
            per_method[m] = compute_metrics(labels[mask], scores[mask], threshold)
        elif mask.sum() > 0:
            per_method[m] = {'n': int(mask.sum()), 'note': 'single class'}

    return dict(overall=overall, per_method=per_method, threshold=threshold,
                n_samples=len(labels))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models_dir', default='D:/runs_ffpp')
    p.add_argument('--test_memmap', default='D:/ffpp_data/memmaps/test.mmap')
    p.add_argument('--test_csv', default='D:/ffpp_data/memmaps/test.csv')
    p.add_argument('--val_memmap', default='D:/ffpp_data/memmaps/val.mmap')
    p.add_argument('--val_csv', default='D:/ffpp_data/memmaps/val.csv')
    p.add_argument('--out_dir', default='D:/runs_ffpp/eval_results')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--runs', nargs='*', default=None,
                   help='Specific run dirs to evaluate (default: all)')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    test_ds = MemmapFaceDataset(args.test_memmap, args.test_csv, build_val_transform())
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    val_ds = MemmapFaceDataset(args.val_memmap, args.val_csv, build_val_transform())
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    if args.runs:
        run_dirs = [os.path.join(args.models_dir, r) for r in args.runs]
    else:
        run_dirs = sorted([
            os.path.join(args.models_dir, d)
            for d in os.listdir(args.models_dir)
            if os.path.isdir(os.path.join(args.models_dir, d))
            and os.path.exists(os.path.join(args.models_dir, d, 'best.pt'))
        ])

    all_results = {}
    for rd in run_dirs:
        name = os.path.basename(rd)
        best_path = os.path.join(rd, 'best.pt')
        if not os.path.exists(best_path):
            print(f'  [{name}] No best.pt, skipping')
            continue

        print(f'\n=== Evaluating {name} ===')
        model, train_args, ckpt = load_model(best_path)
        print(f'  ablation={train_args.ablation} freq={train_args.freq_bands} '
              f'sym={train_args.sym} epoch={ckpt["epoch"]} '
              f'train_best_auc={ckpt.get("best_auc", "?"):.4f}')

        # find threshold on val set (never test)
        print('  Finding threshold on val set...')
        val_result = evaluate_model(model, val_loader, args.val_csv)
        threshold = val_result['threshold']
        print(f'  Val: AUC={val_result["overall"]["auc"]:.4f} '
              f'threshold={threshold:.4f}')

        # evaluate on test set with val threshold
        print('  Evaluating on test set...')
        test_result = evaluate_model(model, test_loader, args.test_csv, threshold)
        o = test_result['overall']
        print(f'  Test: AUC={o["auc"]:.4f}  ACC={o["acc"]:.4f}  '
              f'F1={o["f1"]:.4f}  G-Mean={o["gmean"]:.4f}')
        print(f'  Video-level AUC={o["vid_auc"]:.4f}  '
              f'Bootstrap AUC={o["boot_auc_mean"]:.4f} '
              f'[{o["boot_auc_95ci"][0]:.4f}, {o["boot_auc_95ci"][1]:.4f}]')

        for m, mr in test_result['per_method'].items():
            if 'auc' in mr:
                print(f'    {m}: AUC={mr["auc"]:.4f} ACC={mr["acc"]:.4f}')

        all_results[name] = dict(
            train_args=vars(train_args),
            train_best_auc=ckpt.get('best_auc'),
            train_epoch=ckpt['epoch'],
            val=val_result,
            test=test_result,
        )
        del model
        torch.cuda.empty_cache()

    # save combined results
    out_path = os.path.join(args.out_dir, 'all_results.json')
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f'\nAll results saved to {out_path}')

    # summary table
    print('\n' + '=' * 90)
    print(f'{"Run":<20} {"AUC":>6} {"ACC":>6} {"F1":>6} {"G-Mean":>7} '
          f'{"Vid AUC":>8} {"Boot AUC":>9} {"95% CI":>18}')
    print('-' * 90)
    for name, r in all_results.items():
        o = r['test']['overall']
        ci = o['boot_auc_95ci']
        print(f'{name:<20} {o["auc"]:>6.4f} {o["acc"]:>6.4f} {o["f1"]:>6.4f} '
              f'{o["gmean"]:>7.4f} {o["vid_auc"]:>8.4f} {o["boot_auc_mean"]:>9.4f} '
              f'[{ci[0]:.4f},{ci[1]:.4f}]')
    print('=' * 90)


if __name__ == '__main__':
    main()
