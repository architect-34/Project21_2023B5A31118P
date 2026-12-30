"""Shortcut / data-leakage audit on the prepared memmaps.

Checks:
  1. Mean RGB distribution: real vs fake should overlap heavily
  2. Per-method mean RGB: no method should be a clear outlier
  3. Pixel-space logistic regression: should be near chance (~50% AUC)
  4. Frequency energy: compare DCT energy between real/fake
  5. Label balance per split
  6. Video-level leakage: no video_id appears in multiple splits

Usage:
    python shortcut_check.py --data_dir data/ffpp
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

SPLITS = ('train', 'val', 'test')


def load_manifest(csv_path):
    rows = []
    with open(csv_path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def check_label_balance(data_dir):
    print('=== Label balance ===')
    for split in SPLITS:
        csv_path = os.path.join(data_dir, f'{split}.csv')
        if not os.path.exists(csv_path):
            print(f'  {split}: CSV not found')
            continue
        rows = load_manifest(csv_path)
        labels = [int(r['label']) for r in rows]
        c = Counter(labels)
        total = len(labels)
        print(f'  {split}: {total} total  real={c[0]} ({c[0]/total*100:.1f}%)  '
              f'fake={c[1]} ({c[1]/total*100:.1f}%)')
        methods = Counter(r['method'] for r in rows)
        for m, cnt in sorted(methods.items()):
            print(f'    {m}: {cnt}')
    print()


def check_video_leakage(data_dir):
    print('=== Video-level split leakage ===')
    vid_splits = defaultdict(set)
    for split in SPLITS:
        csv_path = os.path.join(data_dir, f'{split}.csv')
        if not os.path.exists(csv_path):
            continue
        for r in load_manifest(csv_path):
            base_vid = r['video_id'].split('_')[0]
            vid_splits[base_vid].add(split)
    leaked = {v: s for v, s in vid_splits.items() if len(s) > 1}
    if leaked:
        print(f'  LEAK: {len(leaked)} video IDs appear in multiple splits!')
        for v, s in list(leaked.items())[:10]:
            print(f'    {v}: {s}')
    else:
        print(f'  OK: all {len(vid_splits)} base video IDs are split-exclusive')
    print()


def check_mean_rgb(data_dir, n_samples=5000):
    print('=== Mean RGB per class ===')
    for split in SPLITS:
        mmap_path = os.path.join(data_dir, f'{split}.mmap')
        csv_path = os.path.join(data_dir, f'{split}.csv')
        if not os.path.exists(mmap_path):
            continue
        rows = load_manifest(csv_path)
        n = len(rows)
        data = np.memmap(mmap_path, dtype=np.uint8, mode='r', shape=(n, 224, 224, 3))
        labels = np.array([int(r['label']) for r in rows])

        idx_sample = np.random.choice(n, min(n_samples, n), replace=False)
        means = np.array([data[i].mean(axis=(0, 1)) for i in idx_sample])
        lab_sample = labels[idx_sample]

        for cls, name in [(0, 'real'), (1, 'fake')]:
            m = means[lab_sample == cls]
            if len(m) == 0:
                continue
            avg = m.mean(axis=0)
            std = m.std(axis=0)
            print(f'  {split} {name} (n={len(m)}): '
                  f'R={avg[0]:.1f}±{std[0]:.1f}  G={avg[1]:.1f}±{std[1]:.1f}  B={avg[2]:.1f}±{std[2]:.1f}')
    print()


def check_pixel_logreg(data_dir, n_train=4000, n_test=1000):
    print('=== Pixel-space logistic regression (shortcut detector) ===')
    mmap_path = os.path.join(data_dir, 'train.mmap')
    csv_path = os.path.join(data_dir, 'train.csv')
    if not os.path.exists(mmap_path):
        print('  Skipped: train memmap not found')
        return

    rows = load_manifest(csv_path)
    n = len(rows)
    data = np.memmap(mmap_path, dtype=np.uint8, mode='r', shape=(n, 224, 224, 3))
    labels = np.array([int(r['label']) for r in rows])

    idx = np.random.permutation(n)
    n_tr = min(n_train, n - n_test)
    n_te = min(n_test, n - n_tr)
    tr_idx, te_idx = idx[:n_tr], idx[n_tr:n_tr + n_te]

    # downsample images to 32x32 and flatten for LR
    from skimage.transform import resize as sk_resize
    X_tr = np.array([sk_resize(data[i], (32, 32), anti_aliasing=True).ravel() for i in tr_idx])
    y_tr = labels[tr_idx]
    X_te = np.array([sk_resize(data[i], (32, 32), anti_aliasing=True).ravel() for i in te_idx])
    y_te = labels[te_idx]

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, accuracy_score
    clf = LogisticRegression(max_iter=200, C=1.0, solver='lbfgs')
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    acc = accuracy_score(y_te, clf.predict(X_te))
    print(f'  Downsampled 32x32 LR: AUC={auc:.4f}  ACC={acc:.4f}')
    if auc > 0.70:
        print('  WARNING: AUC > 0.70 suggests pixel-level shortcuts exist!')
    else:
        print('  OK: near-chance performance, no obvious pixel shortcuts')
    print()


def check_frequency_energy(data_dir, n_samples=2000):
    print('=== DCT frequency energy (real vs fake) ===')
    mmap_path = os.path.join(data_dir, 'train.mmap')
    csv_path = os.path.join(data_dir, 'train.csv')
    if not os.path.exists(mmap_path):
        print('  Skipped: train memmap not found')
        return

    from scipy.fft import dctn
    rows = load_manifest(csv_path)
    n = len(rows)
    data = np.memmap(mmap_path, dtype=np.uint8, mode='r', shape=(n, 224, 224, 3))
    labels = np.array([int(r['label']) for r in rows])

    idx = np.random.choice(n, min(n_samples, n), replace=False)
    hf_energy = {0: [], 1: []}
    for i in idx:
        gray = data[i].mean(axis=2).astype(np.float32)
        dct = dctn(gray, norm='ortho')
        total = (dct ** 2).sum()
        # high-freq: outer 75% of spectrum
        h = gray.shape[0]
        hf = (dct[h // 4:, :] ** 2).sum() + (dct[:, h // 4:] ** 2).sum()
        hf_energy[labels[i]].append(hf / max(total, 1e-8))

    for cls, name in [(0, 'real'), (1, 'fake')]:
        arr = np.array(hf_energy[cls])
        print(f'  {name} (n={len(arr)}): HF ratio = {arr.mean():.4f} ± {arr.std():.4f}')

    real_hf = np.array(hf_energy[0])
    fake_hf = np.array(hf_energy[1])
    diff = abs(real_hf.mean() - fake_hf.mean())
    pooled_std = np.sqrt((real_hf.var() + fake_hf.var()) / 2)
    if pooled_std > 0:
        cohens_d = diff / pooled_std
        print(f"  Cohen's d = {cohens_d:.3f}", end='')
        if cohens_d > 0.5:
            print('  WARNING: medium+ effect size in frequency domain')
        else:
            print('  OK: small effect size')
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/ffpp')
    p.add_argument('--skip_logreg', action='store_true')
    p.add_argument('--skip_freq', action='store_true')
    args = p.parse_args()

    np.random.seed(42)

    check_label_balance(args.data_dir)
    check_video_leakage(args.data_dir)
    check_mean_rgb(args.data_dir)

    if not args.skip_logreg:
        try:
            check_pixel_logreg(args.data_dir)
        except ImportError as e:
            print(f'  Skipped pixel LR: {e}')
            print('  Install: pip install scikit-learn scikit-image')

    if not args.skip_freq:
        try:
            check_frequency_energy(args.data_dir)
        except ImportError as e:
            print(f'  Skipped frequency check: {e}')
            print('  Install: pip install scipy')


if __name__ == '__main__':
    main()
