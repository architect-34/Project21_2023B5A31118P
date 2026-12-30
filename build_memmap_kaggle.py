"""Build memmaps from the Kaggle FF++ C23 extracted-faces dataset.

Reads pre-cropped 224x224 face JPEGs and packs them into uint8 memmaps
compatible with MemmapFaceDataset.

Creates:
  data/ffpp/train.mmap + train.csv        ~37k balanced (for Run 1)
  data/ffpp/train_full.mmap + train_full.csv  ~91k all data (for Run 2)
  data/ffpp/val.mmap + val.csv
  data/ffpp/test.mmap + test.csv

Usage:
    python build_memmap_kaggle.py --kaggle_dir D:/ffpp_data/dataset_processed_split
"""
import argparse
import csv
import os
import random

import numpy as np
from PIL import Image
from tqdm import tqdm

METHODS = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
SIZE = 224


def collect_entries(split_dir, split_name):
    """Collect all image paths + metadata for a split."""
    entries = []
    # Real
    real_dir = os.path.join(split_dir, 'Real')
    if os.path.isdir(real_dir):
        for f in sorted(os.listdir(real_dir)):
            if not f.endswith('.jpg'):
                continue
            parts = f.replace('.jpg', '').split('_f')
            vid_id = parts[0] if len(parts) == 2 else f.replace('.jpg', '')
            frame = int(parts[1]) if len(parts) == 2 else 0
            entries.append(dict(
                path=os.path.join(real_dir, f),
                label=0, method='real', video_id=vid_id,
                frame_idx=frame,
            ))
    # Fake methods
    for method in METHODS:
        mdir = os.path.join(split_dir, method)
        if not os.path.isdir(mdir):
            print(f'  [SKIP] {mdir}')
            continue
        for f in sorted(os.listdir(mdir)):
            if not f.endswith('.jpg'):
                continue
            name = f.replace('.jpg', '')
            # fake naming: 000_003_f108.jpg
            parts = name.rsplit('_f', 1)
            vid_id = parts[0] if len(parts) == 2 else name
            frame = int(parts[1]) if len(parts) == 2 else 0
            entries.append(dict(
                path=os.path.join(mdir, f),
                label=1, method=method, video_id=vid_id,
                frame_idx=frame,
            ))
    return entries


def balance_entries(entries, seed=42):
    """Subsample fakes to match real count, balanced across methods."""
    rng = random.Random(seed)
    real = [e for e in entries if e['label'] == 0]
    n_real = len(real)
    per_method = n_real // len(METHODS)
    balanced_fake = []
    for method in METHODS:
        pool = [e for e in entries if e['method'] == method]
        rng.shuffle(pool)
        balanced_fake.extend(pool[:per_method])
    # top up if rounding left a gap
    remainder = n_real - len(balanced_fake)
    if remainder > 0:
        leftover = [e for e in entries if e['label'] == 1 and e not in balanced_fake]
        rng.shuffle(leftover)
        balanced_fake.extend(leftover[:remainder])
    result = real + balanced_fake
    rng.shuffle(result)
    return result


def write_memmap(entries, mmap_path, csv_path):
    """Read images and write to memmap + CSV."""
    n = len(entries)
    mmap = np.memmap(mmap_path, dtype=np.uint8, mode='w+', shape=(n, SIZE, SIZE, 3))
    rows = []
    for i, e in enumerate(tqdm(entries, desc=os.path.basename(mmap_path))):
        img = Image.open(e['path']).convert('RGB')
        arr = np.array(img)
        if arr.shape != (SIZE, SIZE, 3):
            arr = np.array(img.resize((SIZE, SIZE)))
        mmap[i] = arr
        rows.append(dict(
            idx=i, label=e['label'], method=e['method'],
            video_id=e['video_id'], frame_idx=e['frame_idx'],
            compression='c23', has_mask=0,
        ))
    mmap.flush()
    del mmap

    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['idx', 'label', 'method', 'video_id',
                                           'frame_idx', 'compression', 'has_mask'])
        w.writeheader()
        w.writerows(rows)

    n_real = sum(1 for r in rows if r['label'] == 0)
    n_fake = sum(1 for r in rows if r['label'] == 1)
    print(f'  Wrote {mmap_path}: {n} images ({n_real} real, {n_fake} fake)')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kaggle_dir', default=r'D:\ffpp_data\dataset_processed_split')
    p.add_argument('--output_dir', default='data/ffpp')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)

    for split in ('val', 'test'):
        print(f'\n=== {split} ===')
        split_dir = os.path.join(args.kaggle_dir, split)
        entries = collect_entries(split_dir, split)
        print(f'  Collected {len(entries)} entries')
        mmap_path = os.path.join(args.output_dir, f'{split}.mmap')
        csv_path = os.path.join(args.output_dir, f'{split}.csv')
        write_memmap(entries, mmap_path, csv_path)

    # Train: balanced version (~37k) for Run 1
    print('\n=== train (balanced) ===')
    train_dir = os.path.join(args.kaggle_dir, 'train')
    all_train = collect_entries(train_dir, 'train')
    print(f'  Collected {len(all_train)} total entries')

    balanced = balance_entries(all_train, seed=args.seed)
    print(f'  Balanced to {len(balanced)} entries')
    write_memmap(balanced, os.path.join(args.output_dir, 'train.mmap'),
                 os.path.join(args.output_dir, 'train.csv'))

    # Train: full version (~91k) for Run 2
    print('\n=== train_full (all data) ===')
    random.shuffle(all_train)
    write_memmap(all_train, os.path.join(args.output_dir, 'train_full.mmap'),
                 os.path.join(args.output_dir, 'train_full.csv'))

    # Summary
    print('\n=== Summary ===')
    for name in ('train', 'train_full', 'val', 'test'):
        csv_path = os.path.join(args.output_dir, f'{name}.csv')
        if os.path.exists(csv_path):
            with open(csv_path) as f:
                n = sum(1 for _ in f) - 1
            print(f'  {name}: {n} images')


if __name__ == '__main__':
    main()
