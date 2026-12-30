"""Download FaceForensics++ dataset using the official script.

Steps:
  1. If you don't have access yet, request it at:
     https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform
     (linked from https://github.com/ondyari/FaceForensics)

  2. You will receive a download script (faceforensics_download_v4.py) via email.
     Place it in this project directory.

  3. Run this wrapper script to download what we need:
     python download_ffpp.py --script faceforensics_download_v4.py --output_dir D:/FaceForensics++

This downloads (C23 compression):
  - original_sequences (real YouTube videos)
  - Deepfakes, Face2Face, FaceSwap, NeuralTextures (manipulated)
  - manipulation_masks
  - split files (train/val/test)
"""
import argparse
import os
import subprocess
import sys
import urllib.request


def download_splits(output_dir):
    splits_dir = os.path.join(output_dir, 'splits')
    os.makedirs(splits_dir, exist_ok=True)
    base = 'https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits'
    for name in ('train', 'val', 'test'):
        dest = os.path.join(splits_dir, f'{name}.json')
        if os.path.exists(dest):
            print(f'  Split {name}.json already exists')
            continue
        url = f'{base}/{name}.json'
        print(f'  Downloading {url}')
        urllib.request.urlretrieve(url, dest)
    print('Split files ready.\n')


def run_download(script, output_dir, dataset, compression):
    cmd = [sys.executable, script, output_dir, '-d', dataset, '-c', compression]
    print(f'Running: {" ".join(cmd)}')
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--script', required=True,
                   help='Path to faceforensics_download_v4.py from the authors')
    p.add_argument('--output_dir', required=True,
                   help='Where to save the dataset (needs ~100 GB for C23)')
    p.add_argument('--compression', default='c23', choices=['raw', 'c23', 'c40'])
    p.add_argument('--also_c40', action='store_true',
                   help='Also download C40 for robustness testing')
    p.add_argument('--skip_masks', action='store_true')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Split files (from GitHub, no auth needed)
    print('=== Downloading split files ===')
    download_splits(args.output_dir)

    # 2. Videos + masks
    datasets = [
        'original',
        'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures',
    ]
    if not args.skip_masks:
        datasets.append('masks')

    for ds in datasets:
        print(f'\n=== Downloading {ds} ({args.compression}) ===')
        run_download(args.script, args.output_dir, ds, args.compression)

    if args.also_c40:
        for ds in datasets:
            if ds == 'masks':
                continue
            print(f'\n=== Downloading {ds} (c40) ===')
            run_download(args.script, args.output_dir, ds, 'c40')

    print('\n=== Download complete ===')
    print(f'Dataset location: {args.output_dir}')
    print(f'\nNext step: run prepare_data.py to extract faces:')
    print(f'  python prepare_data.py --ffpp_dir {args.output_dir} --output_dir data/ffpp')


if __name__ == '__main__':
    main()
