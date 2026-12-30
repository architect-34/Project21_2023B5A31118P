"""Run the full experiment schedule (Runs 2-8) sequentially with budget tracking.

Reads budget.log to check cumulative time before each run.
Stops if cumulative GPU minutes would exceed the safety threshold (540 min).

Usage:
    python run_schedule.py --start_from 2
"""
import argparse
import json
import os
import subprocess
import sys
import time

PROJECT = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = 'D:/runs_ffpp'
DATA = {
    'train_mmap': 'D:/ffpp_data/memmaps/train.mmap',
    'train_csv': 'D:/ffpp_data/memmaps/train.csv',
    'train_full_mmap': 'D:/ffpp_data/memmaps/train_full.mmap',
    'train_full_csv': 'D:/ffpp_data/memmaps/train_full.csv',
    'val_mmap': 'D:/ffpp_data/memmaps/val.mmap',
    'val_csv': 'D:/ffpp_data/memmaps/val.csv',
}
BUDGET_LIMIT = 540  # stop-and-ask threshold


def read_budget():
    path = os.path.join(RUN_DIR, 'budget.log')
    if not os.path.exists(path):
        return 0.0
    cum = 0.0
    with open(path) as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                try:
                    cum = float(parts[2])
                except ValueError:
                    pass
    return cum


RUNS = [
    # Run 2: improved model (no_mixup, jpeg_aug, sym=off, freq=high)
    dict(
        name='run2_improved', cap=150,
        args=[
            '--ablation', 'full', '--freq_bands', 'high', '--sym', 'off',
            '--no_mixup', '--jpeg_aug', '--grad_checkpoint',
            '--batch_size', '16', '--grad_accum', '2',
            '--epochs', '15', '--warmup_epochs', '2',
            '--patience', '5',
        ],
        use_full_train=False,
    ),
    # Run 3: spatial only
    dict(
        name='run3_spatial', cap=60,
        args=[
            '--ablation', 'spatial_only', '--freq_bands', 'high+low', '--sym', 'off',
            '--batch_size', '16', '--grad_accum', '2',
            '--epochs', '17', '--warmup_epochs', '2',
            '--patience', '5',
        ],
        use_full_train=False,
    ),
    # Run 4: spatial + freq, no FAM
    dict(
        name='run4_nofam', cap=70,
        args=[
            '--ablation', 'no_fam', '--freq_bands', 'high+low', '--sym', 'off',
            '--batch_size', '16', '--grad_accum', '2',
            '--epochs', '18', '--warmup_epochs', '2',
            '--patience', '5',
        ],
        use_full_train=False,
    ),
    # Run 5: freq only, high+low
    dict(
        name='run5_freq_hl', cap=7.5,
        args=[
            '--ablation', 'freq_only', '--freq_bands', 'high+low', '--sym', 'off',
            '--batch_size', '16', '--grad_accum', '2',
            '--epochs', '25', '--warmup_epochs', '2',
            '--patience', '5',
        ],
        use_full_train=False,
    ),
    # Run 6: freq only, high
    dict(
        name='run6_freq_h', cap=7.5,
        args=[
            '--ablation', 'freq_only', '--freq_bands', 'high', '--sym', 'off',
            '--batch_size', '16', '--grad_accum', '2',
            '--epochs', '25', '--warmup_epochs', '2',
            '--patience', '5',
        ],
        use_full_train=False,
    ),
    # Run 7: freq only, low
    dict(
        name='run7_freq_l', cap=7.5,
        args=[
            '--ablation', 'freq_only', '--freq_bands', 'low', '--sym', 'off',
            '--batch_size', '16', '--grad_accum', '2',
            '--epochs', '25', '--warmup_epochs', '2',
            '--patience', '5',
        ],
        use_full_train=False,
    ),
    # Run 8: freq only, stage1_high
    dict(
        name='run8_freq_s1h', cap=7.5,
        args=[
            '--ablation', 'freq_only', '--freq_bands', 'stage1_high', '--sym', 'off',
            '--batch_size', '16', '--grad_accum', '2',
            '--epochs', '25', '--warmup_epochs', '2',
            '--patience', '5',
        ],
        use_full_train=False,
    ),
]


def run_training(cfg):
    cum = read_budget()
    if cum + cfg['cap'] > BUDGET_LIMIT:
        print(f'\n!!! BUDGET WARNING: cumulative={cum:.1f} + cap={cfg["cap"]} '
              f'= {cum + cfg["cap"]:.1f} > {BUDGET_LIMIT}')
        print(f'!!! Stopping before {cfg["name"]}. Ask user before continuing.')
        return False

    print(f'\n{"=" * 60}')
    print(f'Starting {cfg["name"]}  (cap={cfg["cap"]} min, budget={cum:.1f}/{BUDGET_LIMIT})')
    print(f'{"=" * 60}')

    if cfg.get('use_full_train'):
        train_mmap = DATA['train_full_mmap']
        train_csv = DATA['train_full_csv']
    else:
        train_mmap = DATA['train_mmap']
        train_csv = DATA['train_csv']

    cmd = [
        sys.executable, '-I', os.path.join(PROJECT, 'train.py'),
        '--train_memmap', train_mmap,
        '--train_csv', train_csv,
        '--val_memmap', DATA['val_mmap'],
        '--val_csv', DATA['val_csv'],
        '--num_workers', '0',
        '--max_minutes', str(cfg['cap']),
        '--run_name', cfg['name'],
        '--run_dir', RUN_DIR,
        '--seed', '42',
        '--label_smoothing', '0.1',
        '--color_jitter', '0.4',
    ] + cfg['args']

    env = os.environ.copy()
    env['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
    env['CUDA_LAUNCH_BLOCKING'] = '1'
    env.pop('PYTORCH_CUDA_ALLOC_CONF', None)

    t0 = time.time()
    r = subprocess.run(cmd, env=env, timeout=int(cfg['cap'] * 60 + 300))
    elapsed = (time.time() - t0) / 60
    print(f'{cfg["name"]} finished in {elapsed:.1f} min (exit code {r.returncode})')

    result_path = os.path.join(RUN_DIR, cfg['name'], 'results.json')
    if os.path.exists(result_path):
        with open(result_path) as f:
            res = json.load(f)
        print(f'  Best AUC: {res["best_auc"]:.4f}  '
              f'Time: {res["total_minutes"]:.1f} min  '
              f'Epoch: {res["final_epoch"]}')
    else:
        print(f'  WARNING: no results.json (may have failed)')

    return r.returncode == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--start_from', type=int, default=2,
                   help='Run number to start from (2-8)')
    args = p.parse_args()

    idx_start = args.start_from - 2  # RUNS[0] = run2
    if idx_start < 0 or idx_start >= len(RUNS):
        print(f'Invalid --start_from {args.start_from}. Valid: 2-8')
        sys.exit(1)

    for cfg in RUNS[idx_start:]:
        ok = run_training(cfg)
        if not ok:
            print(f'\nSchedule stopped at {cfg["name"]}.')
            break

    cum = read_budget()
    print(f'\nFinal budget: {cum:.1f} / 600 min')


if __name__ == '__main__':
    main()
