"""Benchmark all architecture variants on RTX 5050.

Each config runs in its own subprocess (_bench_worker.py) so CUDA OOM is isolated.
Tries batch 32 -> 16+accum2 -> 16+accum2+gradckpt -> 8+accum4+gradckpt.
"""
import json
import os
import subprocess
import sys

CONFIGS = [
    dict(name='Full (sym=paper)',       mode='full',         sym='paper', freq='high+low'),
    dict(name='Full (sym=off)',         mode='full',         sym='off',   freq='high+low'),
    dict(name='Spatial only',           mode='spatial_only', sym='off',   freq='high+low'),
    dict(name='Spatial+Freq (no FAM)',  mode='no_fam',       sym='off',   freq='high+low'),
    dict(name='Freq only (high+low)',   mode='freq_only',    sym='off',   freq='high+low'),
]

ATTEMPTS = [
    (32, 1, False),
    (16, 2, False),
    (16, 2, True),
    (8,  4, True),
]


def run_worker(cfg, bs, ga, gc_flag, iters=200):
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_bench_worker.py')
    cmd = [
        sys.executable, '-I', worker,
        '--mode', cfg['mode'], '--sym', cfg['sym'], '--freq', cfg['freq'],
        '--bs', str(bs), '--ga', str(ga), '--iters', str(iters),
    ]
    if gc_flag:
        cmd.append('--gc')
    env = os.environ.copy()
    env['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    except subprocess.TimeoutExpired:
        return None
    if r.returncode == 0:
        for line in r.stdout.strip().split('\n'):
            line = line.strip()
            if line.startswith('{'):
                return json.loads(line)
    return None


def main():
    import torch
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Benchmarking 200 training iterations per config (bf16, channels_last)\n')

    results = []
    for cfg in CONFIGS:
        print(f'  {cfg["name"]} ...')
        result = None
        for bs, ga, gc_flag in ATTEMPTS:
            tag = f'bs={bs} ga={ga}' + (' gc' if gc_flag else '')
            r = run_worker(cfg, bs, ga, gc_flag, iters=200)
            if r is not None:
                r['name'] = cfg['name']
                r['note'] = tag
                result = r
                print(f'    {r["ips"]:.1f} img/s  peak {r["peak_gb"]:.2f} GB  '
                      f'params {r["params_m"]}M  ({tag})')
                break
            else:
                print(f'    OOM/fail with {tag}')
        if result is None:
            result = dict(name=cfg['name'], ips=0, peak_gb=0, note='ALL FAILED')
            print(f'    ALL ATTEMPTS FAILED')
        results.append(result)

    # summary
    hdr = (f'{"Architecture":<30} {"Config":>14} {"Params":>8} {"Img/s":>8} '
           f'{"Peak GB":>8} {"Min/ep 46k":>12} {"Min/ep 92k":>12}')
    sep = '-' * len(hdr)
    print(f'\n{"=" * len(hdr)}')
    print(hdr)
    print(sep)
    for r in results:
        if r['ips'] > 0:
            m46 = 46000 / r['ips'] / 60
            m92 = 92000 / r['ips'] / 60
            print(f'{r["name"]:<30} {r["note"]:>14} {r.get("params_m", "?"):>8} '
                  f'{r["ips"]:>8.1f} {r["peak_gb"]:>8.2f} {m46:>12.1f} {m92:>12.1f}')
        else:
            print(f'{r["name"]:<30} {"FAILED":>14} {"--":>8} '
                  f'{"--":>8} {"--":>8} {"--":>12} {"--":>12}')
    print(f'{"=" * len(hdr)}')

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs_ffpp', 'benchmark.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved to {out_path}')


if __name__ == '__main__':
    main()
