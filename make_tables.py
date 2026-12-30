"""Generate LaTeX tables from evaluation results.

Produces:
  - main_results.tex: overall test metrics per model
  - ablation.tex: ablation study summary
  - budget.tex: GPU budget usage

Usage:
    python make_tables.py --results D:/runs_ffpp/eval_results/all_results.json
"""
import argparse
import json
import os


def fmt(v, digits=4):
    if v is None or v == '?':
        return '--'
    return f'{float(v):.{digits}f}'


def load_results(path):
    with open(path) as f:
        return json.load(f)


def make_main_results(results, out_dir):
    order = [
        ('run1v3_full', r'FGSF-Net (Full)'),
        ('run3v2_spatial', r'Spatial only (Swin-T)'),
        ('run4v2_nofam', r'Spatial + Freq (no FAM)'),
    ]

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{Main results on FaceForensics++ C23 test set (Youden threshold from val).}',
        r'\label{tab:main_results}',
        r'\begin{tabular}{lcccccc}',
        r'\toprule',
        r'Model & AUC & ACC & F1 & G-Mean & Vid-AUC & 95\% CI \\',
        r'\midrule',
    ]

    for key, label in order:
        if key not in results:
            continue
        o = results[key]['test']['overall']
        ci = o.get('boot_auc_95ci', [0, 0])
        lines.append(
            f'{label} & {fmt(o["auc"])} & {fmt(o["acc"])} & {fmt(o["f1"])} '
            f'& {fmt(o["gmean"])} & {fmt(o.get("vid_auc"))} '
            f'& [{fmt(ci[0])}, {fmt(ci[1])}] \\\\'
        )

    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
    ]

    path = os.path.join(out_dir, 'main_results.tex')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'  {path}')


def make_ablation(results, out_dir):
    ablation_runs = [
        ('run1v3_full',      r'Full model (spatial + freq + FAM)'),
        ('run3v2_spatial',   r'Spatial branch only'),
        ('run4v2_nofam',     r'Spatial + Freq (no FAM)'),
        ('run5_freq_highlw', r'Frequency only (H+L)'),
        ('run6_freq_high',   r'Frequency only (H)'),
        ('run7_freq_low',    r'Frequency only (L)'),
        ('run8_freq_s1high', r'Frequency only (S1-H)'),
    ]

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{Ablation study on FaceForensics++ C23. AUC with bootstrap 95\% CI.}',
        r'\label{tab:ablation}',
        r'\begin{tabular}{lccccc}',
        r'\toprule',
        r'Configuration & AUC & ACC & F1 & G-Mean & 95\% CI \\',
        r'\midrule',
    ]

    for key, label in ablation_runs:
        if key not in results:
            continue
        o = results[key]['test']['overall']
        ci = o.get('boot_auc_95ci', [0, 0])
        lines.append(
            f'{label} & {fmt(o["auc"])} & {fmt(o["acc"])} '
            f'& {fmt(o["f1"])} & {fmt(o["gmean"])} '
            f'& [{fmt(ci[0])}, {fmt(ci[1])}] \\\\'
        )

    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
    ]

    path = os.path.join(out_dir, 'ablation.tex')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'  {path}')


def make_budget(run_dir, out_dir):
    path = os.path.join(run_dir, 'budget.log')
    if not os.path.exists(path):
        print('  No budget.log found')
        return

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{GPU time budget (NVIDIA RTX 5050 Laptop, 8\,GB VRAM).}',
        r'\label{tab:budget}',
        r'\begin{tabular}{lrr}',
        r'\toprule',
        r'Run & Minutes & Cumulative \\',
        r'\midrule',
    ]

    with open(path) as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                name, mins, cum = parts[0], parts[1], parts[2]
                name_esc = name.replace('_', r'\_')
                lines.append(f'{name_esc} & {mins} & {cum} \\\\')

    lines += [
        r'\midrule',
        r'\textbf{Total budget} & \multicolumn{2}{c}{\textbf{600 min}} \\',
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
    ]

    out_path = os.path.join(out_dir, 'budget.tex')
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'  {out_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='D:/runs_ffpp/eval_results/all_results.json')
    p.add_argument('--run_dir', default='D:/runs_ffpp')
    p.add_argument('--out_dir', default='figures_ffpp')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if os.path.exists(args.results):
        results = load_results(args.results)
        print('Generating LaTeX tables:')
        make_main_results(results, args.out_dir)
        make_ablation(results, args.out_dir)
    else:
        print(f'No results at {args.results}')

    make_budget(args.run_dir, args.out_dir)
    print('Done.')


if __name__ == '__main__':
    main()
