"""Generate figures for the report from evaluation results.

Produces:
  - ROC curves (per-model overlay) — requires prediction .npz files
  - Ablation bar chart (AUC comparison)
  - Training curves (loss + val AUC)
  - Frequency ablation grouped bar chart

Usage:
    python make_figures.py --results D:/runs_ffpp/eval_results/all_results.json \
        --run_dir D:/runs_ffpp --out_dir figures_ffpp
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from sklearn.metrics import roc_curve, auc as sk_auc


RUN_ORDER = [
    'run1v3_full', 'run3v2_spatial', 'run4v2_nofam',
    'run5_freq_highlw', 'run6_freq_high', 'run7_freq_low', 'run8_freq_s1high',
]

DISPLAY_NAMES = {
    'run1v3_full':      'FGSF-Net\n(Full)',
    'run3v2_spatial':   'Spatial\nOnly',
    'run4v2_nofam':     'No FAM',
    'run5_freq_highlw': 'Freq\nH+L',
    'run6_freq_high':   'Freq\nH',
    'run7_freq_low':    'Freq\nL',
    'run8_freq_s1high': 'Freq\nS1-H',
}

SHORT_NAMES = {
    'run1v3_full':      'Full (FGSF-Net)',
    'run3v2_spatial':   'Spatial only',
    'run4v2_nofam':     'No FAM',
    'run5_freq_highlw': 'Freq H+L',
    'run6_freq_high':   'Freq H only',
    'run7_freq_low':    'Freq L only',
    'run8_freq_s1high': 'Freq S1-H',
}

MAIN_COLORS = {
    'run1v3_full':      '#2176AE',
    'run3v2_spatial':   '#57B8FF',
    'run4v2_nofam':     '#B66D0D',
    'run5_freq_highlw': '#FBB13C',
    'run6_freq_high':   '#FE6847',
    'run7_freq_low':    '#A3333D',
    'run8_freq_s1high': '#AA78A6',
}


def load_results(path):
    with open(path) as f:
        return json.load(f)


def plot_roc_curves(results, pred_dir, out_dir):
    """Plot overlaid ROC curves from saved prediction files."""
    fig, ax = plt.subplots(figsize=(7, 6.5))

    for run in RUN_ORDER:
        pred_path = os.path.join(pred_dir, f'{run}.npz')
        if not os.path.exists(pred_path):
            continue
        data = np.load(pred_path)
        labels, scores = data['labels'], data['scores']
        fpr, tpr, _ = roc_curve(labels, scores)
        auc_val = sk_auc(fpr, tpr)
        name = SHORT_NAMES.get(run, run)
        color = MAIN_COLORS.get(run, None)
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.4f})',
                color=color, linewidth=1.8)

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves — FaceForensics++ C23 Test Set', fontsize=13)
    ax.legend(fontsize=9, loc='lower right')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.2)
    ax.set_aspect('equal')

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'roc_curves.pdf'), dpi=200)
    fig.savefig(os.path.join(out_dir, 'roc_curves.png'), dpi=200)
    plt.close(fig)
    print('  roc_curves.pdf/png')


def plot_ablation_bars(results, out_dir):
    """AUC + F1 grouped bar chart for the ablation study."""
    main_runs = ['run1v3_full', 'run3v2_spatial', 'run4v2_nofam']
    freq_runs = ['run5_freq_highlw', 'run6_freq_high', 'run7_freq_low', 'run8_freq_s1high']
    all_runs = main_runs + freq_runs
    runs = [r for r in all_runs if r in results]

    names = [DISPLAY_NAMES.get(r, r) for r in runs]
    aucs = [results[r]['test']['overall']['auc'] for r in runs]
    f1s = [results[r]['test']['overall']['f1'] for r in runs]
    cis = []
    for r in runs:
        ci = results[r]['test']['overall'].get('boot_auc_95ci', [0, 0])
        cis.append((aucs[runs.index(r)] - ci[0], ci[1] - aucs[runs.index(r)]))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(runs))
    w = 0.33

    auc_errs = np.array(cis).T
    bars1 = ax.bar(x - w/2, aucs, w, label='AUC', color='#2176AE',
                   edgecolor='white', linewidth=0.5,
                   yerr=auc_errs, capsize=3, error_kw={'linewidth': 1})
    bars2 = ax.bar(x + w/2, f1s, w, label='F1', color='#FBB13C',
                   edgecolor='white', linewidth=0.5)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Ablation Study: Test Set Performance (FF++ C23)', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.legend(fontsize=10)
    ax.set_ylim(0.4, 1.05)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='y', alpha=0.2)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7.5)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7.5)

    ax.axvline(x=len(main_runs) - 0.5, color='gray', linestyle='--', alpha=0.4)
    ax.text(len(main_runs)/2 - 0.5, 0.42, 'Main Models', ha='center',
            fontsize=9, style='italic', color='gray')
    ax.text(len(main_runs) + len(freq_runs)/2 - 0.5, 0.42, 'Frequency-Only',
            ha='center', fontsize=9, style='italic', color='gray')

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'ablation_bars.pdf'), dpi=200)
    fig.savefig(os.path.join(out_dir, 'ablation_bars.png'), dpi=200)
    plt.close(fig)
    print('  ablation_bars.pdf/png')


def plot_training_curves(run_dir, out_dir):
    """Plot training loss and validation AUC from log.txt files."""
    target_runs = {
        'run1v3_full': 'Full (FGSF-Net)',
        'run3v2_spatial': 'Spatial only',
        'run4v2_nofam': 'No FAM',
        'run5_freq_highlw': 'Freq H+L',
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for run_name, label in target_runs.items():
        log_path = os.path.join(run_dir, run_name, 'log.txt')
        if not os.path.exists(log_path):
            continue
        epochs, train_loss, val_auc = [], [], []
        with open(log_path) as f:
            for line in f:
                parts = line.strip().split()
                try:
                    ep = int(parts[1])
                    tl = float(parts[2].split('=')[1])
                    auc_val = float(parts[4].split('=')[1])
                    epochs.append(ep)
                    train_loss.append(tl)
                    val_auc.append(auc_val)
                except (IndexError, ValueError):
                    continue
        if epochs:
            color = MAIN_COLORS.get(run_name)
            ax1.plot(epochs, train_loss, marker='o', markersize=4,
                     label=label, color=color, linewidth=1.5)
            ax2.plot(epochs, val_auc, marker='o', markersize=4,
                     label=label, color=color, linewidth=1.5)

    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Training Loss', fontsize=11)
    ax1.set_title('Training Loss', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.2)

    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Validation AUC', fontsize=11)
    ax2.set_title('Validation AUC', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.2)
    ax2.set_ylim(0.5, 1.0)

    fig.suptitle('Training Dynamics — FF++ C23', fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'training_curves.pdf'), dpi=200)
    fig.savefig(os.path.join(out_dir, 'training_curves.png'), dpi=200)
    plt.close(fig)
    print('  training_curves.pdf/png')


def plot_saliency_grid(saliency_dir, out_dir):
    """Compose saliency overlay grid from saved images."""
    sal_path = os.path.join(saliency_dir, 'saliency_grid.png')
    if not os.path.exists(sal_path):
        print('  (no saliency_grid.png found, skipping)')
        return
    import shutil
    shutil.copy2(sal_path, os.path.join(out_dir, 'saliency_overlays.png'))
    print('  saliency_overlays.png (copied)')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='D:/runs_ffpp/eval_results/all_results.json')
    p.add_argument('--run_dir', default='D:/runs_ffpp')
    p.add_argument('--pred_dir', default='D:/runs_ffpp/eval_results/predictions')
    p.add_argument('--out_dir', default='figures_ffpp')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if os.path.exists(args.results):
        results = load_results(args.results)
        print('Generating figures from evaluation results:')
        plot_ablation_bars(results, args.out_dir)

        if os.path.isdir(args.pred_dir):
            plot_roc_curves(results, args.pred_dir, args.out_dir)
        else:
            print('  (no predictions dir, skipping ROC curves)')
    else:
        print(f'No results file at {args.results}')

    print('\nGenerating training curve figures:')
    plot_training_curves(args.run_dir, args.out_dir)

    print('\nChecking for saliency overlays:')
    plot_saliency_grid(os.path.join(args.run_dir, 'eval_results'), args.out_dir)

    print(f'\nAll figures saved to {args.out_dir}/')


if __name__ == '__main__':
    main()
