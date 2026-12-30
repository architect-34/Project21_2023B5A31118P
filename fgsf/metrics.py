import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, roc_curve


def youdens_j_threshold(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx = np.argmax(tpr - fpr)
    return float(thresholds[idx])


def compute_metrics(y_true, y_score, threshold=None):
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    if threshold is None:
        threshold = youdens_j_threshold(y_true, y_score)
    y_pred = (y_score >= threshold).astype(int)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return dict(
        acc=float(accuracy_score(y_true, y_pred)),
        auc=float(roc_auc_score(y_true, y_score)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        gmean=float(np.sqrt(sens * spec)),
        threshold=threshold,
    )


def bootstrap_auc(y_true, y_score, video_ids, n_resamples=2000, seed=42):
    rng = np.random.RandomState(seed)
    vids = np.unique(video_ids)
    aucs = []
    for _ in range(n_resamples):
        sel = rng.choice(len(vids), len(vids), replace=True)
        keep = set(vids[sel])
        mask = np.array([v in keep for v in video_ids])
        if len(np.unique(y_true[mask])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[mask], y_score[mask]))
    aucs = np.array(aucs)
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def video_level_auc(y_true, y_score, video_ids):
    vids = np.unique(video_ids)
    vt, vs = [], []
    for v in vids:
        m = video_ids == v
        vt.append(y_true[m][0])
        vs.append(float(np.mean(y_score[m])))
    return float(roc_auc_score(vt, vs))
