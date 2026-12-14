"""評価指標・ブートストラップ・イベント照合・ラベル分布合わせの共通関数。"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

EPS = 1e-15


def corr(x, y, eps=EPS):
    """ピアソン相関。どちらかがほぼ一定なら 0 を返す。"""
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > eps and np.std(y) > eps else 0.


def score(y, p):
    """MAE・RMSE・平均誤差（予測−正解）と、[0, 1] の外に出た予測の割合。"""
    return dict(mae=float(np.mean(np.abs(y - p))), rmse=float(np.sqrt(np.mean((y - p) ** 2))),
                bias=float(np.mean(p - y)), out_of_range_fraction=float(np.mean((p < 0) | (p > 1))))


def macro_mae(y, p, groups):
    """グループ（録音など）ごとの MAE を求め、その平均を返す。"""
    return float(pd.DataFrame(dict(y=y, p=p, g=groups)).assign(e=lambda d: abs(d.y - d.p)).groupby('g').e.mean().mean())


def bootstrap_means(values, n_boot, rng):
    """values（録音・被験者などのまとまりごとの値）を復元抽出したときの平均を n_boot 個返す。

    rng.choice(values, (n_boot, n)) と同じ乱数列・同じ結果になる。
    """
    values = np.asarray(values)
    return values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)


def match_events(t, u, limit, distances=None, radius=None, eps=EPS):
    """時刻 t（正解）と u（予測）を 1 対 1 に対応づける。

    時刻差 limit 以内（distances と radius を与えると距離 radius 以内も条件）で対応数を最大にし、
    その中で時刻差の合計を最小にする。対応した (t の添字, u の添字) を返す。
    """
    dt = np.abs(t[:, None] - u[None, :])
    valid = dt <= limit
    if radius is not None:
        valid &= distances <= radius
    cost = np.full((len(t), len(u) + len(t)), len(t) + 1., dtype=float)
    cost[:, :len(u)] = np.where(valid, dt / max(limit, eps), 1e9)
    i, j = linear_sum_assignment(cost)
    keep = j < len(u)
    return i[keep], j[keep]


BIN_LABELS = ['0', '(0,0.2]', '(0.2,0.4]', '(0.4,0.6]', '(0.6,0.8]', '(0.8,1]']


def label_bins(y):
    """[0, 1] のラベルを 6 区分（0 と、0.2 刻みの 5 区分）の番号にする。"""
    y = np.asarray(y, float)
    if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
        raise ValueError('Targets outside [0,1]')
    return np.where(y <= 1e-7, 0, np.clip(np.ceil(y * 5), 1, 5)).astype(int)


def make_profile(train_y, reference_y, split, smoothing=.1):
    """学習ラベルの分布を参照ラベルの分布に近づけるための、学習例ごとの抽選確率を作る。

    区分ごとの目標割合 = (1 - smoothing) × 参照の割合 + smoothing × 学習の割合。
    """
    train_y = np.asarray(train_y); reference_y = np.asarray(reference_y)
    tb, rb = label_bins(train_y), label_bins(reference_y)
    counts = np.bincount(tb, minlength=6)
    base = counts / len(train_y); ref = np.bincount(rb, minlength=6) / len(reference_y)
    target = (1 - smoothing) * ref + smoothing * base
    if np.any((counts == 0) & (target > 0)):
        raise ValueError('Reference bin has no synthetic scene support')
    probabilities = target[tb] / counts[tb]
    probabilities /= probabilities.sum()
    order = np.argsort(train_y)
    median = float(train_y[order[np.searchsorted(np.cumsum(probabilities[order]), .5)]])
    return dict(reference_split=split, smoothing=smoothing, reference_n=len(reference_y),
                empirical_reference_histogram=ref.tolist(), target_histogram=target.tolist(),
                original_histogram=base.tolist(), item_probabilities=probabilities.tolist(),
                expected_target_mean=float(np.sum(probabilities * train_y)), expected_zero_fraction=float(target[0]),
                weighted_median=median, effective_sample_size=float(1 / np.sum(probabilities ** 2)),
                reference_label_mean=float(reference_y.mean()),
                interpretation=('Balanced distribution with the same replacement sampler' if split == 'balanced_control' else
                                'Development-estimated distribution' if split == 'dev' else
                                'Reference only: evaluation-label distribution assumed known; not an independent test'))
