"""軌跡の処理（半径内の滞在時間・ラベル、補間、動きの統計、CSV 出力）。"""
import csv
from pathlib import Path

import numpy as np


def inside_duration(p, q, duration, radius=1.0):
    """等速で p から q へ動く点（XY）が、原点中心・半径 radius の円の中にいる時間（厳密解）。"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    a, b, c = d @ d, 2 * (p @ d), p @ p - radius ** 2
    if a < 1e-20:
        return float(duration if c <= 0 else 0)
    discriminant = b * b - 4 * a * c
    if discriminant <= 0:
        return 0.0
    lo, hi = sorted(((-b - np.sqrt(discriminant)) / (2 * a),
                     (-b + np.sqrt(discriminant)) / (2 * a)))
    return float(max(0, min(1, hi) - max(0, lo)) * duration)


def occupancy(t, xy, start, end, max_hold_s=0.1000001):
    """start〜end 秒のうち、半径 1 の円（原点中心）の中にいた時間の割合。

    位置は時刻 t の間を線形補間する。最後の時刻の位置は約 0.1 秒（max_hold_s）まで保持してよい。半径を変えるときは xy を半径で割って渡す。
    """
    t, xy = np.asarray(t), np.asarray(xy)
    if start < t[0] - 1e-7 or end > t[-1] + max_hold_s:
        raise ValueError('Target window outside annotation coverage')
    knots = np.unique(np.r_[start, t[(t > start) & (t < end)], end])
    pos = np.column_stack([np.interp(knots, t, xy[:, i]) for i in range(2)])
    return sum(inside_duration(p, q, dt) for p, q, dt in
               zip(pos[:-1], pos[1:], np.diff(knots))) / (end - start)


def motion_stats(t, xy):
    """5 秒の軌跡の速度・旋回角速度・直進性（座標の量子化に強い推定）。

    0.1 秒刻みに補間して Savitzky–Golay で平滑化し、1 秒変位から速度、0.5 秒ごとの進行方向の変化から旋回を求める。
    """
    from scipy import signal as sig
    grid = np.arange(50) / 10
    xy = np.stack([np.interp(grid, t, xy[:, j]) for j in range(2)], 1)
    sm = sig.savgol_filter(xy, 11, 2, axis=0, mode='interp')
    a = np.arange(.5, 4.41, .5)
    v = np.stack([np.interp(a + .5, grid, sm[:, j]) - np.interp(a - .5, grid, sm[:, j]) for j in range(2)], 1)
    speed = np.linalg.norm(v, axis=1)
    turn = np.diff(np.unwrap(np.arctan2(v[:, 1], v[:, 0]))) / .5
    keep = (speed[:-1] > .15) & (speed[1:] > .15)
    length = np.linalg.norm(np.diff(sm, axis=0), axis=1).sum()
    return dict(speed=speed, turn=abs(turn[keep]), straightness=float(np.linalg.norm(sm[-1] - sm[0]) / max(length, 1e-9)))


def interpolate_one_second(times, xs, ys):
    """PCHIP 補間で 0, 1, 2, ... 秒（最後の時刻の切り捨てまで）の位置を求める。外挿はしない。"""
    import math
    from scipy.interpolate import PchipInterpolator
    targets = range(math.floor(times[-1]) + 1)
    x_spline = PchipInterpolator(times, xs, extrapolate=False)
    y_spline = PchipInterpolator(times, ys, extrapolate=False)
    return [(target, float(x_spline(target)), float(y_spline(target))) for target in targets]


def write_trajectory_csv(path, rows, pid):
    """(t, x, y) の列を、見出し t,pid,x,y の CSV に書く。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['t', 'pid', 'x', 'y'])
        for t, x, y in rows:
            writer.writerow([f'{t:.6f}', pid, f'{x:.10f}', f'{y:.10f}'])


def linestring_wkt(coordinates):
    points = ', '.join(f'{x:.10f} {y:.10f}' for x, y in coordinates)
    return f'LINESTRING ({points})'


def write_crowd_csv(path, person_id, start_time, coordinates):
    """1 人分の軌跡を、リポジトリの crowd CSV（id,start_time,geom。geom は 1 秒間隔の LINESTRING）で書く。"""
    with Path(path).open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['id', 'start_time', 'geom'])
        writer.writerow([person_id, start_time, linestring_wkt(coordinates)])
