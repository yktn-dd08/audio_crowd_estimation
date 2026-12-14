"""背景雑音の推定と、ガウス雑音の生成。"""
import numpy as np
import scipy.signal as signal


def quiet_statistics(y, fs=16000, frame_s=.05, hop_s=.025, quantile=.2, nfft=1024):
    """frame_s 秒フレームのパワーの下位 quantile 点を背景パワーとし、それ以下のフレームから背景のスペクトルを推定する。

    戻り値は (統計量の dict, 周波数, パワースペクトル密度)。密度は積分が背景パワーになるよう合わせる。
    """
    y = np.asarray(y, dtype=np.float64)
    n = round(frame_s * fs); hop = round(hop_s * fs)
    if len(y) < n or not np.isfinite(y).all():
        raise ValueError('Invalid recording for noise estimation')
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::hop]
    frames = frames - frames.mean(axis=1, keepdims=True)
    powers = np.mean(frames ** 2, axis=1)
    level = float(np.quantile(powers, quantile))
    selected = frames[powers <= level]
    f, psd = signal.periodogram(selected, fs=fs, window='hann', nfft=nfft, axis=-1, scaling='density', detrend=False)
    psd = np.mean(psd, axis=0)
    energy = float(np.trapezoid(psd, f))
    if energy <= 0 or level <= 0:
        raise ValueError('Noise estimate must be positive')
    psd *= level / energy
    return dict(noise_power=level, noise_rms=float(np.sqrt(level)),
                total_power=float(np.mean((y - y.mean()) ** 2)), quiet_frames=len(selected), frames=len(frames)), f, psd


def gaussian_filter(frequency, psd, power, taps=513, fs=16000):
    """白色雑音を psd の形にする FIR フィルタ。出力の期待パワーが power になるよう係数を合わせる。"""
    if power <= 0 or not np.isfinite(psd).all() or np.any(psd < 0):
        raise ValueError('Invalid Gaussian noise PSD')
    h = signal.firwin2(taps, frequency, np.sqrt(np.maximum(psd, 0)), fs=fs)
    if not np.sum(h * h) > 0:
        raise ValueError('Degenerate Gaussian filter')
    return (h * np.sqrt(power / np.sum(h * h))).astype(np.float64)


def noise_pair(rng, n, power, h):
    """同じ乱数から白色雑音（期待パワー power）と、フィルタ h を通した有色雑音を n サンプルずつ作る。

    実現ごとの RMS 正規化はしない（ガウス過程のまま）。
    """
    z = rng.standard_normal(n + len(h) - 1)
    white = (z[:n] * np.sqrt(power)).astype(np.float32)
    colored = signal.fftconvolve(z, h, mode='valid').astype(np.float32)
    if len(colored) != n:
        raise AssertionError('Noise length mismatch')
    return white, colored
