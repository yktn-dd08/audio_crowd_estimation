"""音声読み込みと音量の共通関数。"""
import math

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _resample(y, rate, fs, axis=0):
    if rate == fs:
        return y
    g = math.gcd(rate, fs)
    return resample_poly(y, fs // g, rate // g, axis=axis).astype(np.float32)


def read_audio(path, fs=16000, channel=0):
    """1 チャンネルを float32 で読み、fs に変換する（チャンネル平均はしない）。"""
    y, sr = sf.read(path, dtype='float32', always_2d=True)
    y = _resample(y[:, channel], sr, fs)
    if not np.isfinite(y).all() or not len(y):
        raise ValueError(f'Invalid audio: {path}')
    return y


def read_multichannel(path, start=0, duration=None, fs=16000, channels=None):
    """start 秒から duration 秒（None は最後まで）を読み、fs に変換して (チャンネル, サンプル) で返す。

    channels を指定するとチャンネル数がそれと違う場合にエラーにする。
    """
    with sf.SoundFile(path) as f:
        f.seek(round(start * f.samplerate))
        y = f.read(-1 if duration is None else round(duration * f.samplerate), dtype='float32', always_2d=True)
        rate = f.samplerate
    if channels is not None and y.shape[1] != channels:
        raise ValueError(f'Expected {channels} channels')
    return _resample(y, rate, fs).T


def reference_rms(y, fs=16000, window_s=0.1):
    """window_s 秒の移動 RMS の最大値（前後の無音の長さに依らない音量の目安）。"""
    n = round(window_s * fs)
    power = np.convolve(np.asarray(y, dtype=np.float64) ** 2,
                        np.ones(n) / n, mode='valid') if len(y) >= n else np.array([np.mean(y ** 2)])
    return float(np.sqrt(power.max()))
