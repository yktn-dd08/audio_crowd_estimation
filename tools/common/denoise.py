"""雑音除去の共通関数。

- MultiBandSpectralSubtraction：多帯域スペクトル減算（Kamath & Loizou 2002 の式 4〜9）。元は tools/afpild/multiband.py。
- quantile_spectral_subtraction：周波数ごとのパワーの分位点を雑音とみなす単純なスペクトル減算。元は tools/starss23/codex/improve.py の denoise_step。
（tools/denoise.py のスペクトル減算・ウィーナーフィルタとは別の実装）
"""
import numpy as np
from scipy import ndimage, signal


class MultiBandSpectralSubtraction:
    """多帯域スペクトル減算。帯域ごとの SNR から減算係数 α を決め、元の位相で逆 STFT する。出力のピーク正規化はしない。

    既定値は AFPILD 評価で使った設定（16 kHz、Hamming 20 ms、hop 10 ms、FFT 512、0–2–4–6–8 kHz の 4 帯域）。
    """

    def __init__(self, fs=16000, window=320, hop=160, nfft=512, bands=(0., 2000., 4000., 6000., 8000.),
                 weights=(.09, .25, .32, .25, .09), beta=.002, eps=1e-20):
        self.fs, self.window, self.hop, self.nfft = fs, window, hop, nfft
        self.bands = np.array(bands, dtype=float)
        self.weights = np.array(weights, dtype=float)
        self.beta, self.eps = beta, eps

    def transform(self, y):
        return signal.stft(y, self.fs, window='hamming', nperseg=self.window,
                           noverlap=self.window - self.hop, nfft=self.nfft, boundary='zeros', padded=True)

    def invert(self, z, length):
        _, y = signal.istft(z, self.fs, window='hamming', nperseg=self.window,
                            noverlap=self.window - self.hop, nfft=self.nfft, boundary=True)
        return y[:length]

    def noise_frames(self, prefix, first_event_s, mode='quiet', noise_end_s=3., margin_s=.2,
                     min_frames=20, quiet_fraction=.3):
        """雑音推定に使うフレームを全チャンネル共通で選ぶ（prefix は (サンプル, チャンネル)）。

        mode='quiet'：noise_end_s 秒と「最初の足音の margin_s 秒前」の早い方までの候補から、
        エネルギーの小さい quiet_fraction（最低 min_frames）を選ぶ。mode='first3s' 等：noise_end_s 秒までを全部使う。
        """
        _, times, _ = self.transform(prefix[:, 0])
        end = min(noise_end_s, first_event_s - margin_s) if mode == 'quiet' else noise_end_s
        half = self.window / (2 * self.fs)
        valid = np.flatnonzero((times >= half) & (times <= end - half))
        assert len(valid) >= min_frames
        energies = []
        for ch in range(prefix.shape[1]):
            _, _, z = self.transform(prefix[:, ch])
            energies.append((np.abs(z[:, valid]) ** 2).sum(axis=0))
        energy = np.mean(energies, axis=0)
        if mode == 'quiet':
            valid = np.sort(valid[np.argsort(energy)[:max(min_frames, int(np.ceil(quiet_fraction * len(valid))))]])
        step = self.hop / self.fs
        return valid, {'mode': mode, 'candidate_end_s': end,
                       'selected_frame_times_s': times[valid].tolist(),
                       'selected_frames': len(valid),
                       'actual_selected_span_s': [float(times[valid[0]] - step), float(times[valid[-1]] + step)]}

    def estimate_noise(self, prefix, frame_indices):
        """選んだフレームの平均パワースペクトルをチャンネルごとに返す。"""
        spectra = []
        for ch in range(prefix.shape[1]):
            _, _, z = self.transform(prefix[:, ch])
            spectra.append(np.mean(np.abs(z[:, frame_indices]) ** 2, axis=1))
        return np.array(spectra)

    def subtract(self, z, noise_power):
        """帯域ごとの SNR で係数を変えてパワーを減算する。

        振幅を 5 フレームの重みで平滑化してから減算し、0 以下になった値は観測パワー × beta で置き換える。
        """
        amplitude = np.abs(z)
        smoothed = ndimage.convolve1d(amplitude, self.weights, axis=1, mode='nearest')
        power = smoothed ** 2
        clean = np.empty_like(power)
        freq = np.fft.rfftfreq(self.nfft, 1 / self.fs)
        alphas = []
        for low, high in zip(self.bands[:-1], self.bands[1:]):
            mask = (freq >= low) & ((freq < high) if high < self.fs / 2 else (freq <= high))
            snr = 10 * np.log10((power[mask].sum(axis=0) + self.eps) / (noise_power[mask].sum() + self.eps))
            alpha = np.where(snr < -5., 5., np.where(snr > 20., 1., 4. - .15 * snr))
            delta = 1. if high <= 1000 else (2.5 if high <= self.fs / 2 - 2000 else 1.5)
            estimate = power[mask] - alpha[None, :] * delta * noise_power[mask, None]
            clean[mask] = np.where(estimate > 0., estimate, self.beta * power[mask])
            alphas.append([float(alpha.mean()), float(np.min(alpha)), float(np.max(alpha))])
        phase = z / np.maximum(amplitude, self.eps)
        return np.sqrt(clean) * phase, {'alpha_mean_min_max_by_band': alphas,
                                        'floored_bin_fraction': float(np.mean(clean == self.beta * power))}

    def denoise(self, y, noise_power):
        _, _, z = self.transform(y)
        enhanced, diagnostics = self.subtract(z, noise_power)
        result = self.invert(enhanced, len(y))
        assert len(result) == len(y) and np.isfinite(result).all()
        return result, diagnostics


def quantile_spectral_subtraction(y, n_fft=512, hop_length=128, quantile=.15, over_subtraction=1.2, floor=.02):
    """周波数ごとのパワーの quantile 点を雑音とみなし、振幅マスクで減算する（librosa の STFT）。"""
    import librosa
    z = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    power = abs(z) ** 2
    noise = np.quantile(power, quantile, axis=1, keepdims=True)
    mask = np.sqrt(np.maximum(1 - over_subtraction * noise / (power + 1e-14), floor))
    result = librosa.istft(z * mask, hop_length=hop_length, length=len(y))
    return result.astype(np.float32)
