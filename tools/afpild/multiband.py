"""Documented MBSS implementation for AFPILD; raw recordings are never modified.

AFPILD specifies MBSS and an initial approximately 3-second noise interval, but
not its coefficients. Here the equations/weights in Kamath & Loizou (2002),
Eqs. 4--9, provide explicit implementation choices; this is not a claim to
reproduce the unpublished AFPILD denoiser exactly. No output is peak normalized.

The implementation is tools.common.denoise.MultiBandSpectralSubtraction; this module
keeps the AFPILD settings and the function names used by the AFPILD scripts.
"""
from tools.common.denoise import MultiBandSpectralSubtraction

MBSS = MultiBandSpectralSubtraction(fs=16000, window=320, hop=160, nfft=512,
                                    bands=(0., 2000., 4000., 6000., 8000.),
                                    weights=(.09, .25, .32, .25, .09), beta=.002)
FS, WINDOW, HOP, NFFT = MBSS.fs, MBSS.window, MBSS.hop, MBSS.nfft
WEIGHTS, BANDS, BETA, EPS = MBSS.weights, MBSS.bands, MBSS.beta, MBSS.eps

transform = MBSS.transform
invert = MBSS.invert
noise_frames = MBSS.noise_frames
estimate_noise = MBSS.estimate_noise
subtract = MBSS.subtract
denoise = MBSS.denoise
