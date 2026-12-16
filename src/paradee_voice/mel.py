"""Dependency-light 16 kHz log-mel front end for the compact speaker encoder.

Matches torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160,
n_mels=80, f_min=20, f_max=7600, power=2.0) with the default HTK mel scale and
no area normalisation, using only NumPy.
"""
from __future__ import annotations
import numpy as np

def _hann(n: int) -> np.ndarray:
    # periodic Hann (torch.hann_window default)
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)

def _mel_htk(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)

def _hz_htk(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

def mel_filterbank(sr=16000, n_fft=400, n_mels=80, f_min=20.0, f_max=7600.0):
    bins = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, bins)
    m_pts = np.linspace(_mel_htk(f_min), _mel_htk(f_max), n_mels + 2)
    f_pts = _hz_htk(m_pts)
    fb = np.zeros((n_mels, bins), dtype=np.float64)
    for i in range(n_mels):
        lo, ce, hi = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (freqs - lo) / max(ce - lo, 1e-9)
        down = (hi - freqs) / max(hi - ce, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb.astype(np.float32)

def logmel16k(wav: np.ndarray, sr: int = 16000, n_fft: int = 400, hop: int = 160,
              n_mels: int = 80, f_min: float = 20.0, f_max: float = 7600.0,
              normalize: bool = True) -> np.ndarray:
    """Return normalised log-mel [n_mels, frames] (float32)."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sr != 16000:
        raise ValueError("logmel16k expects 16 kHz audio")
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size), mode="reflect")
    x = np.pad(x, (n_fft // 2, n_fft // 2), mode="reflect")
    n_frames = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_frames)[:, None] * hop + np.arange(n_fft)[None, :]
    frames = x[idx] * _hann(n_fft)[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2  # [T, bins]
    mel = spec @ mel_filterbank(sr, n_fft, n_mels, f_min, f_max).T  # [T, n_mels]
    lm = np.log(np.maximum(mel, 1e-6)).T.astype(np.float32)       # [n_mels, T]
    if normalize:
        lm = (lm - lm.mean(-1, keepdims=True)) / np.maximum(lm.std(-1, keepdims=True), 1e-4)
    return lm
