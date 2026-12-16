"""Reusable, calibrated evaluation metrics for Paradee Voice.

The module is split into a dependency-light core and lazy wrappers around the
heavy models:

* Core (NumPy/SciPy): audio loading/resampling, waveform sanity, F0 / energy /
  rate / voiced-fraction statistics, the harmonic-to-noise ratio (HNR) buzz
  diagnostic, log-mel DTW, cosine similarity, ROC-AUC / EER, Platt calibration
  of raw cosine similarities against anchor pairs, bootstrap confidence
  intervals, WER/CER normalisation and paired bootstrap.
* Lazy wrappers: SpeechBrain ECAPA (`speechbrain/spkrec-ecapa-voxceleb`) and
  WavLM X-Vector (`microsoft/wavlm-base-plus-sv`) speaker encoders, UTMOS22
  strong (`tarepan/SpeechMOS:v1.2.0`) and UTMOSv2 (`sarulab-speech/UTMOSv2`),
  and Whisper WER through either `faster-whisper` or `openai-whisper`.

Importing this module does not import torch, speechbrain, whisper, utmos or
transformers; those imports happen inside the wrapper constructors, so the
core can be unit-tested on a CPU-only checkout with NumPy/SciPy/librosa.

Metric definitions (kept deliberately explicit because later experiments are
compared against them):

* ``f0_stats``: librosa.pyin, 24 kHz, hop 10 ms (240 samples) / 25 ms frames
  (2048 samples), fmin=65 Hz, fmax=500 Hz. F0 mean/std/median are over voiced
  frames only; ``voiced_fraction`` is voiced frames / all frames.
* ``energy_stats``: 25 ms frames, 10 ms hop. Frame energies in dBFS. A frame
  is "silent" when it is more than 35 dB below the loudest 25 ms frame and
  below -45 dBFS; leading/trailing silence follow the same threshold.
* ``hnr_diagnostic``: mirrors upstream ``train_vhead.py::harm_loss``. For every
  STFT frame (2048-sample Hann window, 512 hop) with a steady voiced pitch
  (F0 > 100 Hz at the frame and +-2 neighbouring 80 fps F0 frames), energy on
  harmonic bins (distance of frequency/F0 from an integer < 0.15) is divided
  by energy on inter-harmonic bins (|frac - 0.5| < 0.15), per 1 kHz band; the
  reported value is 10*log10(E_harm / E_between) averaged over steady voiced
  frames. Higher = cleaner / less buzzy. ``hnr_2_4khz_db`` is the mean of the
  2-3 and 3-4 kHz bands, matching the number quoted in the Paradee README
  (Kokoro 3.1 dB, Paradee 1.0 1.3 dB, Paradee 1.1 3.9 dB).
* ``logmel`` / ``dtw_logmel_l1``: same front-end as upstream
  ``training/scripts/common.py`` (RMS-normalised waveform, 80-bin HTK mel,
  n_fft=1024, hop=256, log clamp 1e-5, L1 frame cost, DTW path mean).
* ``roc_auc`` / ``eer`` / ``fit_platt``: "same speaker" is the positive class
  and higher cosine similarity means "more likely same speaker".
* ``normalized_similarity``: (raw - anchor_cross_mean) / (anchor_same_mean -
  anchor_cross_mean), i.e. 0 at the cross-voice anchor mean and 1 at the
  same-voice anchor mean. Raw ECAPA cosine is encoder-specific; always report
  the anchors next to it.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

SR = 24000
SPK_SR = 16000

# ---------------------------------------------------------------------------
# Audio I/O and basic signal utilities
# ---------------------------------------------------------------------------


def resample_audio(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resample a mono waveform (scipy.signal.resample_poly)."""
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out or x.size == 0:
        return x
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr_in), int(sr_out))
    y = resample_poly(x.astype(np.float64), int(sr_out) // g, int(sr_in) // g)
    return y.astype(np.float32)


def read_audio(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Read a WAV/FLAC file as mono float32. Returns (waveform, sample_rate)."""
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if target_sr is not None and int(sr) != int(target_sr):
        x = resample_audio(x, int(sr), int(target_sr))
        return x, int(target_sr)
    return x, int(sr)


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def rms_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / max(float(np.sqrt(np.mean(x * x))), eps)


def waveform_stats(
    x: np.ndarray, sr: int = SR, clip_threshold: float = 0.99, silence_dbfs: float = -50.0
) -> dict[str, Any]:
    """Basic sanity/level stats for one waveform."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(x.size)
    dur = n / float(sr) if sr else 0.0
    finite = np.isfinite(x)
    nan_count = int(np.isnan(x).sum())
    inf_count = int(np.isinf(x).sum())
    xf = x[finite] if finite.any() else np.zeros(1, dtype=np.float64)
    peak = float(np.max(np.abs(xf))) if xf.size else 0.0
    r = float(np.sqrt(np.mean(xf * xf))) if xf.size else 0.0
    rms_dbfs = 20.0 * math.log10(max(r, 1e-12))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
    clip99 = float(np.mean(np.abs(xf) >= 0.99)) if xf.size else 0.0
    clip999 = float(np.mean(np.abs(xf) >= 0.999)) if xf.size else 0.0
    return {
        "duration_s": round(dur, 4),
        "n_samples": n,
        "sr": int(sr),
        "peak": peak,
        "peak_dbfs": round(peak_dbfs, 3),
        "rms": r,
        "rms_dbfs": round(rms_dbfs, 3),
        "dc_offset": float(np.mean(xf)) if xf.size else 0.0,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "nonfinite": bool(nan_count or inf_count),
        "clipping_frac_ge_0.99": clip99,
        "clipping_frac_ge_0.999": clip999,
        "clipping_frac_ge_threshold": clip99 if clip_threshold == 0.99 else float(np.mean(np.abs(xf) >= clip_threshold)) if xf.size else 0.0,
        "silent": bool(r < 10.0 ** (silence_dbfs / 20.0)),
    }


# ---------------------------------------------------------------------------
# Acoustic diagnostics: F0, energy, rate, HNR, log-mel DTW
# ---------------------------------------------------------------------------


def estimate_f0_curve(
    x: np.ndarray,
    sr: int = SR,
    fmin: float = 65.0,
    fmax: float = 500.0,
    hop_length: int = 300,
    frame_length: int = 2048,
) -> dict[str, Any]:
    """Estimate an F0 track with librosa.pyin. Unvoiced frames are NaN."""
    import librosa

    y = np.asarray(x, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length,
            hop_length=hop_length, center=True,
        )
    f0 = np.asarray(f0, dtype=np.float64)
    voiced = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0)
    return {
        "f0": np.where(voiced, f0, np.nan),
        "voiced": voiced,
        "voiced_prob": np.asarray(voiced_prob, dtype=np.float64),
        "hop_length": int(hop_length),
        "sr": int(sr),
        "frame_length": int(frame_length),
        "fmin": float(fmin),
        "fmax": float(fmax),
    }


def summarize_f0(curve: dict[str, Any]) -> dict[str, Any]:
    f0 = np.asarray(curve["f0"], dtype=np.float64)
    voiced = np.asarray(curve["voiced"], dtype=bool)
    v = f0[voiced & np.isfinite(f0)]
    n_frames = int(f0.size)
    out = {
        "f0_method": "librosa.pyin",
        "f0_frame_rate_hz": round(curve["sr"] / curve["hop_length"], 3),
        "f0_n_frames": n_frames,
        "f0_n_voiced": int(v.size),
        "voiced_fraction": float(v.size / n_frames) if n_frames else 0.0,
    }
    if v.size:
        out.update({
            "f0_mean_hz": float(v.mean()),
            "f0_std_hz": float(v.std()),
            "f0_median_hz": float(np.median(v)),
            "f0_p10_hz": float(np.percentile(v, 10)),
            "f0_p90_hz": float(np.percentile(v, 90)),
        })
    else:
        out.update({"f0_mean_hz": float("nan"), "f0_std_hz": float("nan"),
                    "f0_median_hz": float("nan"), "f0_p10_hz": float("nan"), "f0_p90_hz": float("nan")})
    return out


def f0_stats(x: np.ndarray, sr: int = SR, **kwargs) -> dict[str, Any]:
    """Convenience wrapper: estimate and summarise F0 in one call."""
    curve = estimate_f0_curve(x, sr, **kwargs)
    return summarize_f0(curve)


def energy_stats(
    x: np.ndarray,
    sr: int = SR,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    quiet_relative_db: float = 35.0,
    silence_dbfs: float = -45.0,
) -> dict[str, Any]:
    """Frame energy statistics (dBFS), silence fractions and leading/trailing silence."""
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    frame = max(1, int(round(sr * frame_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    if y.size < frame:
        y = np.pad(y, (0, frame - y.size))
    n_frames = 1 + (y.size - frame) // hop
    idx = np.arange(n_frames)[:, None] * hop + np.arange(frame)[None, :]
    frames = y[idx] if n_frames * frame <= 20_000_000 else None
    if frames is None:  # very long clip: chunk to bound memory
        rms_frames = np.array([rms(y[i * hop:i * hop + frame]) for i in range(n_frames)])
    else:
        rms_frames = np.sqrt(np.mean(frames * frames, axis=1))
    db = 20.0 * np.log10(np.maximum(rms_frames, 1e-12))
    max_db = float(db.max()) if db.size else -120.0
    quiet_thr = max(silence_dbfs, max_db - quiet_relative_db)
    silent = db < quiet_thr
    active = ~silent
    # leading/trailing silence (in seconds) at the same threshold
    first = int(np.argmax(active)) if active.any() else n_frames
    last = int(n_frames - 1 - np.argmax(active[::-1])) if active.any() else -1
    frame_s = hop / float(sr)
    leading = first * frame_s if active.any() else float(y.size / sr)
    trailing = (n_frames - 1 - last) * frame_s if active.any() else float(y.size / sr)
    return {
        "energy_frame_count": int(n_frames),
        "energy_db_mean": float(db.mean()) if db.size else float("nan"),
        "energy_db_std": float(db.std()) if db.size else float("nan"),
        "energy_db_max": max_db,
        "energy_quiet_threshold_dbfs": round(quiet_thr, 2),
        "silence_frac": float(silent.mean()) if db.size else 0.0,
        "silence_frac_below_-45dbfs": float(np.mean(db < -45.0)) if db.size else 0.0,
        "active_frac": float(active.mean()) if db.size else 0.0,
        "leading_silence_s": round(float(leading), 3),
        "trailing_silence_s": round(float(trailing), 3),
    }


def rate_stats(text: str | None, phonemes: str | None, duration_s: float) -> dict[str, Any]:
    """Speaking-rate proxies: words/min from normalised text, phonemes/s from the G2P string."""
    out: dict[str, Any] = {"n_words": None, "n_phonemes": None, "words_per_min": None, "phonemes_per_sec": None}
    if duration_s and duration_s > 0:
        if text is not None:
            words = normalize_text(text).split()
            out["n_words"] = len(words)
            out["words_per_min"] = round(60.0 * len(words) / duration_s, 2)
        if phonemes is not None:
            nph = sum(1 for c in phonemes if not c.isspace())
            out["n_phonemes"] = int(nph)
            out["phonemes_per_sec"] = round(nph / duration_s, 2)
    return out


def _hann_periodic(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def _stft_power_reflect(y: np.ndarray, n_fft: int, hop: int, window: np.ndarray) -> np.ndarray:
    """Power STFT matching torch.stft(center=True, pad_mode='reflect', hann periodic).

    Returns [n_frames, n_fft//2 + 1].
    """
    y = np.asarray(y, dtype=np.float64)
    pad = n_fft // 2
    if y.size <= pad:
        y = np.pad(y, (0, pad + 1 - y.size))
    yp = np.pad(y, (pad, pad), mode="reflect")
    n_frames = 1 + (yp.size - n_fft) // hop
    idx = np.arange(n_frames)[:, None] * hop + np.arange(n_fft)[None, :]
    frames = yp[idx] * window[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    return (spec.real ** 2 + spec.imag ** 2).astype(np.float64)


def hnr_diagnostic(
    x: np.ndarray,
    sr: int = SR,
    f0_curve: dict[str, Any] | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    steady_min_f0: float = 100.0,
    f0_margin: int = 2,
    band_edges_khz: Sequence[tuple[int, int]] = ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)),
    target_bands_khz: Sequence[tuple[int, int]] = ((2, 3), (3, 4)),
    harmonic_tol: float = 0.15,
) -> dict[str, Any]:
    """Harmonic-to-noise energy ratio (dB) in 1 kHz bands on steady voiced frames.

    Implements the same definition as upstream ``train_vhead.py::harm_loss``:
    a bin is harmonic when |freq/F0 - round(freq/F0)| < 0.15 and inter-harmonic
    when |frac - 0.5| < 0.15; a frame is steady voiced when F0 > 100 Hz at the
    frame and its two neighbours on either side (80 fps F0 track).
    """
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    if f0_curve is None:
        f0_curve = estimate_f0_curve(x, sr, hop_length=300)
    f0 = np.asarray(f0_curve["f0"], dtype=np.float64)
    f0_hop = int(f0_curve["hop_length"])
    sr = int(sr)
    if f0.size == 0:
        return {"hnr_n_steady_voiced_frames": 0, "hnr_steady_voiced_frac": 0.0,
                "hnr_2_4khz_db": float("nan"), "hnr_1_9khz_db": float("nan")}
    f0z = np.nan_to_num(f0, nan=0.0)
    power = _stft_power_reflect(y, n_fft, hop_length, _hann_periodic(n_fft))
    n_frames = power.shape[0]
    idx = np.minimum((np.arange(n_frames) * hop_length) // f0_hop, f0z.size - 1)
    lo = np.maximum(idx - f0_margin, 0)
    hi = np.minimum(idx + f0_margin, f0z.size - 1)
    f_here = f0z[idx]
    steady = np.minimum(np.minimum(f0z[lo], f_here), f0z[hi]) > steady_min_f0
    if not steady.any():
        return {"hnr_n_steady_voiced_frames": 0, "hnr_steady_voiced_frac": 0.0,
                "hnr_2_4khz_db": float("nan"), "hnr_1_9khz_db": float("nan"),
                "hnr_bands_db": {}}
    f_steady = f_here[steady].clip(min=60.0)
    P = power[steady]
    freqs = np.arange(n_fft // 2 + 1, dtype=np.float64) * sr / n_fft
    ratio = freqs[None, :] / f_steady[:, None]
    frac = np.abs(ratio - np.round(ratio))
    mh = (frac < harmonic_tol).astype(np.float64)
    mi = (np.abs(frac - 0.5) < harmonic_tol).astype(np.float64)
    band_vals: dict[str, float] = {}
    per_frame_bands = []
    for lo_k, hi_k in band_edges_khz:
        mask = ((freqs >= lo_k * 1000.0) & (freqs < hi_k * 1000.0)).astype(np.float64)
        eh = (P * mh) @ mask
        eb = (P * mi) @ mask
        ratio_db = 10.0 * np.log10((eh + 1e-10) / (eb + 1e-10))
        band_vals[f"{lo_k}-{hi_k}khz"] = float(ratio_db.mean())
        per_frame_bands.append(ratio_db)
    per_frame = np.stack(per_frame_bands, axis=1)  # [n_steady, n_bands]
    band_names = [f"{lo_k}-{hi_k}khz" for lo_k, hi_k in band_edges_khz]
    target_idx = [band_names.index(f"{lo_k}-{hi_k}khz") for lo_k, hi_k in target_bands_khz]
    out = {
        "hnr_method": "upstream harm_loss: harmonic(frac<0.15) vs inter-harmonic(|frac-0.5|<0.15) energy, steady voiced F0>100Hz",
        "hnr_n_steady_voiced_frames": int(steady.sum()),
        "hnr_steady_voiced_frac": float(steady.mean()),
        "hnr_bands_db": {k: round(v, 3) for k, v in band_vals.items()},
        "hnr_1_9khz_db": float(per_frame.mean()),
        "hnr_2_3khz_db": float(per_frame[:, band_names.index("2-3khz")].mean()),
        "hnr_3_4khz_db": float(per_frame[:, band_names.index("3-4khz")].mean()),
        "hnr_2_4khz_db": float(per_frame[:, target_idx].mean()),
        "hnr_steady_f0_mean_hz": float(f_steady.mean()),
    }
    return out


def acoustic_summary(
    x: np.ndarray,
    sr: int = SR,
    text: str | None = None,
    phonemes: str | None = None,
    compute_hnr: bool = True,
) -> dict[str, Any]:
    """All per-utterance acoustic diagnostics in one dict (flat keys)."""
    ys = waveform_stats(x, sr)
    curve = estimate_f0_curve(x, sr)
    fs = summarize_f0(curve)
    es = energy_stats(x, sr)
    rs = rate_stats(text, phonemes, ys["duration_s"])
    out: dict[str, Any] = {**ys, **fs, **es, **rs}
    if compute_hnr:
        out.update(hnr_diagnostic(x, sr, f0_curve=curve))
    else:
        out.update({"hnr_2_4khz_db": float("nan"), "hnr_1_9khz_db": float("nan"),
                    "hnr_n_steady_voiced_frames": 0, "hnr_steady_voiced_frac": 0.0})
    return out


# ---------------------------------------------------------------------------
# Log-mel front-end and DTW (matches upstream training/scripts/common.py)
# ---------------------------------------------------------------------------


def _hz_to_mel_htk(f: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz_htk(m: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sr: int, n_fft: int, n_mels: int = 80, fmin: float = 0.0, fmax: float | None = None
) -> np.ndarray:
    """HTK-scale triangular mel filterbank, no area normalisation (torchaudio default)."""
    if fmax is None:
        fmax = sr / 2.0
    m_min, m_max = _hz_to_mel_htk(fmin), _hz_to_mel_htk(fmax)
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = _mel_to_hz_htk(m_pts)
    freqs = np.arange(n_fft // 2 + 1, dtype=np.float64) * sr / n_fft
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for i in range(n_mels):
        lo, ce, hi = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (freqs - lo) / max(ce - lo, 1e-9)
        down = (hi - freqs) / max(hi - ce, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


def logmel(
    x: np.ndarray,
    sr: int = SR,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
    normalize_rms: bool = True,
    eps: float = 1e-5,
) -> np.ndarray:
    """Log-mel spectrogram [n_mels, T] matching upstream ``common.logmel``."""
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    if normalize_rms:
        y = rms_norm(y)
    power = _stft_power_reflect(y, n_fft, hop_length, _hann_periodic(n_fft))  # [T, F]
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax)  # [n_mels, F]
    mel = power @ fb.T  # [T, n_mels]
    return np.log(np.maximum(mel, eps).T)  # [n_mels, T]


def dtw_logmel_l1(mel_a: np.ndarray, mel_b: np.ndarray) -> float:
    """Mean L1 frame cost along the DTW path between two [n_mels, T] log-mels.

    Replicates upstream ``common.py::dtw_l1``: cost C[i, j] = mean_m |a[m,i]-b[m,j]|,
    steps (i-1,j-1), (i-1,j), (i,j-1), value D[n,m] / number of backtrack steps
    (stopping when either index reaches 0). The DP row recurrence is vectorised:
    D[i,j] = C[i,j] + min(D[i-1,j], D[i-1,j-1], D[i,j-1]).
    """
    a = np.asarray(mel_a, dtype=np.float64)
    b = np.asarray(mel_b, dtype=np.float64)
    n, m = a.shape[1], b.shape[1]
    if n == 0 or m == 0:
        return float("nan")
    C = np.zeros((n, m), dtype=np.float64)
    for k in range(a.shape[0]):
        C += np.abs(a[k][:, None] - b[k][None, :])
    C /= max(a.shape[0], 1)
    INF = np.inf
    Dprev = np.full(m + 1, INF, dtype=np.float64)
    Dprev[0] = 0.0
    D = np.full((n + 1, m + 1), INF, dtype=np.float64)
    D[0, :] = Dprev
    for i in range(1, n + 1):
        c = C[i - 1]
        P = np.cumsum(c)
        e = np.minimum(Dprev[1:], Dprev[:-1])
        v = e - np.concatenate(([0.0], P[:-1]))
        row = P + np.minimum.accumulate(v)
        D[i, 1:] = row
        Dprev = D[i]
    # backtrack exactly like upstream (diag, up, left tie order)
    i, j, path = n, m, 0
    while i > 0 and j > 0:
        path += 1
        a0, a1, a2 = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
        if a0 <= a1 and a0 <= a2:
            i, j = i - 1, j - 1
        elif a1 <= a2:
            i -= 1
        else:
            j -= 1
    return float(D[n, m] / max(path, 1))


def compare_logmel(x: np.ndarray, ref: np.ndarray, sr: int = SR, normalize_rms: bool = True) -> dict[str, float]:
    """Raw log-mel L1, DTW log-mel L1 and duration delta (ms) of x against ref."""
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    o = np.asarray(x, dtype=np.float64).reshape(-1)
    if normalize_rms:
        r, o = rms_norm(r), rms_norm(o)
    k = min(r.size, o.size)
    lr = logmel(r, sr=sr, normalize_rms=False)
    lo = logmel(o, sr=sr, normalize_rms=False)
    common = k // 256 + 1
    raw = float(np.mean(np.abs(lr[:, :common] - lo[:, :common]))) if common > 0 else float("nan")
    dtw = dtw_logmel_l1(lr, lo)
    dur_delta_ms = abs(o.size - r.size) / (sr / 1000.0)
    return {"raw_logmel_l1": raw, "dtw_logmel_l1": dtw, "abs_duration_delta_ms": float(dur_delta_ms)}


# ---------------------------------------------------------------------------
# Speaker similarity: cosine, separation, EER, calibration
# ---------------------------------------------------------------------------


def l2_normalize(v: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"embedding size mismatch {a.size} vs {b.size}")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def mean_embedding(embs: Sequence[np.ndarray]) -> np.ndarray:
    """L2-normalised mean of embeddings (the centroid protocol used for anchors)."""
    E = np.stack([l2_normalize(e) for e in embs], axis=0)
    return l2_normalize(E.mean(axis=0))


def cosine_matrix(A: Sequence[np.ndarray], B: Sequence[np.ndarray]) -> np.ndarray:
    """Pairwise cosine matrix between two lists of embeddings."""
    a = l2_normalize(np.stack([np.asarray(x, dtype=np.float64).reshape(-1) for x in A], axis=0))
    b = l2_normalize(np.stack([np.asarray(x, dtype=np.float64).reshape(-1) for x in B], axis=0))
    return a @ b.T


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) with ties handled, equivalent to scipy.stats.rankdata."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = x.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def roc_auc(same_scores: Sequence[float], diff_scores: Sequence[float]) -> float:
    """ROC-AUC for same-speaker (positive, higher score) vs different-speaker pairs."""
    same = np.asarray(same_scores, dtype=np.float64).ravel()
    diff = np.asarray(diff_scores, dtype=np.float64).ravel()
    if same.size == 0 or diff.size == 0:
        return float("nan")
    both = np.concatenate([same, diff])
    try:
        from scipy.stats import rankdata as _scipy_rankdata

        ranks = _scipy_rankdata(both, method="average")
    except Exception:
        ranks = _rankdata_average(both)
    n1, n0 = same.size, diff.size
    auc = (ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return float(auc)


def roc_curve_same_diff(same_scores: Sequence[float], diff_scores: Sequence[float]) -> dict[str, np.ndarray]:
    """ROC curve with 'same' as positive class and score >= threshold as positive."""
    same = np.sort(np.asarray(same_scores, dtype=np.float64).ravel())
    diff = np.sort(np.asarray(diff_scores, dtype=np.float64).ravel())
    if same.size == 0 or diff.size == 0:
        return {"threshold": np.array([]), "fpr": np.array([]), "tpr": np.array([])}
    thresholds = np.unique(np.concatenate([same, diff]))[::-1]
    tp = same.size - np.searchsorted(same, thresholds, side="left")
    fp = diff.size - np.searchsorted(diff, thresholds, side="left")
    tpr = np.concatenate(([0.0], tp / same.size, [1.0]))
    fpr = np.concatenate(([0.0], fp / diff.size, [1.0]))
    thr = np.concatenate(([np.inf], thresholds, [-np.inf]))
    return {"threshold": thr, "fpr": fpr, "tpr": tpr}


def eer(same_scores: Sequence[float], diff_scores: Sequence[float]) -> dict[str, float]:
    """Equal error rate (FPR = FNR), interpolated between ROC operating points."""
    same = np.asarray(same_scores, dtype=np.float64).ravel()
    diff = np.asarray(diff_scores, dtype=np.float64).ravel()
    if same.size == 0 or diff.size == 0:
        return {"eer": float("nan"), "eer_threshold": float("nan"), "eer_fpr": float("nan"),
                "eer_fnr": float("nan"), "roc_auc": float("nan"),
                "tpr_at_fpr_1pct": float("nan")}
    curve = roc_curve_same_diff(same, diff)
    fpr, tpr, thr = curve["fpr"], curve["tpr"], curve["threshold"]
    fnr = 1.0 - tpr
    d = fpr - fnr
    idx = int(np.argmax(d >= 0.0))
    if idx == 0:
        e, th, f_at, fn_at = 0.0, float(thr[0]), 0.0, 1.0
    else:
        d0, d1 = d[idx - 1], d[idx]
        w = 0.0 if d1 == d0 else (0.0 - d0) / (d1 - d0)
        w = float(np.clip(w, 0.0, 1.0))
        e = float(fpr[idx - 1] + w * (fpr[idx] - fpr[idx - 1]))
        if w <= 0.0:
            th = float(thr[idx - 1])
        elif w >= 1.0:
            th = float(thr[idx])
        elif not np.isfinite(thr[idx - 1]):
            th = float(thr[idx])
        elif not np.isfinite(thr[idx]):
            th = float(thr[idx - 1])
        else:
            th = float(thr[idx - 1] + w * (thr[idx] - thr[idx - 1]))
        f_at, fn_at = e, e
    # TPR at FPR <= 1% (highest TPR where fpr <= 0.01)
    mask = fpr <= 0.01 + 1e-12
    tpr1 = float(tpr[mask].max()) if mask.any() else float("nan")
    return {
        "eer": e, "eer_threshold": th, "eer_fpr": f_at, "eer_fnr": fn_at,
        "roc_auc": roc_auc(same, diff), "tpr_at_fpr_1pct": tpr1,
    }


def _sigmoid(z: np.ndarray | float) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_platt(same_scores: Sequence[float], diff_scores: Sequence[float], l2: float = 1e-6) -> dict[str, float]:
    """Fit Platt scaling P(same | cosine) = sigmoid(a * cosine + b) on anchor pairs.

    Returns a, b, the cosine at p=0.5, Brier score and log-loss on the fitting
    pairs, and a check of the calibration (mean predicted probability for same
    and different pairs).
    """
    same = np.asarray(same_scores, dtype=np.float64).ravel()
    diff = np.asarray(diff_scores, dtype=np.float64).ravel()
    if same.size == 0 or diff.size == 0:
        return {"a": float("nan"), "b": float("nan"), "threshold_cos_at_p0.5": float("nan"),
                "brier": float("nan"), "log_loss": float("nan"),
                "mean_pred_same": float("nan"), "mean_pred_diff": float("nan"), "n_same": 0, "n_diff": 0}
    x = np.concatenate([same, diff])
    y = np.concatenate([np.ones(same.size), np.zeros(diff.size)])

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(theta[0]), float(theta[1])
        z = a * x + b
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + l2 * (a * a + b * b))
        p = _sigmoid(z)
        ga = float(np.mean((p - y) * x) + 2 * l2 * a)
        gb = float(np.mean(p - y) + 2 * l2 * b)
        return loss, np.array([ga, gb], dtype=np.float64)

    try:
        from scipy.optimize import minimize

        res = minimize(objective, np.array([10.0, -5.0]), jac=True, method="L-BFGS-B")
        a, b = float(res.x[0]), float(res.x[1])
    except Exception:  # pragma: no cover - scipy is a hard dependency in practice
        a, b = 10.0, -5.0
    p = _sigmoid(a * x + b)
    eps = 1e-12
    brier = float(np.mean((p - y) ** 2))
    log_loss = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
    return {
        "a": a, "b": b,
        "threshold_cos_at_p0.5": float(-b / a) if a != 0 else float("nan"),
        "brier": brier, "log_loss": log_loss,
        "mean_pred_same": float(p[y == 1].mean()), "mean_pred_diff": float(p[y == 0].mean()),
        "n_same": int(same.size), "n_diff": int(diff.size),
    }


def apply_platt(scores: Sequence[float] | np.ndarray, platt: dict[str, float]) -> np.ndarray:
    """Map raw cosine scores to calibrated same-speaker probabilities."""
    s = np.asarray(scores, dtype=np.float64)
    return _sigmoid(platt["a"] * s + platt["b"])


def normalized_similarity(raw: float, anchor: dict[str, Any]) -> float:
    """Map a raw cosine onto the anchor scale: 0 = cross-voice mean, 1 = same-voice mean."""
    same_mean = float(anchor["same_mean"])
    diff_mean = float(anchor["diff_mean"])
    denom = same_mean - diff_mean
    if not np.isfinite(denom) or abs(denom) < 1e-9:
        return float("nan")
    return float((raw - diff_mean) / denom)


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals and paired comparisons
# ---------------------------------------------------------------------------


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> dict[str, Any]:
    """Percentile bootstrap CI for a statistic of independent utterance values."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95": [float("nan"), float("nan")],
                "n": 0, "n_boot": int(n_boot), "seed": int(seed)}
    rng = _rng(seed)
    boots = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        boots[b] = stat(v[rng.integers(0, v.size, v.size)])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
        "p05": float(np.percentile(v, 5)),
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "ci95": [float(lo), float(hi)],
        "n": int(v.size),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def bootstrap_delta_ci(
    a_values: Sequence[float],
    b_values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap CI for mean(a - b): resamples utterance indices jointly."""
    a = np.asarray(a_values, dtype=np.float64).ravel()
    b = np.asarray(b_values, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError(f"paired arrays must have equal length ({a.size} vs {b.size})")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size == 0:
        return {"delta_mean": float("nan"), "ci95": [float("nan"), float("nan")], "p_two_sided": float("nan"), "n": 0}
    d = a - b
    rng = _rng(seed)
    boots = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        idx = rng.integers(0, d.size, d.size)
        boots[i] = float(d[idx].mean())
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0)))
    p = float(min(1.0, p))
    return {
        "delta_mean": float(d.mean()),
        "delta_std": float(d.std(ddof=1)) if d.size > 1 else 0.0,
        "ci95": [float(lo), float(hi)],
        "p_two_sided": p,
        "wins_a": int((d > 0).sum()), "ties": int((d == 0).sum()), "wins_b": int((d < 0).sum()),
        "n": int(d.size), "n_boot": int(n_boot), "seed": int(seed),
        "a_mean": float(a.mean()), "b_mean": float(b.mean()),
    }


def anchor_summary(
    same_scores: Sequence[float],
    diff_scores: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Full anchor summary: distributions, gap, separation and Platt calibration."""
    same = np.asarray(same_scores, dtype=np.float64).ravel()
    diff = np.asarray(diff_scores, dtype=np.float64).ravel()
    same = same[np.isfinite(same)]
    diff = diff[np.isfinite(diff)]
    if same.size == 0 or diff.size == 0:
        return {"same_mean": float("nan"), "diff_mean": float("nan"), "gap_raw": float("nan"),
                "n_same": int(same.size), "n_diff": int(diff.size)}
    rng = _rng(seed)
    gap_boots = np.empty(int(n_boot)); auc_boots = np.empty(int(n_boot)); eer_boots = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        s = same[rng.integers(0, same.size, same.size)]
        d = diff[rng.integers(0, diff.size, diff.size)]
        gap_boots[b] = s.mean() - d.mean()
        auc_boots[b] = roc_auc(s, d)
        eer_boots[b] = eer(s, d)["eer"]
    gap_lo, gap_hi = np.percentile(gap_boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    auc_lo, auc_hi = np.percentile(auc_boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    eer_lo, eer_hi = np.percentile(eer_boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    sep = eer(same, diff)
    plat = fit_platt(same, diff)
    return {
        "n_same": int(same.size),
        "n_diff": int(diff.size),
        "same_mean": float(same.mean()),
        "same_std": float(same.std(ddof=1)) if same.size > 1 else 0.0,
        "same_p05": float(np.percentile(same, 5)),
        "same_p50": float(np.median(same)),
        "same_p95": float(np.percentile(same, 95)),
        "diff_mean": float(diff.mean()),
        "diff_std": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
        "diff_p05": float(np.percentile(diff, 5)),
        "diff_p50": float(np.median(diff)),
        "diff_p95": float(np.percentile(diff, 95)),
        "gap_raw": float(same.mean() - diff.mean()),
        "gap_ci95": [float(gap_lo), float(gap_hi)],
        "gap_seed": int(seed),
        "separation": {
            "roc_auc": sep["roc_auc"],
            "roc_auc_ci95": [float(auc_lo), float(auc_hi)],
            "eer": sep["eer"],
            "eer_ci95": [float(eer_lo), float(eer_hi)],
            "eer_threshold_cos": sep["eer_threshold"],
            "tpr_at_fpr_1pct": sep["tpr_at_fpr_1pct"],
        },
        "platt": plat,
    }


# ---------------------------------------------------------------------------
# WER / CER and bootstrap over utterances
# ---------------------------------------------------------------------------

_ASCII_NONALNUM = re.compile(r"[^a-z0-9 ]+")


def normalize_text(s: str | None) -> str:
    """ASR text normalisation matching upstream ``wer.py``/``onnx_eval.py``.

    Lowercase, replace every character outside [a-z0-9 ] with a space, collapse
    whitespace. Apostrophes are dropped (so "don't" -> "don t"), matching the
    upstream published WER/CER numbers.
    """
    if s is None:
        return ""
    return " ".join(_ASCII_NONALNUM.sub(" ", str(s).lower()).split())


def _levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Plain Levenshtein distance between two sequences."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def per_utterance_edits(refs: Sequence[str], hyps: Sequence[str], normalize: bool = True) -> dict[str, np.ndarray]:
    """Per-utterance word/char edit counts and reference lengths (after normalisation)."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs/hyps length mismatch: {len(refs)} vs {len(hyps)}")
    R = [normalize_text(r) if normalize else str(r) for r in refs]
    H = [normalize_text(h) if normalize else str(h) for h in hyps]
    word_edits = np.zeros(len(R), dtype=np.float64)
    word_ref = np.zeros(len(R), dtype=np.float64)
    char_edits = np.zeros(len(R), dtype=np.float64)
    char_ref = np.zeros(len(R), dtype=np.float64)
    for i, (r, h) in enumerate(zip(R, H)):
        rw, hw = r.split(), h.split()
        word_edits[i] = _levenshtein(rw, hw)
        word_ref[i] = len(rw)
        char_edits[i] = _levenshtein(r, h)
        char_ref[i] = len(r)
    return {"word_edits": word_edits, "word_ref": word_ref, "char_edits": char_edits, "char_ref": char_ref}


def wer_cer(refs: Sequence[str], hyps: Sequence[str], normalize: bool = True) -> dict[str, Any]:
    """Corpus WER and CER. Uses jiwer when importable, with an identical fallback."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs/hyps length mismatch: {len(refs)} vs {len(hyps)}")
    point: dict[str, Any] = {"n_utterances": len(refs)}
    if normalize:
        R = [normalize_text(r) for r in refs]
        H = [normalize_text(h) for h in hyps]
    else:
        R, H = list(refs), list(hyps)
    used = "fallback-levenshtein"
    try:
        import jiwer  # type: ignore

        wer = float(jiwer.wer(R, H))
        cer = float(jiwer.cer(R, H))
        used = f"jiwer:{getattr(jiwer, '__version__', 'unknown')}"
    except Exception:
        w = per_utterance_edits(R, H, normalize=False)
        wer = float(w["word_edits"].sum() / max(w["word_ref"].sum(), 1.0))
        cer = float(w["char_edits"].sum() / max(w["char_ref"].sum(), 1.0))
    point.update({"wer": wer, "cer": cer, "backend": used, "normalization": "lowercase; [^a-z0-9 ] -> space; collapse ws"})
    return point


def bootstrap_wer_ci(
    refs: Sequence[str],
    hyps: Sequence[str],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    normalize: bool = True,
) -> dict[str, Any]:
    """Percentile bootstrap CI for corpus WER/CER by resampling utterances."""
    w = per_utterance_edits(refs, hyps, normalize=normalize)
    n = w["word_ref"].size
    if n == 0:
        return {"wer": float("nan"), "wer_ci95": [float("nan"), float("nan")],
                "cer": float("nan"), "cer_ci95": [float("nan"), float("nan")], "n": 0}
    wer = float(w["word_edits"].sum() / max(w["word_ref"].sum(), 1.0))
    cer = float(w["char_edits"].sum() / max(w["char_ref"].sum(), 1.0))
    rng = _rng(seed)
    bw = np.empty(int(n_boot)); bc = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        bw[b] = w["word_edits"][idx].sum() / max(w["word_ref"][idx].sum(), 1.0)
        bc[b] = w["char_edits"][idx].sum() / max(w["char_ref"][idx].sum(), 1.0)
    wlo, whi = np.percentile(bw, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    clo, chi = np.percentile(bc, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "wer": wer, "wer_ci95": [float(wlo), float(whi)],
        "cer": cer, "cer_ci95": [float(clo), float(chi)],
        "n": int(n), "n_boot": int(n_boot), "seed": int(seed),
    }


def paired_bootstrap_wer(
    refs: Sequence[str],
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    normalize: bool = True,
) -> dict[str, Any]:
    """Paired bootstrap of WER(a) - WER(b) by resampling the same utterances."""
    wa = per_utterance_edits(refs, hyps_a, normalize=normalize)
    wb = per_utterance_edits(refs, hyps_b, normalize=normalize)
    n = wa["word_ref"].size
    if n == 0:
        return {"wer_a": float("nan"), "wer_b": float("nan"), "delta": float("nan"),
                "delta_ci95": [float("nan"), float("nan")], "p_two_sided": float("nan"), "n": 0}
    wer_a = float(wa["word_edits"].sum() / max(wa["word_ref"].sum(), 1.0))
    wer_b = float(wb["word_edits"].sum() / max(wb["word_ref"].sum(), 1.0))
    rng = _rng(seed)
    boots = np.empty(int(n_boot))
    for i in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        denom = max(wa["word_ref"][idx].sum(), 1.0)
        boots[i] = wa["word_edits"][idx].sum() / denom - wb["word_edits"][idx].sum() / denom
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0)))
    da = wa["word_edits"] - wb["word_edits"]
    return {
        "wer_a": wer_a, "wer_b": wer_b, "delta": wer_a - wer_b,
        "delta_ci95": [float(lo), float(hi)], "p_two_sided": float(min(1.0, p)),
        "utterances_a_better": int((da < 0).sum()), "utterances_b_better": int((da > 0).sum()),
        "ties": int((da == 0).sum()), "n": int(n), "n_boot": int(n_boot), "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# Lazy speaker encoders
# ---------------------------------------------------------------------------


def _to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    return resample_audio(np.asarray(x, dtype=np.float32), int(sr), SPK_SR)


class EcapaEncoder:
    """SpeechBrain ECAPA-TDNN speaker encoder (``speechbrain/spkrec-ecapa-voxceleb``).

    Apache-2.0. Trained on VoxCeleb1/2; raw cosine similarities are therefore
    encoder-specific and must be read against anchor pairs from the same encoder.
    """

    name = "ecapa"
    model_id = "speechbrain/spkrec-ecapa-voxceleb"
    license = "Apache-2.0 (trained on VoxCeleb1+2; evaluation-only, do not ship)"

    def __init__(self, device: str = "cuda", savedir: str | Path = "/data/runs/baseline_eval/cache/ecapa"):
        import torch

        from speechbrain.inference.speaker import EncoderClassifier

        self.torch = torch
        self.device = device
        Path(savedir).mkdir(parents=True, exist_ok=True)
        self.model = EncoderClassifier.from_hparams(
            source=self.model_id, savedir=str(savedir), run_opts={"device": device}
        )
        self.model.eval()

    def embed_arrays(self, waveforms: Sequence[np.ndarray], sr: int = SR, batch_size: int = 8) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(waveforms), batch_size):
                batch = waveforms[i:i + batch_size]
                xs = []
                for w in batch:
                    x = _to_16k(np.asarray(w), sr)
                    if x.size < 800:  # ECAPA needs a little context
                        x = np.pad(x, (0, 800 - x.size))
                    xs.append(torch.from_numpy(x))
                if len(xs) == 1:
                    e = self.model.encode_batch(xs[0][None]).squeeze().detach().cpu().numpy()
                    out.append(e)
                else:
                    for x in xs:
                        e = self.model.encode_batch(x[None]).squeeze().detach().cpu().numpy()
                        out.append(e)
        E = np.stack(out, axis=0)
        return l2_normalize(E)

    def embed_files(self, paths: Sequence[str | Path], batch_size: int = 8) -> np.ndarray:
        wavs = []
        for p in paths:
            x, sr = read_audio(p)
            wavs.append((x, sr))
        return self.embed_arrays([w for w, _ in wavs], sr=wavs[0][1] if wavs else SR, batch_size=batch_size)


class WavlmXVectorEncoder:
    """WavLM-Base-Plus X-Vector speaker encoder (``microsoft/wavlm-base-plus-sv``).

    MIT-licensed WavLM backbone, fine-tuned on VoxCeleb1 with an x-vector head.
    Different architecture/pretraining from ECAPA, same VoxCeleb domain; used
    only to check how encoder-dependent the speaker-similarity conclusions are.
    No input normalisation (preprocessor ``do_normalize=false``).
    """

    name = "wavlm"
    model_id = "microsoft/wavlm-base-plus-sv"
    license = "WavLM code MIT; model weights CC BY-SA 3.0 (UniSpeech); VoxCeleb1 fine-tune; evaluation-only, do not ship"

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import WavLMForXVector

        self.torch = torch
        self.device = device
        self.model = WavLMForXVector.from_pretrained(self.model_id).to(device).eval()

    def embed_arrays(self, waveforms: Sequence[np.ndarray], sr: int = SR, batch_size: int = 1) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for w in waveforms:
                x = _to_16k(np.asarray(w), sr)
                if x.size < 400:
                    x = np.pad(x, (0, 400 - x.size))
                t = torch.from_numpy(x.astype(np.float32))[None].to(self.device)
                mask = torch.ones_like(t, dtype=torch.long)
                emb = self.model(input_values=t, attention_mask=mask).embeddings
                out.append(emb.squeeze(0).detach().cpu().numpy())
        return l2_normalize(np.stack(out, axis=0))

    def embed_files(self, paths: Sequence[str | Path], batch_size: int = 1) -> np.ndarray:
        wavs = []
        for p in paths:
            x, sr = read_audio(p)
            wavs.append((x, sr))
        return self.embed_arrays([w for w, _ in wavs], sr=wavs[0][1] if wavs else SR, batch_size=batch_size)


class ResnetXVectorsEncoder:
    """Optional SpeechBrain fallback second encoder (``speechbrain/spkrec-resnet-voxceleb``)."""

    name = "resnet"
    model_id = "speechbrain/spkrec-resnet-voxceleb"
    license = "Apache-2.0"

    def __init__(self, device: str = "cuda", savedir: str | Path = "/data/runs/baseline_eval/cache/resnet"):
        import torch

        from speechbrain.inference.speaker import EncoderClassifier

        self.torch = torch
        self.device = device
        Path(savedir).mkdir(parents=True, exist_ok=True)
        self.model = EncoderClassifier.from_hparams(
            source=self.model_id, savedir=str(savedir), run_opts={"device": device}
        )
        self.model.eval()

    def embed_arrays(self, waveforms: Sequence[np.ndarray], sr: int = SR, batch_size: int = 1) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for w in waveforms:
                x = _to_16k(np.asarray(w), sr)
                if x.size < 800:
                    x = np.pad(x, (0, 800 - x.size))
                t = torch.from_numpy(x)[None].to(self.device)
                e = self.model.encode_batch(t).squeeze().detach().cpu().numpy()
                out.append(e)
        return l2_normalize(np.stack(out, axis=0))

    def embed_files(self, paths: Sequence[str | Path], batch_size: int = 1) -> np.ndarray:
        wavs = []
        for p in paths:
            x, sr = read_audio(p)
            wavs.append((x, sr))
        return self.embed_arrays([w for w, _ in wavs], sr=wavs[0][1] if wavs else SR)


def make_speaker_encoder(name: str, device: str = "cuda"):
    key = name.lower()
    if key in ("ecapa", "speechbrain-ecapa"):
        return EcapaEncoder(device=device)
    if key in ("wavlm", "wavlm-base-plus-sv", "wavlm-xvector"):
        return WavlmXVectorEncoder(device=device)
    if key in ("resnet", "speechbrain-resnet"):
        return ResnetXVectorsEncoder(device=device)
    raise ValueError(f"unknown speaker encoder {name!r}")


# ---------------------------------------------------------------------------
# Lazy UTMOS wrappers
# ---------------------------------------------------------------------------


class UTMOS22StrongScorer:
    """UTMOS22 strong learner via ``tarepan/SpeechMOS:v1.2.0`` (MIT weights).

    This is the predictor used by the upstream Paradee release scripts
    (``training/scripts/utmos.py``); it resamples from the supplied sr to
    16 kHz internally. Scores are 1-5 predicted naturalness.
    """

    name = "utmos22_strong"
    model_id = "tarepan/SpeechMOS:v1.2.0::utmos22_strong"
    license = "MIT (weights derived from sarulab-speech/UTMOS22); evaluation-only"

    def __init__(self, device: str = "cuda"):
        import torch

        self.torch = torch
        self.device = device
        self.model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().to(device)

    def score_arrays(self, waveforms: Sequence[np.ndarray], sr: int = SR) -> list[float]:
        torch = self.torch
        out = []
        with torch.no_grad():
            for w in waveforms:
                x = np.asarray(w, dtype=np.float32).reshape(-1)
                t = torch.from_numpy(x)[None].to(self.device)
                out.append(float(self.model(t, int(sr)).item()))
        return out

    def score_files(self, paths: Sequence[str | Path]) -> list[float]:
        wavs = []
        for p in paths:
            x, sr = read_audio(p)
            wavs.append((x, sr))
        if not wavs:
            return []
        assert len({sr for _, sr in wavs}) == 1, "mixed sample rates in one UTMOS batch; call per group"
        return self.score_arrays([w for w, _ in wavs], sr=wavs[0][1])


class UTMOSv2Scorer:
    """UTMOSv2 (``sarulab-speech/UTMOSv2``, MIT) using the released fusion_stage3 fold-0 weights.

    UTMOSv2 predicts naturalness (1-5) from a random 3 s crop of the clip plus
    multi-resolution mel crops. We average ``num_repetitions`` (default 5, the
    released inference setting) random crops and seed NumPy before the call so
    the reported per-clip score is reproducible for a fixed seed. Silence
    stripping is disabled (``remove_silent_section=False``) to match the paper
    / VoiceMOS setup.
    """

    name = "utmosv2"
    model_id = "sarulab-speech/UTMOSv2::fusion_stage3::fold0_s42"
    license = "MIT; evaluation-only"

    def __init__(
        self,
        device: str = "cuda",
        cache_dir: str | Path = "/data/runs/baseline_eval/cache/utmosv2",
        config: str = "fusion_stage3",
        fold: int = 0,
        seed: int = 42,
    ):
        import os

        os.environ.setdefault("UTMOSV2_CHACHE", str(cache_dir))
        from pathlib import Path as _P

        cache = _P(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        import torch

        import utmosv2

        self.torch = torch
        self.device = device
        self.config = config
        self.fold = fold
        self.seed = seed
        # Download the released fold checkpoint through huggingface_hub instead of
        # utmosv2's wget helper, so it lands in the cached HF/volume dir.
        ckpt = cache / "models" / config / f"fold{fold}_s{seed}_best_model.pth"
        if not ckpt.exists():
            from huggingface_hub import hf_hub_download

            ckpt.parent.mkdir(parents=True, exist_ok=True)
            p = hf_hub_download(
                repo_id="sarulab-speech/UTMOSv2",
                filename=f"fold{fold}_s{seed}_best_model.pth",
                local_dir=str(ckpt.parent),
            )
            ckpt = _P(p)
        self.checkpoint_path = str(ckpt)
        self.model = utmosv2.create_model(
            pretrained=True, config=config, fold=fold, seed=seed, device=device, checkpoint_path=str(ckpt)
        )

    def score_arrays(
        self,
        waveforms: Sequence[np.ndarray],
        sr: int = SR,
        num_repetitions: int = 5,
        batch_size: int = 1,
        seed: int = 0,
        verbose: bool = False,
    ) -> list[float]:
        """Per-clip scoring path (small batches); each clip gets 3 s random crops over repetitions."""
        out: list[float] = []
        for i, w in enumerate(waveforms):
            np.random.seed(int(seed) + i)
            self.torch.manual_seed(int(seed) + i)
            x = np.asarray(w, dtype=np.float32).reshape(-1)
            if sr != SPK_SR:
                x = resample_audio(x, sr, SPK_SR)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = self.model.predict(
                    data=x.astype(np.float32),
                    sr=SPK_SR,
                    device=self.device,
                    batch_size=batch_size,
                    num_repetitions=int(num_repetitions),
                    remove_silent_section=False,
                    verbose=verbose,
                )
            out.append(float(np.asarray(pred).reshape(-1)[0]))
        return out

    def score_files(
        self,
        paths: Sequence[str | Path],
        num_repetitions: int = 5,
        batch_size: int = 8,
        num_workers: int = 4,
        seed: int = 0,
        verbose: bool = False,
        force_per_file: bool = False,
    ) -> list[float]:
        """Score WAV files. Large sets use UTMOSv2's batched ``input_dir`` path.

        UTMOSv2 selects random 3 s crops (SSL branch) and random 1.4 s multi-spec
        crops (with inner mixup) per sample; ``num_repetitions`` averages over
        independent draws. The batched path uses one DataLoader pass per
        repetition with ``batch_size`` and ``num_workers`` (preprocessing
        parallelised on CPU, model batched on GPU). NumPy is seeded before the
        call, so for a fixed batch_size/num_workers the per-file scores are
        reproducible.
        """
        paths = [Path(p) for p in paths]
        if not paths:
            return []
        if force_per_file or len(paths) < 4:
            wavs = [read_audio(p) for p in paths]
            assert len({sr for _, sr in wavs}) == 1
            return self.score_arrays([w for w, _ in wavs], sr=wavs[0][1],
                                     num_repetitions=num_repetitions, seed=seed, verbose=verbose)
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="utmosv2_in_"))
        try:
            link_names = []
            for i, p in enumerate(paths):
                name = f"{i:05d}.wav"
                os.symlink(str(p.resolve()), str(tmp / name))
                link_names.append(name)
            np.random.seed(int(seed))
            self.torch.manual_seed(int(seed))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                preds = self.model.predict(
                    input_dir=tmp,
                    device=self.device,
                    batch_size=int(batch_size),
                    num_workers=int(num_workers),
                    num_repetitions=int(num_repetitions),
                    remove_silent_section=False,
                    verbose=verbose,
                )
            by_name = {Path(d["file_path"]).name: float(d["predicted_mos"]) for d in preds}
            return [by_name[n] for n in link_names]
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Lazy Whisper (ASR) wrappers
# ---------------------------------------------------------------------------


def _nvidia_lib_dirs() -> list[str]:
    """Directories of pip-installed NVIDIA CUDA libraries (nvidia-*-cu12 wheels)."""
    import glob as _glob
    import site

    dirs: list[str] = []
    try:
        sps = list(site.getsitepackages())
    except Exception:
        sps = []
    try:
        sps.append(site.getusersitepackages())
    except Exception:
        pass
    for sp in sps:
        for p in sorted(_glob.glob(os.path.join(sp, "nvidia", "*", "lib"))):
            if os.path.isdir(p):
                dirs.append(p)
    return dirs


def _faster_whisper_worker(req_path: str, resp_path: str) -> int:
    """Subprocess entry point: transcribe WAV files with faster-whisper (isolated from torch's CUDA libs)."""
    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
    from math import gcd

    import soundfile as sf
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly

    model = WhisperModel(
        req["model_size"], device=req["device"], compute_type=req["compute_type"],
        download_root=req["download_root"],
    )
    texts = []
    for p in req["paths"]:
        # Decode with soundfile and hand faster-whisper a 16 kHz float32 array:
        # this bypasses faster-whisper's PyAV decode path (av API mismatch in the
        # pinned image) and keeps the audio path explicit.
        x, sr = sf.read(p, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = np.asarray(x, dtype=np.float32)
        if int(sr) != 16000:
            g = gcd(int(sr), 16000)
            x = resample_poly(x.astype(np.float64), 16000 // g, int(sr) // g).astype(np.float32)
        segments, _info = model.transcribe(
            x, language=req["language"], beam_size=int(req["beam_size"]), temperature=0.0,
            vad_filter=False, condition_on_previous_text=False, without_timestamps=True,
        )
        texts.append("".join(s.text for s in segments))
    Path(resp_path).write_text(json.dumps({"texts": texts}), encoding="utf-8")
    return 0


class FasterWhisperScorer:
    """Whisper WER/CER through faster-whisper (CTranslate2), same weights as OpenAI Whisper.

    CTranslate2 wheels are linked against CUDA 12 (libcublas.so.12 / libcudnn),
    while the base image's torch is built against CUDA 13. Running the model in a
    clean subprocess whose ``LD_LIBRARY_PATH`` points at the pip-installed
    ``nvidia-*-cu12`` libraries keeps the two CUDA runtimes from colliding.
    """

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        download_root: str | Path = "/data/runs/baseline_eval/cache/whisper",
        language: str = "en",
        beam_size: int = 5,
    ):
        Path(download_root).mkdir(parents=True, exist_ok=True)
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.download_root = str(download_root)
        self.language = language
        self.beam_size = beam_size
        self.backend = f"faster-whisper:{model_size}"

    def _run_paths(self, paths: Sequence[str]) -> list[str]:
        import subprocess
        import tempfile

        if not paths:
            return []
        tmp = Path(tempfile.mkdtemp(prefix="fw_"))
        req = tmp / "req.json"
        resp = tmp / "resp.json"
        req.write_text(json.dumps({
            "paths": [str(p) for p in paths], "model_size": self.model_size, "device": self.device,
            "compute_type": self.compute_type, "download_root": self.download_root,
            "language": self.language, "beam_size": self.beam_size,
        }), encoding="utf-8")
        env = os.environ.copy()
        dirs = _nvidia_lib_dirs()
        if dirs:
            old = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(dirs + ([old] if old else []))
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--faster-whisper-worker", str(req), str(resp)],
                env=env, capture_output=True, text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"faster-whisper worker failed rc={proc.returncode}; nvidia dirs={dirs}; "
                    f"stderr tail: {proc.stderr[-1500:]}"
                )
            return json.loads(resp.read_text(encoding="utf-8"))["texts"]
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

    def transcribe_arrays(self, waveforms: Sequence[np.ndarray], sr: int = SR, batch_size: int = 8) -> list[str]:
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="fw_wav_"))
        try:
            files = []
            for i, w in enumerate(waveforms):
                x = np.asarray(w, dtype=np.float32).reshape(-1)
                if sr != SPK_SR:
                    x = resample_audio(x, sr, SPK_SR)
                f = tmp / f"{i:05d}.wav"
                import soundfile as sf

                sf.write(f, x, SPK_SR)
                files.append(str(f))
            return self._run_paths(files)
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

    def transcribe_files(self, paths: Sequence[str | Path]) -> list[str]:
        return self._run_paths([str(p) for p in paths])


class OpenAIWhisperScorer:
    """Whisper through openai-whisper (the reference implementation used upstream)."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cuda",
        download_root: str | Path = "/data/runs/baseline_eval/cache/whisper",
        language: str = "en",
        fp16: bool | None = None,
    ):
        import whisper

        Path(download_root).mkdir(parents=True, exist_ok=True)
        self.model_size = model_size
        self.device = device
        self.language = language
        self.model = whisper.load_model(model_size, device=device, download_root=str(download_root))
        self.fp16 = (device == "cuda") if fp16 is None else bool(fp16)
        self.backend = f"openai-whisper:{model_size}"

    def transcribe_arrays(self, waveforms: Sequence[np.ndarray], sr: int = SR) -> list[str]:
        texts = []
        for w in waveforms:
            x = np.asarray(w, dtype=np.float32).reshape(-1)
            if sr != SPK_SR:
                x = resample_audio(x, sr, SPK_SR)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = self.model.transcribe(
                    x, language=self.language, fp16=self.fp16, temperature=0.0,
                    condition_on_previous_text=False, verbose=None,
                )
            texts.append(out.get("text", ""))
        return texts

    def transcribe_files(self, paths: Sequence[str | Path]) -> list[str]:
        wavs = [read_audio(p) for p in paths]
        if not wavs:
            return []
        assert len({sr for _, sr in wavs}) == 1
        return self.transcribe_arrays([w for w, _ in wavs], sr=wavs[0][1])


if __name__ == "__main__":
    import sys as _sys

    if len(_sys.argv) >= 4 and _sys.argv[1] == "--faster-whisper-worker":
        raise SystemExit(_faster_whisper_worker(_sys.argv[2], _sys.argv[3]))
    raise SystemExit("eval_metrics.py is a library; the only CLI mode is --faster-whisper-worker")


__all__ = [
    # audio
    "SR", "SPK_SR", "read_audio", "resample_audio", "rms", "rms_norm", "waveform_stats",
    # acoustic
    "estimate_f0_curve", "summarize_f0", "f0_stats", "energy_stats", "rate_stats",
    "hnr_diagnostic", "acoustic_summary", "logmel", "mel_filterbank", "dtw_logmel_l1",
    "compare_logmel",
    # speaker similarity / calibration
    "l2_normalize", "cosine", "mean_embedding", "cosine_matrix", "roc_auc",
    "roc_curve_same_diff", "eer", "fit_platt", "apply_platt", "normalized_similarity",
    "anchor_summary",
    # bootstrap / WER
    "bootstrap_mean_ci", "bootstrap_delta_ci", "normalize_text", "per_utterance_edits",
    "wer_cer", "bootstrap_wer_ci", "paired_bootstrap_wer",
    # wrappers
    "EcapaEncoder", "WavlmXVectorEncoder", "ResnetXVectorsEncoder", "make_speaker_encoder",
    "UTMOS22StrongScorer", "UTMOSv2Scorer", "FasterWhisperScorer", "OpenAIWhisperScorer",
]
