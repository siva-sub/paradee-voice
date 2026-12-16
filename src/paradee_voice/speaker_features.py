"""Explicit acoustic descriptors for reference conditioning and voice design.

ECAPA captures identity but carries pitch/pace/tone weakly (see
docs/research/COMPACT_TTS_AND_SPEAKER_ENCODERS.md, ProPS). These descriptors
add measurable, cheap attributes that Poem's native styles actually control:
F0 register/range, energy, spectral envelope/tilt, noisiness and a syllable-rate
proxy. They are computed from the reference waveform without a transcript.

Vector layout (all float32, fixed order):
  [ecapa(192), f0_mean, f0_std, f0_p10, f0_p90, voiced_frac,
   rms, peak, crest, zcr, syllable_rate,
   logmel40_mean(40), logmel40_std(40),
   centroid_mean, centroid_std, bandwidth_mean, rolloff85_mean,
   flatness_mean, tilt_mean, hnr_2_4khz, hnr_1_9khz]
Total 192 + 10 + 80 + 8 = 290 with ECAPA; 98 without (for compact encoder
added separately).
"""
from __future__ import annotations

import numpy as np

N_MEL = 40
DESCRIPTOR_NAMES = [
    "f0_mean", "f0_std", "f0_p10", "f0_p90", "voiced_frac",
    "rms", "peak", "crest", "zcr", "syllable_rate",
    *[f"logmel_mean_{i}" for i in range(N_MEL)],
    *[f"logmel_std_{i}" for i in range(N_MEL)],
    "centroid_mean", "centroid_std", "bandwidth_mean", "rolloff85_mean",
    "flatness_mean", "tilt_mean", "hnr_2_4khz", "hnr_1_9khz",
]
DESCRIPTOR_DIM = len(DESCRIPTOR_NAMES)


def _hnr_bands(y, sr=24000, n_fft=2048, hop=512, f0_curve=None):
    """Actual HNR diagnostic from eval_metrics (upstream harm_loss definition)."""
    from .eval_metrics import hnr_diagnostic
    out = hnr_diagnostic(y, sr=sr, f0_curve=f0_curve)
    return [out["hnr_2_4khz_db"], out["hnr_1_9khz_db"]]


def fast_f0_curve(y: np.ndarray, sr: int = 24000, hop_length: int = 300,
                  fmin: float = 60.0, fmax: float = 500.0, frame_length: int = 2048) -> dict:
    """FFT-autocorrelation F0 track (fast, NumPy) compatible with hnr_diagnostic.

    Used for runtime descriptors where librosa.pyin is too slow; training
    descriptors used pyin. Clean speech gives close F0 means; see docs.
    """
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    n = len(y)
    if n < frame_length:
        y = np.pad(y, (0, frame_length - n)); n = len(y)
    nf = 1 + (n - frame_length) // hop_length
    idx = np.arange(nf)[:, None] * hop_length + np.arange(frame_length)[None, :]
    fr = y[idx] * np.hanning(frame_length)[None, :]
    # zero-pad to next fast length
    nfft = 1 << int(np.ceil(np.log2(2 * frame_length)))
    spec = np.fft.rfft(fr, n=nfft, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, n=nfft, axis=1)[:, :frame_length]
    ac = ac / np.maximum(ac[:, :1], 1e-9)
    lo = int(sr / fmax); hi = min(int(sr / fmin), frame_length - 2)
    seg = ac[:, lo:hi + 1]
    best = np.argmax(seg, axis=1)
    vals = seg[np.arange(nf), best]
    # voicing confidence
    voiced = vals > 0.45
    lag = best + lo
    # parabolic refinement
    l = np.clip(lag, 1, frame_length - 2)
    a = ac[np.arange(nf), l - 1]; b = ac[np.arange(nf), l]; c = ac[np.arange(nf), l + 1]
    denom = (a - 2 * b + c)
    delta = np.where(np.abs(denom) > 1e-9, 0.5 * (a - c) / denom, 0.0)
    lagf = l + np.clip(delta, -0.5, 0.5)
    f0 = np.where(voiced, sr / np.maximum(lagf, 1e-6), np.nan)
    return {"f0": f0, "voiced": voiced, "voiced_prob": np.clip(vals, 0, 1),
            "hop_length": int(hop_length), "sr": int(sr), "frame_length": int(frame_length),
            "fmin": float(fmin), "fmax": float(fmax)}


def extract_descriptors(wav: np.ndarray, sr: int = 24000, fast_f0: bool = False) -> np.ndarray:
    """Return a fixed-length acoustic descriptor vector (without ECAPA embedding)."""
    import librosa
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float32)
    # F0 (pyin for training descriptors; fast autocorrelation for runtime)
    if fast_f0:
        curve = fast_f0_curve(y, sr=sr, hop_length=300)
        f0 = np.asarray(curve["f0"]); voiced = np.asarray(curve["voiced"])
    else:
        from .eval_metrics import estimate_f0_curve
        curve = estimate_f0_curve(y, sr=sr, fmin=60.0, fmax=500.0, hop_length=300, frame_length=2048)
        f0 = np.asarray(curve["f0"]); voiced = np.asarray(curve["voiced"])
    v = f0[voiced & np.isfinite(f0)]
    if v.size:
        f0_mean, f0_std = float(v.mean()), float(v.std())
        f0_p10, f0_p90 = float(np.percentile(v, 10)), float(np.percentile(v, 90))
        voiced_frac = float(v.size / max(1, f0.size))
    else:
        f0_mean = f0_std = f0_p10 = f0_p90 = voiced_frac = 0.0
    # energy/shape
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    peak = float(np.abs(y).max())
    crest = float(20 * np.log10((peak + 1e-12) / (rms + 1e-12)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y)))) * sr / 2.0)
    # syllable-rate proxy: count energy-envelope peaks per second
    env = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    env_s = np.convolve(env, np.ones(9) / 9, mode="same")
    thr = env_s.mean() + 0.25 * env_s.std()
    # local maxima above threshold, at least 120 ms apart
    peaks = []
    min_gap = int(0.12 * sr / 256)
    for i in range(1, len(env_s) - 1):
        if env_s[i] > thr and env_s[i] >= env_s[i - 1] and env_s[i] > env_s[i + 1]:
            if not peaks or i - peaks[-1] >= min_gap:
                peaks.append(i)
    syllable_rate = float(len(peaks) / (len(y) / sr))
    # log-mel 40
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=N_MEL, fmin=40, fmax=11000, power=2.0)
    lm = np.log(S + 1e-6)
    lm_mean = lm.mean(1); lm_std = lm.std(1)
    # spectral shape
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    roll = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=1024, hop_length=256, roll_percent=0.85)[0]
    flat = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
    # spectral tilt: slope of log power in 0.2-8 kHz
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    P = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2 + 1e-12
    m = (freqs >= 200) & (freqs <= 8000)
    tilt = float(np.mean(np.polyfit(np.log(freqs[m]), np.log(P[m].mean(1)), 1)[0])) if m.sum() > 2 else 0.0
    h2, h9 = _hnr_bands(y, sr=sr, f0_curve=curve)
    vec = np.concatenate([
        np.array([f0_mean, f0_std, f0_p10, f0_p90, voiced_frac, rms, peak, crest, zcr, syllable_rate], dtype=np.float32),
        lm_mean.astype(np.float32), lm_std.astype(np.float32),
        np.array([cent.mean(), cent.std(), bw.mean(), roll.mean(), flat.mean(), tilt, h2, h9], dtype=np.float32),
    ])
    assert vec.size == DESCRIPTOR_DIM, (vec.size, DESCRIPTOR_DIM)
    return vec


def combine_features(ecapa: np.ndarray, descriptors: np.ndarray) -> np.ndarray:
    e = np.asarray(ecapa, dtype=np.float32).reshape(-1)
    e = e / max(np.linalg.norm(e), 1e-8)
    return np.concatenate([e, np.asarray(descriptors, dtype=np.float32)])
