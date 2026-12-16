#!/usr/bin/env python3
"""Evaluate the real-speaker external probe (LibriTTS-R) + synthetic control.

Runs on Modal (GPU) or locally with ``--fake-encoders --asr none --utmos none``
for a fast analysis-code dry run. Inputs are produced by
``scripts/real_speaker_prepare.py`` (data/) and
``scripts/real_speaker_synthesize.py`` (audio/).

What it computes
----------------
* speaker identity with SpeechBrain ECAPA and WavLM-Base-Plus X-Vector, always
  reported with same-encoder anchors:
    - real same-speaker cross-sentence (real anchor utterances vs own ref)
    - real different-speaker (real anchor utterances vs other speakers' refs;
      pairwise real same/diff)
    - generated target-vs-reference (per-clip and centroid), generated
      cross-voice floor, generated-vs-real-anchor centroid
    - trial-protocol anchor summary (ROC-AUC/EER/Platt) on real anchor trials,
      calibrated P(same speaker | cosine) for generated clips, fractions above
      the real EER and 1%-FPR thresholds, normalized similarity
    - same for the synthetic Kokoro control (teacher anchors) so the real and
      synthetic domains are measured with identical code and encoders
* intelligibility: faster-whisper large-v3 WER/CER for generated real clips,
  synthetic control, real LibriTTS-R anchors (real-speech ASR floor) and
  Kokoro teacher renders (synthetic ASR ceiling)
* naturalness: UTMOS22-strong and UTMOSv2 (1-5) with real-speech and teacher
  anchors
* acoustic diagnostics: F0 (pyin), HNR 2-4 kHz, duration vs reference speaking
  rate (real) / vs teacher duration (synthetic), spectral descriptors,
  clipping/NaN/silence
* reference-length (3 s / 10 s) and noisy-reference (AWGN 10/5 dB, competing
  speaker 10 dB SIR) sensitivity on 4 speakers x 5 targets
* failure examples and a domain-gap summary

Outputs in ``<root>/eval``: report.json, report.md, per_clip.jsonl,
hypotheses.jsonl, failure_examples.json, embeddings_<encoder>.npz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

PHASE1_PUBLISHED = {
    "continuous_ecapa_conditioned": {
        "test_per_clip": 0.443, "test_centroid": 0.483,
        "dev_per_clip": 0.218, "dev_centroid": 0.239,
        "cross_voice_floor": 0.168, "teacher_per_clip": 0.916, "teacher_centroid": 0.985,
        "hnr_test_db": 2.12, "duration_ratio": 0.887,
        "source": "results/eval_corrected_report.json; docs/ABLATION_RESULTS.md 5b; docs/BENCHMARKS.md 3.3",
    },
    "compact_onnx_on_pilot": {
        "overall_per_clip": 0.302, "overall_centroid": 0.328,
        "test_per_clip": 0.413, "test_centroid": 0.446,
        "dev_per_clip": 0.191, "dev_centroid": 0.210,
        "cross_voice_floor": 0.179, "teacher_per_clip": 0.918,
        "hnr": 2.02, "duration_ratio": 0.891,
        "source": "/data/runs/onnx_pilot_eval/report.json (per-voice values); docs/ABLATION_RESULTS.md 5d; docs/KNOWN_LIMITATIONS.md",
    },
    "baseline_upstream_paradee_v13": {
        "utmos22_strong": 4.254, "utmosv2": 3.353,
        "wer_faster_whisper_large_v3": 0.0266, "wer_ci95": [0.0231, 0.0302],
        "cer_faster_whisper_large_v3": 0.00929,
        "teacher_refs_wer": 0.02625,
        "hnr_2_4khz_db": 2.71,
        "source": "/data/runs/baseline_eval/eval/report.json; docs/BASELINE_EVALUATION.md; docs/KNOWN_LIMITATIONS.md",
    },
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(f"[real_eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def mean_ci(vals: Sequence[float], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    from paradee_voice import eval_metrics as em

    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "ci95": [None, None], "p05": None, "p95": None}
    b = em.bootstrap_mean_ci(v, n_boot=n_boot, seed=seed)
    return {
        "n": int(v.size), "mean": round(float(b["mean"]), 4), "std": round(float(b["std"]), 4),
        "median": round(float(b["median"]), 4), "ci95": [round(float(x), 4) for x in b["ci95"]],
        "p05": round(float(b["p05"]), 4), "p95": round(float(b["p95"]), 4),
    }


# ---------------------------------------------------------------------------
# Acoustic worker (top-level for ProcessPoolExecutor)
# ---------------------------------------------------------------------------


def acoustic_worker(args: tuple[str, str, str | None]) -> tuple[str, dict[str, Any]]:
    path, text, phonemes = args
    import importlib
    import sys as _sys
    from pathlib import Path as _P

    repo = _P(__file__).resolve().parent.parent
    if str(repo / "src") not in _sys.path:
        _sys.path.insert(0, str(repo / "src"))
    import numpy as np
    import soundfile as sf
    import librosa
    from paradee_voice import eval_metrics as em

    x, sr = sf.read(path, dtype="float32", always_2d=False)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 24000:
        x = em.resample_audio(x, sr, 24000)
        sr = 24000
    out = em.acoustic_summary(x, sr=sr, text=text, phonemes=phonemes)
    y = x.astype(np.float32)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    roll = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=1024, hop_length=256, roll_percent=0.85)[0]
    flat = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    P = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2 + 1e-12
    m = (freqs >= 200) & (freqs <= 8000)
    tilt = float(np.mean(np.polyfit(np.log(freqs[m]), np.log(P[m].mean(1)), 1)[0])) if m.sum() > 2 else float("nan")
    out.update({
        "spectral_centroid_mean_hz": float(np.mean(cent)),
        "spectral_centroid_std_hz": float(np.std(cent)),
        "spectral_bandwidth_mean_hz": float(np.mean(bw)),
        "spectral_rolloff85_mean_hz": float(np.mean(roll)),
        "spectral_flatness_mean": float(np.mean(flat)),
        "spectral_tilt_loglog": tilt,
    })
    return path, jsonable(out)


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------


def build_inventory(root: Path, synth_teacher_dir: Path, smoke: bool = False) -> dict[str, Any]:
    data = root / "data"
    prov = json.loads((data / "dataset_provenance.json").read_text())
    manifest = [json.loads(l) for l in open(data / "probe_manifest.jsonl", encoding="utf-8") if l.strip()]
    anchor_man = [json.loads(l) for l in open(data / "real_anchor_manifest.jsonl", encoding="utf-8") if l.strip()]
    targets = [json.loads(l) for l in open(data / "heldout_targets.jsonl", encoding="utf-8") if l.strip()]
    target_by_id = {t["target_id"]: t for t in targets}
    target_index = {t["target_id"]: i for i, t in enumerate(targets)}
    prov_spk = {s["speaker_id"]: s for s in prov["speakers"]}
    prov_synth = {v["voice"]: v for v in prov["synthetic_control"]["voices"]}

    all_real = [s["speaker_id"] for s in prov["speakers"]]
    if smoke:
        real_spks = [s for s in all_real if s in ("3752", "2035")]  # 1 M + 1 F
        sens_spks = real_spks
        tids = [t["target_id"] for t in targets[:2]]
        sens_conds = ["ref_short", "ref_noisy10"]
        voices = ["af_bella", "af_nicole"]
        anchor_limit = 4
    else:
        real_spks = all_real
        sens_spks = sorted({r["speaker_id"] for r in manifest if r["kind"] == "sensitivity"})
        tids = [t["target_id"] for t in targets]
        sens_conds = None
        voices = ["af_bella", "af_nicole", "am_michael", "bf_alice", "bm_lewis", "am_fenrir", "bf_emma", "bm_george"]
        anchor_limit = None

    clips: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(clip: dict[str, Any]) -> None:
        if clip["clip_id"] in seen:
            raise RuntimeError(f"duplicate clip_id {clip['clip_id']}")
        if not Path(clip["path"]).exists():
            raise FileNotFoundError(f"missing audio for {clip['clip_id']}: {clip['path']}")
        seen.add(clip["clip_id"])
        clips.append(clip)

    # references
    need_conds = {"ref_main"}
    if sens_conds is not None:
        need_conds |= set(sens_conds)
    else:
        need_conds |= {r["condition"] for r in manifest if r["kind"] == "sensitivity"}
    for sid in real_spks:
        for cond, info in prov_spk[sid]["refs"].items():
            if sid not in sens_spks and cond != "ref_main":
                continue
            if cond not in need_conds and sid in sens_spks:
                continue
            text = " ".join(info.get("source_texts", []))
            add({
                "clip_id": f"ref/{sid}/{cond}", "group": "real_ref", "domain": "real",
                "path": str(data / info["path"]), "speaker_id": sid, "condition": cond,
                "target_id": None, "target_index": None, "text": text, "phonemes": None,
                "n_words": len(text.split()), "kind": info["kind"],
                "duration_hint": info["duration_s"],
            })
    for voice in voices:
        info = prov_synth[voice]
        add({
            "clip_id": f"synth_ref/{voice}", "group": "synth_ref", "domain": "synthetic",
            "path": str(data / info["path"]), "speaker_id": voice, "condition": "ref_main",
            "target_id": None, "target_index": None, "text": "", "phonemes": None,
            "n_words": 0, "kind": "kokoro_ref_0", "duration_hint": info["duration_s"],
        })

    # real anchors
    for a in anchor_man:
        sid = a["speaker_id"]
        if sid not in real_spks:
            continue
        j = int(a["id"].split("_")[1])
        if anchor_limit is not None and j >= anchor_limit:
            continue
        add({
            "clip_id": f"anchor/{sid}/{a['id']}", "group": "real_anchor", "domain": "real",
            "path": str(data / a["audio"]), "speaker_id": sid, "condition": None,
            "target_id": a["id"], "target_index": j, "text": a["text"], "phonemes": None,
            "n_words": len(a["text"].split()), "kind": "real_utterance",
            "utterance_id": a["utterance_id"],
        })

    # generated real primary / sensitivity / synthetic
    for r in manifest:
        if r["domain"] == "real" and r["kind"] == "primary":
            if r["speaker_id"] not in real_spks or r["target_id"] not in tids:
                continue
            add({
                "clip_id": r["job_id"], "group": "real_primary", "domain": "real",
                "path": str(root / r["audio_rel"]), "speaker_id": r["speaker_id"],
                "condition": "ref_main", "target_id": r["target_id"],
                "target_index": r["target_index"], "text": r["text"], "phonemes": r["phonemes"],
                "n_words": r["n_words"], "kind": "generated",
            })
        elif r["kind"] == "sensitivity":
            if r["speaker_id"] not in sens_spks or r["target_id"] not in tids:
                continue
            if sens_conds is not None and r["condition"] not in sens_conds:
                continue
            add({
                "clip_id": r["job_id"], "group": "real_sensitivity", "domain": "real",
                "path": str(root / r["audio_rel"]), "speaker_id": r["speaker_id"],
                "condition": r["condition"], "target_id": r["target_id"],
                "target_index": r["target_index"], "text": r["text"], "phonemes": r["phonemes"],
                "n_words": r["n_words"], "kind": "generated",
            })
        elif r["domain"] == "synthetic":
            if r["speaker_id"] not in voices or r["target_id"] not in tids:
                continue
            add({
                "clip_id": r["job_id"], "group": "synth", "domain": "synthetic",
                "path": str(root / r["audio_rel"]), "speaker_id": r["speaker_id"],
                "condition": "ref_main", "target_id": r["target_id"],
                "target_index": r["target_index"], "text": r["text"], "phonemes": r["phonemes"],
                "n_words": r["n_words"], "kind": "generated", "split": r.get("split"),
            })

    # synthetic teacher renders (same targets, same voices)
    for voice in voices:
        split = prov_synth[voice]["split"]
        for tid in tids:
            idx = target_index[tid]
            p = synth_teacher_dir / voice / f"{voice}_{split}_{idx:03d}.wav"
            t = target_by_id[tid]
            add({
                "clip_id": f"teacher/{voice}/{tid}", "group": "synth_teacher", "domain": "synthetic",
                "path": str(p), "speaker_id": voice, "condition": "ref_main",
                "target_id": tid, "target_index": idx, "text": t["text"],
                "phonemes": t["phonemes"], "n_words": t["n_words"], "kind": "teacher_target",
            })

    return {
        "data": data, "prov": prov, "manifest": manifest, "targets": targets,
        "clips": clips, "real_spks": real_spks, "sens_spks": sens_spks,
        "tids": tids, "voices": voices, "prov_spk": prov_spk, "prov_synth": prov_synth,
        "target_index": target_index, "target_by_id": target_by_id,
    }


# ---------------------------------------------------------------------------
# Speaker-similarity blocks
# ---------------------------------------------------------------------------


def _flatten(d: dict[str, list[float]]) -> list[float]:
    out: list[float] = []
    for v in d.values():
        out.extend(v)
    return out


def trial_block(embs_by_spk: dict[str, list[np.ndarray]], refs_by_spk: dict[str, np.ndarray],
                speakers: list[str], n_boot: int = 1000, seed: int = 0,
                pairwise: bool = False) -> dict[str, Any]:
    """Cosine scores for the 'trial' protocol: each clip vs own ref and vs other refs."""
    from paradee_voice import eval_metrics as em

    per: dict[str, Any] = {}
    same_all: list[float] = []
    diff_all: list[float] = []
    for s in speakers:
        E = np.stack([np.asarray(e, dtype=np.float64) for e in embs_by_spk[s]])
        R = np.asarray(refs_by_spk[s], dtype=np.float64)
        C = em.l2_normalize(E.mean(0))
        same = [float(em.cosine(e, R)) for e in E]
        diff = [float(em.cosine(e, refs_by_spk[w])) for w in speakers if w != s for e in E]
        cross_centroid = [float(em.cosine(C, refs_by_spk[w])) for w in speakers if w != s]
        per[s] = {
            "n_clips": int(len(E)),
            "same_per_clip_mean": round(float(np.mean(same)), 4),
            "same_per_clip_std": round(float(np.std(same, ddof=1)) if len(same) > 1 else 0.0, 4),
            "same_centroid_cos": round(float(em.cosine(C, R)), 4),
            "diff_per_clip_mean": round(float(np.mean(diff)), 4) if diff else None,
            "diff_centroid_mean": round(float(np.mean(cross_centroid)), 4) if cross_centroid else None,
            "same_scores": [round(x, 4) for x in same],
        }
        same_all.extend(same)
        diff_all.extend(diff)

    overall = {
        "n_speakers": len(speakers),
        "n_clips": int(len(same_all)),
        "same_per_clip_mean": round(float(np.mean(same_all)), 4),
        "same_per_clip_std": round(float(np.std(same_all, ddof=1)) if len(same_all) > 1 else 0.0, 4),
        "same_per_clip_ci95": [round(float(x), 4) for x in mean_ci(same_all, n_boot=n_boot, seed=seed)["ci95"]],
        "same_centroid_mean": round(float(np.mean([per[s]["same_centroid_cos"] for s in speakers])), 4),
        "diff_per_clip_mean": round(float(np.mean(diff_all)), 4) if diff_all else None,
        "diff_per_clip_ci95": [round(float(x), 4) for x in mean_ci(diff_all, n_boot=n_boot, seed=seed + 1)["ci95"]] if diff_all else None,
        "diff_centroid_mean": round(float(np.mean([per[s]["diff_centroid_mean"] for s in speakers if per[s]["diff_centroid_mean"] is not None])), 4) if len(speakers) > 1 else None,
        "gap_same_minus_diff_per_clip": round(float(np.mean(same_all) - np.mean(diff_all)), 4) if diff_all else None,
    }
    out: dict[str, Any] = {
        "protocol": "trial: each clip/utterance vs own reference and vs every other speaker's reference (single ref per speaker); same_scores/diff_scores are the pooled trial scores",
        "per_speaker": per,
        "overall": overall,
        "same_scores": [round(float(x), 4) for x in same_all],
        "diff_scores": [round(float(x), 4) for x in diff_all],
    }
    if diff_all:
        out["trial_anchor_summary"] = em.anchor_summary(same_all, diff_all, n_boot=n_boot, seed=seed)
    if pairwise:
        keys = [(s, i) for s in speakers for i in range(len(embs_by_spk[s]))]
        E = np.stack([np.asarray(embs_by_spk[s][i], dtype=np.float64) for s, i in keys])
        S = E @ E.T
        same_p, diff_p = [], []
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                (same_p if keys[a][0] == keys[b][0] else diff_p).append(float(S[a, b]))
        out["pairwise_anchor_summary"] = em.anchor_summary(same_p, diff_p, n_boot=n_boot, seed=seed + 7)
        out["pairwise_anchor_summary"]["n_same_pairs"] = len(same_p)
        out["pairwise_anchor_summary"]["n_diff_pairs"] = len(diff_p)
        out["pairwise_anchor_summary"]["same_mean"] = round(float(np.mean(same_p)), 4)
        out["pairwise_anchor_summary"]["diff_mean"] = round(float(np.mean(diff_p)), 4)
    return out


def calibrate(gen_block: dict[str, Any], anchor_block: dict[str, Any]) -> dict[str, Any]:
    """Platt-calibrate generated same/diff scores using the real (or teacher) anchors."""
    from paradee_voice import eval_metrics as em

    same = np.asarray(gen_block["same_scores"], dtype=np.float64)
    diff = np.asarray(gen_block["diff_scores"], dtype=np.float64)
    a_same = np.asarray(anchor_block["same_scores"], dtype=np.float64)
    a_diff = np.asarray(anchor_block["diff_scores"], dtype=np.float64)
    asum = anchor_block["trial_anchor_summary"]
    plat = asum["platt"]
    sep = asum["separation"]
    thr_eer = float(sep["eer_threshold_cos"])
    thr_fpr1 = float(np.quantile(a_diff, 0.99))
    p_same = np.asarray(em.apply_platt(same, plat), dtype=np.float64)
    p_diff = np.asarray(em.apply_platt(diff, plat), dtype=np.float64)
    g_sep = em.eer(same, diff) if diff.size else {"roc_auc": float("nan"), "eer": float("nan"), "eer_threshold": float("nan")}
    out = {
        "platt": {"a": round(float(plat["a"]), 4), "b": round(float(plat["b"]), 4), "threshold_cos_at_p0.5": round(float(plat["threshold_cos_at_p0.5"]), 4)},
        "anchor_same_mean": round(float(a_same.mean()), 4),
        "anchor_diff_mean": round(float(a_diff.mean()), 4),
        "real_anchor_same_mean": round(float(a_same.mean()), 4),
        "real_anchor_diff_mean": round(float(a_diff.mean()), 4),
        "gen_same_mean": round(float(same.mean()), 4),
        "gen_cross_mean": round(float(diff.mean()), 4) if diff.size else None,
        "gen_same_mean_p_same": round(float(p_same.mean()), 4),
        "gen_same_median_p_same": round(float(np.median(p_same)), 4),
        "gen_same_frac_p_gt_0.5": round(float((p_same > 0.5).mean()), 4),
        "gen_cross_mean_p_same": round(float(p_diff.mean()), 4) if diff.size else None,
        "gen_cross_frac_p_gt_0.5": round(float((p_diff > 0.5).mean()), 4) if diff.size else None,
        "real_eer_threshold_cos": round(thr_eer, 4),
        "gen_same_frac_ge_real_eer_threshold": round(float((same >= thr_eer).mean()), 4),
        "gen_cross_frac_ge_real_eer_threshold": round(float((diff >= thr_eer).mean()), 4) if diff.size else None,
        "real_fpr1_threshold_cos": round(thr_fpr1, 4),
        "gen_same_frac_ge_real_fpr1_threshold": round(float((same >= thr_fpr1).mean()), 4),
        "gen_cross_frac_ge_real_fpr1_threshold": round(float((diff >= thr_fpr1).mean()), 4) if diff.size else None,
        "normalized_similarity_per_clip": round(float(em.normalized_similarity(float(same.mean()), asum)), 4),
        "normalized_similarity_centroid": round(float(em.normalized_similarity(gen_block["overall"]["same_centroid_mean"], asum)), 4),
        "gen_same_vs_gen_cross_separation": {
            "roc_auc": round(float(g_sep["roc_auc"]), 4), "eer": round(float(g_sep["eer"]), 4),
            "eer_threshold_cos": round(float(g_sep["eer_threshold"]), 4),
        },
        "auc_gen_same_vs_real_diff": round(float(em.roc_auc(same, a_diff)), 4),
        "auc_real_same_vs_gen_same": round(float(em.roc_auc(a_same, same)), 4),
        "mean_lift_over_real_diff": round(float(same.mean() - a_diff.mean()), 4),
    }
    return out


def pairwise_enc_agreement(block_a: dict[str, Any], block_b: dict[str, Any], seed: int = 0) -> dict[str, Any]:
    """Correlation of per-clip same-speaker scores between two encoders (aligned per speaker)."""
    xs, ys = [], []
    for s in block_a["per_speaker"]:
        if s in block_b["per_speaker"]:
            a = block_a["per_speaker"][s]["same_scores"]
            b = block_b["per_speaker"][s]["same_scores"]
            xs.extend(a)
            ys.extend(b)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if xs.size < 2:
        return {"n": int(xs.size)}
    pear = float(np.corrcoef(xs, ys)[0, 1])
    spearman = None
    try:
        from scipy.stats import spearmanr

        spearman = float(spearmanr(xs, ys).statistic)
    except Exception:
        pass
    return {"n": int(xs.size), "pearson_r": round(pear, 4), "spearman_rho": round(spearman, 4) if spearman is not None else None,
            "mean_abs_diff": round(float(np.mean(np.abs(xs - ys))), 4)}


# ---------------------------------------------------------------------------
# ASR / UTMOS
# ---------------------------------------------------------------------------


def run_asr(clips: list[dict[str, Any]], args, cache_dir: Path) -> tuple[dict[str, str], float]:
    from paradee_voice import eval_metrics as em

    if args.asr == "none":
        return {}, 0.0
    out: dict[str, str] = {}
    total_s = 0.0
    for spec in [s.strip() for s in args.asr.split(",") if s.strip()]:
        backend, model = spec.split(":", 1)
        if backend == "faster":
            scorer = em.FasterWhisperScorer(model_size=model, device=args.device,
                                            download_root=str(cache_dir / "whisper"))
        elif backend == "openai":
            scorer = em.OpenAIWhisperScorer(model_size=model, device=args.device,
                                            download_root=str(cache_dir / "whisper"))
        else:
            raise ValueError(f"unknown ASR backend {backend}")
        t0 = time.time()
        hyps = scorer.transcribe_files([c["path"] for c in clips])
        dt = time.time() - t0
        total_s += dt
        log(f"ASR {spec}: {len(hyps)} clips in {dt:.1f}s ({dt/max(1,len(hyps)):.2f}s/clip)")
        for c, h in zip(clips, hyps):
            out.setdefault(spec, {})[c["clip_id"]] = h
    return out, total_s


def asr_summary(clips: list[dict[str, Any]], hyps: dict[str, str], n_boot: int, seed: int = 0,
                by: Sequence[str] = ("speaker_id", "condition")) -> dict[str, Any]:
    from paradee_voice import eval_metrics as em

    rows = [c for c in clips if c["clip_id"] in hyps]
    refs = [c["text"] for c in rows]
    hs = [hyps[c["clip_id"]] for c in rows]
    wc = em.wer_cer(refs, hs)
    boot = em.bootstrap_wer_ci(refs, hs, n_boot=n_boot, seed=seed)
    edits = em.per_utterance_edits(refs, hs)
    per_clip = []
    for i, c in enumerate(rows):
        wr = int(edits["word_ref"][i])
        per_clip.append({
            "clip_id": c["clip_id"], "speaker_id": c["speaker_id"], "target_id": c["target_id"],
            "condition": c["condition"],
            "wer": round(float(edits["word_edits"][i] / wr), 4) if wr else None,
            "cer": round(float(edits["char_edits"][i] / max(edits["char_ref"][i], 1.0)), 4),
            "hypothesis": hs[i],
        })
    out: dict[str, Any] = {
        "n": len(rows),
        "overall": {
            "wer": round(float(wc["wer"]), 4), "wer_ci95": [round(float(x), 4) for x in boot["wer_ci95"]],
            "cer": round(float(wc["cer"]), 4), "cer_ci95": [round(float(x), 4) for x in boot["cer_ci95"]],
            "normalization": wc["normalization"], "backend": wc["backend"],
        },
        "per_clip": per_clip,
    }
    for key in by:
        groups: dict[str, list[int]] = {}
        for i, c in enumerate(rows):
            g = str(c.get(key))
            groups.setdefault(g, []).append(i)
        if len(groups) <= 1 and key != "speaker_id":
            continue
        gstats = {}
        for g, idx in sorted(groups.items()):
            r = [refs[i] for i in idx]
            h = [hs[i] for i in idx]
            gw = em.wer_cer(r, h)
            gb = em.bootstrap_wer_ci(r, h, n_boot=n_boot, seed=seed + 1)
            gstats[g] = {"n": len(idx), "wer": round(float(gw["wer"]), 4),
                         "wer_ci95": [round(float(x), 4) for x in gb["wer_ci95"]],
                         "cer": round(float(gw["cer"]), 4)}
        out[f"by_{key}"] = gstats
    return out


def run_utmos(clips: list[dict[str, Any]], args, cache_dir: Path) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    from paradee_voice import eval_metrics as em

    if args.utmos == "none":
        return {}, {}
    scores: dict[str, dict[str, float]] = {}
    times: dict[str, float] = {}
    paths = [c["path"] for c in clips]
    ids = [c["clip_id"] for c in clips]
    for name in [s.strip() for s in args.utmos.split(",") if s.strip()]:
        t0 = time.time()
        if name == "utmos22_strong":
            scorer = em.UTMOS22StrongScorer(device=args.device)
            vals = scorer.score_files(paths)
        elif name == "utmosv2":
            scorer = em.UTMOSv2Scorer(device=args.device, cache_dir=str(cache_dir / "utmosv2"))
            vals = scorer.score_files(paths, num_repetitions=args.utmos_reps, batch_size=8, num_workers=4, seed=0)
        else:
            raise ValueError(f"unknown UTMOS scorer {name}")
        dt = time.time() - t0
        times[name] = round(dt, 1)
        scores[name] = {cid: round(float(v), 4) for cid, v in zip(ids, vals)}
        log(f"UTMOS {name}: {len(vals)} clips in {dt:.1f}s ({dt/max(1,len(vals)):.2f}s/clip)")
    return scores, times


def utmos_summary(clips: list[dict[str, Any]], scores: dict[str, float], n_boot: int, seed: int = 0,
                  by: Sequence[str] = ("speaker_id", "condition")) -> dict[str, Any]:
    rows = [c for c in clips if c["clip_id"] in scores]
    vals = [scores[c["clip_id"]] for c in rows]
    out: dict[str, Any] = {
        "n": len(rows),
        "overall": mean_ci(vals, n_boot=n_boot, seed=seed),
    }
    for key in by:
        groups: dict[str, list[float]] = {}
        for c, v in zip(rows, vals):
            g = c.get(key)
            if g is None:
                continue
            groups.setdefault(str(g), []).append(v)
        if len(groups) <= 1 and key != "speaker_id":
            continue
        out[f"by_{key}"] = {g: mean_ci(vs, n_boot=n_boot, seed=seed + 1) for g, vs in sorted(groups.items())}
    return out


# ---------------------------------------------------------------------------
# Report markdown
# ---------------------------------------------------------------------------


def fnum(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except Exception:
        return str(x)
    if math.isnan(v):
        return "n/a"
    return f"{v:.{nd}f}"


def pct(x: Any, nd: int = 1) -> str:
    if x is None:
        return "n/a"
    return f"{100.0 * float(x):.{nd}f}%"


def build_markdown(rep: dict[str, Any]) -> str:
    L: list[str] = []
    meta = rep["meta"]
    inv = rep["inventory"]
    L.append("# Real-speaker external probe — generated report\n")
    L.append(f"Generated: {meta['created']}  |  host: {meta['hostname']}  |  device: {meta['device']}  |  harness: `real_speaker_eval.py` v1.0\n")
    L.append("Real unseen speakers: **LibriTTS-R dev.clean** (CC BY 4.0), 6 speakers (3 M / 3 F), "
             "20 held-out target sentences each (`held_000`–`held_019` from upstream `heldout_200.jsonl`), "
             "single clean ~7 s reference per speaker. Synthetic control: 8 Kokoro voices, single `ref_0`, same targets/runtime.\n")
    L.append(f"Clips evaluated: {inv['n_clips']} total — " + ", ".join(f"{k} {v}" for k, v in inv["by_group"].items()) + ".\n")

    # ---------------- anchors
    L.append("## 1. Anchors / calibration (same encoder)\n")
    for enc in rep["anchors"]["real"]["by_encoder"]:
        real = rep["anchors"]["real"]["by_encoder"][enc]
        syn = rep["anchors"]["synthetic"]["by_encoder"].get(enc, {})
        L.append(f"### {enc.upper()}\n")
        L.append("| Domain / anchor | Same mean | Diff mean | Gap (AUC / EER) | Pairwise same / diff |")
        L.append("|---|---:|---:|---|---|")
        for label, blk in [("Real: real utterance vs own ref (trial)", real),
                           ("Synthetic: teacher target vs own ref (trial)", syn)]:
            if not blk:
                continue
            o = blk["overall"]
            ta = blk.get("trial_anchor_summary", {})
            sep = ta.get("separation", {})
            pw = blk.get("pairwise_anchor_summary", {})
            L.append(f"| {label} | {fnum(o['same_per_clip_mean'])} | {fnum(o['diff_per_clip_mean'])} | "
                     f"{fnum(sep.get('roc_auc'))} / {fnum(sep.get('eer'))} | "
                     f"{fnum(pw.get('same_mean'))} / {fnum(pw.get('diff_mean'))} |")
        L.append("")
        if real.get("trial_anchor_summary"):
            ta = real["trial_anchor_summary"]
            L.append(f"Real trial anchors: same mean {fnum(ta['same_mean'])} ± {fnum(ta['same_std'])}, diff mean {fnum(ta['diff_mean'])} ± {fnum(ta['diff_std'])}, "
                     f"EER threshold cos {fnum(ta['separation']['eer_threshold_cos'])}, TPR@1%FPR {fnum(ta['separation']['tpr_at_fpr_1pct'])}, "
                     f"Platt a={fnum(ta['platt']['a'], 2)}, b={fnum(ta['platt']['b'], 2)}, cos@P=0.5 {fnum(ta['platt']['threshold_cos_at_p0.5'])}.\n")
    L.append("Reference: Phase-1 synthetic compact ONNX pilot (5-ref centroid protocol) ECAPA per-clip 0.302 / centroid 0.328; "
             "cross-voice 0.179; teacher 0.918. Phase-1 ECAPA-conditioned model test 0.443 per-clip / 0.483 centroid, cross-voice 0.168, teacher 0.916. "
             "Baseline upstream ECAPA teacher-anchor pairwise same 0.903 / diff 0.182; WavLM teacher-anchor pairwise same 0.983 / diff 0.648.\n")

    # ---------------- speaker identity
    L.append("## 2. Speaker identity: generated vs reference\n")
    rp = rep["speaker_similarity"]["real_primary"]
    sc = rep["speaker_similarity"]["synthetic_control"]
    for enc in rp["by_encoder"]:
        L.append(f"### {enc.upper()} — real speakers (primary, 6 x 20 clips)\n")
        real_b = rp["by_encoder"][enc]
        L.append("| Speaker | G | n | gen per-clip | gen centroid | gen vs other refs | real-anchor per-clip | real-anchor centroid | gen-vs-real-anchor centroid |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for s, v in real_b["block"]["per_speaker"].items():
            gender = rep["settings"]["speaker_gender"].get(s, "?")
            L.append(f"| {s} | {gender} | {v['n_clips']} | {fnum(v['same_per_clip_mean'])} | {fnum(v['same_centroid_cos'])} | "
                     f"{fnum(v['diff_per_clip_mean'])} | {fnum(v.get('real_anchor_per_clip_mean'))} | "
                     f"{fnum(v.get('real_anchor_centroid_cos'))} | {fnum(v.get('gen_vs_real_anchor_centroid_cos'))} |")
        o = real_b["block"]["overall"]
        cal = real_b["calibrated"]
        L.append(f"| **macro / overall** | | {o['n_clips']} | **{fnum(o['same_per_clip_mean'])}** | **{fnum(o['same_centroid_mean'])}** | "
                 f"{fnum(o['diff_per_clip_mean'])} | {fnum(real_b['anchor_block']['overall']['same_per_clip_mean'])} | "
                 f"{fnum(real_b['anchor_block']['overall']['same_centroid_mean'])} | |")
        L.append("")
        L.append(f"- Trial-anchor calibration: real same {fnum(cal['anchor_same_mean'])} vs real diff {fnum(cal['anchor_diff_mean'])}; "
                 f"generated same {fnum(cal['gen_same_mean'])} vs generated cross {fnum(cal['gen_cross_mean'])}; "
                 f"**normalized similarity** per-clip {fnum(cal['normalized_similarity_per_clip'])} / centroid {fnum(cal['normalized_similarity_centroid'])} (0 = real diff mean, 1 = real same mean).")
        L.append(f"- Calibrated P(same speaker): mean {fnum(cal['gen_same_mean_p_same'])}; fraction P>0.5 **{pct(cal['gen_same_frac_p_gt_0.5'])}**; "
                 f"cross-voice false accepts P>0.5 {pct(cal['gen_cross_frac_p_gt_0.5'])}; "
                 f"above real EER threshold (cos {fnum(cal['real_eer_threshold_cos'])}): same {pct(cal['gen_same_frac_ge_real_eer_threshold'])}, cross {pct(cal['gen_cross_frac_ge_real_eer_threshold'])}; "
                 f"above real 1%-FPR threshold (cos {fnum(cal['real_fpr1_threshold_cos'])}): same {pct(cal['gen_same_frac_ge_real_fpr1_threshold'])}.")
        L.append(f"- Separation: generated same-vs-cross ROC-AUC {fnum(cal['gen_same_vs_gen_cross_separation']['roc_auc'])} (EER {fnum(cal['gen_same_vs_gen_cross_separation']['eer'])}); "
                 f"AUC(gen same vs real diff) {fnum(cal['auc_gen_same_vs_real_diff'])}; AUC(real same vs gen same) {fnum(cal['auc_real_same_vs_gen_same'])}.\n")

        sb = sc["by_encoder"][enc]
        L.append(f"### {enc.upper()} — synthetic control (8 voices x 20 clips, single ref_0)\n")
        L.append("| Voice | split | gen per-clip | gen centroid | gen vs other refs | teacher per-clip | teacher centroid | teacher vs other refs |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for s, v in sb["block"]["per_speaker"].items():
            tv = sb["anchor_block"]["per_speaker"].get(s, {})
            L.append(f"| {s} | {rep['settings']['synth_split'].get(s, '?')} | {fnum(v['same_per_clip_mean'])} | {fnum(v['same_centroid_cos'])} | "
                     f"{fnum(v['diff_per_clip_mean'])} | {fnum(tv.get('same_per_clip_mean'))} | {fnum(tv.get('same_centroid_cos'))} | {fnum(tv.get('diff_per_clip_mean'))} |")
        o = sb["block"]["overall"]
        cal = sb["calibrated"]
        ao = sb["anchor_block"]["overall"]
        L.append(f"| **macro / overall** | | **{fnum(o['same_per_clip_mean'])}** | **{fnum(o['same_centroid_mean'])}** | {fnum(o['diff_per_clip_mean'])} | "
                 f"**{fnum(ao['same_per_clip_mean'])}** | **{fnum(ao['same_centroid_mean'])}** | {fnum(ao['diff_per_clip_mean'])} |")
        L.append("")
        L.append(f"- Teacher anchor (synthetic upper): same {fnum(cal['anchor_same_mean'])} vs diff {fnum(cal['anchor_diff_mean'])}; "
                 f"generated same {fnum(cal['gen_same_mean'])} vs cross {fnum(cal['gen_cross_mean'])}; normalized similarity {fnum(cal['normalized_similarity_per_clip'])} per-clip / {fnum(cal['normalized_similarity_centroid'])} centroid; "
                 f"P(same) mean {fnum(cal['gen_same_mean_p_same'])}, frac P>0.5 {pct(cal['gen_same_frac_p_gt_0.5'])}.\n")

    L.append("### Cross-encoder agreement (per-clip same-speaker cosine, aligned)\n")
    L.append("| Set | n | Pearson r | Spearman rho | mean |Δ| |")
    L.append("|---|---:|---:|---:|---:|")
    for k, v in rep["speaker_similarity"]["cross_encoder"].items():
        L.append(f"| {k} | {v.get('n')} | {fnum(v.get('pearson_r'))} | {fnum(v.get('spearman_rho'))} | {fnum(v.get('mean_abs_diff'))} |")
    L.append("")

    # ---------------- sensitivity
    sens = rep["speaker_similarity"]["real_sensitivity"]
    L.append("## 3. Reference-length and noisy-reference sensitivity (4 speakers x 5 targets)\n")
    for enc in sens.get("by_condition", {}):
        L.append(f"### {enc.upper()}\n")
        L.append("| Condition | gen vs cond ref (per-clip / centroid) | real anchor vs cond ref (per-clip) | gen vs clean ref (per-clip / centroid) | real anchor vs clean ref | normalized (cond anchors) | P(same) mean | frac P>0.5 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for cond, cdat in sens["by_condition"][enc].items():
            cal = cdat["calibrated"]
            L.append(f"| {cond} | {fnum(cdat['block']['overall']['same_per_clip_mean'])} / {fnum(cdat['block']['overall']['same_centroid_mean'])} | "
                     f"{fnum(cdat['anchor_block']['overall']['same_per_clip_mean'])} | "
                     f"{fnum(cdat['gen_vs_clean_ref']['per_clip_mean'])} / {fnum(cdat['gen_vs_clean_ref']['centroid_mean'])} | "
                     f"{fnum(cdat['real_anchor_vs_clean_ref']['per_clip_mean'])} | "
                     f"{fnum(cal['normalized_similarity_per_clip'])} | {fnum(cal['gen_same_mean_p_same'])} | {pct(cal['gen_same_frac_p_gt_0.5'])} |")
        L.append("")
    L.append("Condition definitions: `ref_main` = clean ~7 s; `ref_short` = clean ~3 s; `ref_long` = clean ~10 s; `ref_noisy10` / `ref_noisy5` = ref_main + white noise at 10 / 5 dB SNR; "
             "`ref_speech10` = ref_main + another speaker's clean reference at 10 dB SIR.\n")

    # ---------------- ASR
    L.append("## 4. Intelligibility (faster-whisper large-v3, normalised WER/CER)\n")
    L.append("| Group | n | WER (95% CI) | CER |")
    L.append("|---|---:|---|---:|")
    for label, a in rep["asr"]["groups"].items():
        L.append(f"| {label} | {a['n']} | {pct(a['overall']['wer'])} [{pct(a['overall']['wer_ci95'][0])}, {pct(a['overall']['wer_ci95'][1])}] | {pct(a['overall']['cer'])} |")
    L.append("")
    if "by_condition" in rep["asr"]:
        L.append("Sensitivity by reference condition:\n")
        L.append("| Condition | n | WER | CER |")
        L.append("|---|---:|---:|---:|")
        for cond, v in rep["asr"]["by_condition"].items():
            L.append(f"| {cond} | {v['n']} | {pct(v['wer'])} | {pct(v['cer'])} |")
        L.append("")
    L.append("Anchors: real LibriTTS-R anchors = real-speech ASR floor on this dataset; synthetic teacher = Kokoro render ASR ceiling; synthetic control = same ONNX runtime on Kokoro refs.\n")

    # ---------------- UTMOS
    L.append("## 5. Naturalness (UTMOS22-strong / UTMOSv2, 1-5)\n")
    L.append("| Group | n | UTMOS22-strong mean (95% CI) | UTMOSv2 mean (95% CI) |")
    L.append("|---|---:|---|---|")
    for label, u in rep["utmos"]["groups"].items():
        def cell(name: str) -> str:
            m = u.get(name)
            if not m:
                return "n/a"
            o = m["overall"]
            return f"{fnum(o['mean'], 2)} [{fnum(o['ci95'][0], 2)}, {fnum(o['ci95'][1], 2)}]"
        L.append(f"| {label} | {u['n']} | {cell('utmos22_strong')} | {cell('utmosv2')} |")
    L.append("")
    L.append("UTMOS is trained on real speech; real anchors give the in-domain reference, teacher gives the synthetic ceiling.\n")

    # ---------------- acoustic
    ac = rep["acoustic"]
    L.append("## 6. Acoustic diagnostics\n")
    L.append("| Group | n | dur mean (s) | F0 mean (Hz) | F0 std (Hz) | voiced frac | HNR 2-4k (dB) | centroid (Hz) | tilt |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, a in ac["groups"].items():
        o = a["overall"]
        L.append(f"| {label} | {a['n']} | {fnum(o['duration_s']['mean'], 2)} | {fnum(o['f0_mean_hz']['mean'], 1)} | {fnum(o['f0_std_hz']['mean'], 1)} | "
                 f"{fnum(o['voiced_fraction']['mean'], 2)} | {fnum(o['hnr_2_4khz_db']['mean'], 2)} | {fnum(o['spectral_centroid_mean_hz']['mean'], 0)} | {fnum(o['spectral_tilt_loglog']['mean'], 2)} |")
    L.append("")
    dr = ac["duration_ratio_real"]
    L.append("Duration vs **real reference speaking rate** (speaker rate estimated from 20 real anchor utterances; expected target duration = target words / rate):\n")
    L.append("| Speaker | real anchor rate (w/s) | ref_main implied rate (w/s) | gen mean dur (s) | expected dur (s) | gen/expected |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for s, v in dr["per_speaker"].items():
        L.append(f"| {s} | {fnum(v['anchor_rate_wps'], 2)} | {fnum(v['ref_rate_wps'], 2)} | {fnum(v['gen_duration_s'], 2)} | {fnum(v['expected_duration_s'], 2)} | {fnum(v['duration_ratio'], 3)} |")
    L.append(f"| **overall** | | | {fnum(dr['overall']['gen_duration_s'], 2)} | {fnum(dr['overall']['expected_duration_s'], 2)} | **{fnum(dr['overall']['duration_ratio'], 3)}** |")
    L.append("")
    L.append(f"F0/identity descriptors, real: gen mean {fnum(ac['f0_compare']['real']['gen_mean_f0'])} Hz vs ref {fnum(ac['f0_compare']['real']['ref_mean_f0'])} Hz vs real anchors {fnum(ac['f0_compare']['real']['anchor_mean_f0'])} Hz; "
             f"gen-vs-ref F0 RMSE {fnum(ac['f0_compare']['real']['gen_vs_ref_f0_rmse'])} Hz, gen-vs-ref Pearson r {fnum(ac['f0_compare']['real']['gen_vs_ref_pearson_r'])}. "
             f"Synthetic: gen {fnum(ac['f0_compare']['synthetic']['gen_mean_f0'])} vs ref {fnum(ac['f0_compare']['synthetic']['ref_mean_f0'])} vs teacher {fnum(ac['f0_compare']['synthetic']['teacher_mean_f0'])} Hz; "
             f"gen-vs-teacher duration ratio {fnum(ac['duration_ratio_synthetic']['overall']['duration_ratio'], 3)}. "
             f"Clip count: nonfinite {ac['sanity']['n_nonfinite']}, clipped {ac['sanity']['n_clipped']}, silent {ac['sanity']['n_silent']}.\n")

    # ---------------- failures
    L.append("## 7. Failure examples (real primary)\n")
    fe = rep["failure_examples"]
    L.append("Lowest ECAPA same-speaker cosine:\n")
    L.append("| Clip | speaker | target | ECAPA | WavLM | WER | UTMOS22 |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    for r in fe.get("lowest_ecapa", [])[:8]:
        L.append(f"| {r['clip_id']} | {r['speaker_id']} | {r['target_id']} | {fnum(r.get('ecapa_same_cos'))} | {fnum(r.get('wavlm_same_cos'))} | {pct(r.get('wer'))} | {fnum(r.get('utmos22_strong'), 2)} |")
    L.append("")
    L.append("Highest WER:\n")
    L.append("| Clip | speaker | target | WER | hypothesis (truncated) |")
    L.append("|---|---|---|---:|---|")
    for r in fe.get("highest_wer", [])[:8]:
        L.append(f"| {r['clip_id']} | {r['speaker_id']} | {r['target_id']} | {pct(r.get('wer'))} | {(r.get('hypothesis') or '')[:90].replace('|', '/')} |")
    L.append("")
    L.append("Lowest UTMOS22:\n")
    L.append("| Clip | speaker | target | UTMOS22 | UTMOSv2 | ECAPA |")
    L.append("|---|---|---|---:|---:|---:|")
    for r in fe.get("lowest_utmos22", [])[:8]:
        L.append(f"| {r['clip_id']} | {r['speaker_id']} | {r['target_id']} | {fnum(r.get('utmos22_strong'), 2)} | {fnum(r.get('utmosv2'), 2)} | {fnum(r.get('ecapa_same_cos'))} |")
    L.append("")
    L.append("Per-speaker worst-identity / worst-WER clips:\n")
    for s, v in fe.get("by_speaker", {}).items():
        L.append(f"- **{s}**: lowest ECAPA {fnum(v.get('min_ecapa'))} ({v.get('min_ecapa_clip')}); mean ECAPA {fnum(v.get('mean_ecapa'))}; worst WER {pct(v.get('max_wer'))} ({v.get('max_wer_clip')}); mean WER {pct(v.get('mean_wer'))}.")
    L.append("")

    # ---------------- domain gap
    dg = rep["domain_gap"]
    L.append("## 8. Domain gap: real vs synthetic (same runtime, same targets, same code)\n")
    L.append("| Metric (ECAPA unless noted) | Real unseen speakers | Synthetic control | Real upper anchor | Synthetic upper anchor |")
    L.append("|---|---:|---:|---:|---:|")
    L.append(f"| gen-vs-ref per-clip | {fnum(dg['real']['ecapa_gen_per_clip'])} | {fnum(dg['synthetic']['ecapa_gen_per_clip'])} | {fnum(dg['real']['ecapa_anchor_same'])} (real same) | {fnum(dg['synthetic']['ecapa_anchor_same'])} (teacher) |")
    L.append(f"| gen-vs-ref centroid | {fnum(dg['real']['ecapa_gen_centroid'])} | {fnum(dg['synthetic']['ecapa_gen_centroid'])} | {fnum(dg['real']['ecapa_anchor_centroid'])} | {fnum(dg['synthetic']['ecapa_anchor_centroid'])} |")
    L.append(f"| cross-voice floor | {fnum(dg['real']['ecapa_cross_floor'])} | {fnum(dg['synthetic']['ecapa_cross_floor'])} | — | — |")
    L.append(f"| normalized similarity | {fnum(dg['real']['ecapa_normalized'])} | {fnum(dg['synthetic']['ecapa_normalized'])} | 1.0 | 1.0 |")
    L.append(f"| WavLM gen-vs-ref per-clip | {fnum(dg['real']['wavlm_gen_per_clip'])} | {fnum(dg['synthetic']['wavlm_gen_per_clip'])} | {fnum(dg['real']['wavlm_anchor_same'])} | {fnum(dg['synthetic']['wavlm_anchor_same'])} |")
    L.append(f"| WER (faster large-v3) | {pct(dg['real']['wer'])} | {pct(dg['synthetic']['wer'])} | {pct(dg['real']['wer_real_anchor_floor'])} (real floor) | {pct(dg['synthetic']['wer_teacher_ceiling'])} (teacher) |")
    L.append(f"| UTMOS22-strong | {fnum(dg['real']['utmos22'], 2)} | {fnum(dg['synthetic']['utmos22'], 2)} | {fnum(dg['real']['utmos22_real_anchor'] , 2)} (real speech) | {fnum(dg['synthetic']['utmos22_teacher'], 2)} (teacher) |")
    L.append(f"| UTMOSv2 | {fnum(dg['real']['utmosv2'], 2)} | {fnum(dg['synthetic']['utmosv2'], 2)} | {fnum(dg['real']['utmosv2_real_anchor'], 2)} | {fnum(dg['synthetic']['utmosv2_teacher'], 2)} |")
    L.append(f"| HNR 2-4k (dB) | {fnum(dg['real']['hnr_gen'], 2)} | {fnum(dg['synthetic']['hnr_gen'], 2)} | {fnum(dg['real']['hnr_real_anchor'], 2)} (real speech) | {fnum(dg['synthetic']['hnr_teacher'], 2)} (teacher) |")
    L.append(f"| duration ratio | {fnum(dg['real']['duration_ratio'])} (vs real rate) | {fnum(dg['synthetic']['duration_ratio'])} (vs teacher) | — | — |")
    L.append("")
    L.append("## 9. Caveats\n")
    for c in rep["caveats"]:
        L.append(f"- {c}")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="probe root with data/, audio/ (default /data/runs/real_speaker_probe or repo results/real_speaker_probe)")
    ap.add_argument("--out", default=None, help="output dir (default <root>/eval)")
    ap.add_argument("--cache-dir", default="/data/runs/baseline_eval/cache")
    ap.add_argument("--synth-teacher-dir", default="/data/runs/onnx_pilot_eval/teacher")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encoders", default="ecapa,wavlm")
    ap.add_argument("--asr", default="faster:large-v3", help="faster:large-v3 | openai:large-v3 | none")
    ap.add_argument("--utmos", default="utmosv2,utmos22_strong", help="utmosv2,utmos22_strong | none")
    ap.add_argument("--utmos-reps", type=int, default=5)
    ap.add_argument("--acoustic-workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tiny subset end-to-end smoke run")
    ap.add_argument("--reuse-embeddings", action="store_true")
    ap.add_argument("--fake-encoders", action="store_true", help="dev-only: deterministic random embeddings to exercise analysis code locally")
    ap.add_argument("--skip-acoustic", action="store_true")
    args = ap.parse_args()

    root = Path(args.root) if args.root else (Path("/data/runs/real_speaker_probe") if Path("/data/runs/real_speaker_probe").exists() else REPO / "results/real_speaker_probe")
    out = Path(args.out) if args.out else root / "eval"
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir)
    teacher_dir = Path(args.synth_teacher_dir)
    t_start = time.time()
    log(f"root={root} out={out} device={args.device} smoke={args.smoke}")

    inv = build_inventory(root, teacher_dir, smoke=args.smoke)
    clips = inv["clips"]
    clip_by_id = {c["clip_id"]: c for c in clips}
    by_group: dict[str, int] = {}
    for c in clips:
        by_group[c["group"]] = by_group.get(c["group"], 0) + 1
    log("inventory: " + ", ".join(f"{k}={v}" for k, v in by_group.items()))

    # ------------------------------------------------------------------ acoustic
    acoustic: dict[str, dict[str, Any]] = {}
    if not args.skip_acoustic:
        t0 = time.time()
        jobs = [(c["path"], c["text"], c["phonemes"]) for c in clips]
        with ProcessPoolExecutor(max_workers=max(1, args.acoustic_workers)) as ex:
            futs = [ex.submit(acoustic_worker, j) for j in jobs]
            done = 0
            for fut in as_completed(futs):
                p, res = fut.result()
                acoustic[p] = res
                done += 1
                if done % 100 == 0:
                    log(f"acoustic {done}/{len(jobs)}")
        log(f"acoustic done in {time.time()-t0:.1f}s")
    ac_by_id = {c["clip_id"]: acoustic.get(c["path"], {}) for c in clips}

    # ------------------------------------------------------------------ embeddings
    encoders = [e.strip() for e in args.encoders.split(",") if e.strip() and e.strip() != "none"]
    emb_by_enc: dict[str, dict[str, np.ndarray]] = {}
    emb_meta: dict[str, Any] = {}
    for enc_name in encoders:
        npz_path = out / f"embeddings_{enc_name}.npz"
        ids = [c["clip_id"] for c in clips]
        paths = [c["path"] for c in clips]
        if args.reuse_embeddings and npz_path.exists():
            z = np.load(npz_path, allow_pickle=True)
            if list(z["ids"]) == ids:
                E = z["emb"]
                emb_by_enc[enc_name] = {cid: E[i] for i, cid in enumerate(ids)}
                emb_meta[enc_name] = {"reused": True, "n": len(ids)}
                log(f"reused {enc_name} embeddings ({len(ids)})")
                continue
        if args.fake_encoders:
            dim = 192
            E = np.zeros((len(ids), dim), dtype=np.float32)
            for i, cid in enumerate(ids):
                rng = np.random.default_rng(int(hashlib.sha256(cid.encode()).hexdigest()[:8], 16))
                v = rng.standard_normal(dim).astype(np.float32)
                v[:32] *= 0.1  # weak identity signal, mostly random
                v /= np.linalg.norm(v) + 1e-9
                E[i] = v
            emb_by_enc[enc_name] = {cid: E[i] for i, cid in enumerate(ids)}
            emb_meta[enc_name] = {"fake": True, "n": len(ids)}
            log(f"FAKE {enc_name} embeddings ({len(ids)})")
            continue
        from paradee_voice import eval_metrics as em

        t0 = time.time()
        if enc_name == "ecapa":
            enc = em.EcapaEncoder(device=args.device, savedir=str(cache / "ecapa"))
        elif enc_name == "wavlm":
            enc = em.WavlmXVectorEncoder(device=args.device)
        else:
            enc = em.make_speaker_encoder(enc_name, device=args.device)
        # chunks so progress is visible; embed_files reads each file
        embeddings = []
        chunk = 80 if enc_name != "wavlm" else 40
        for i in range(0, len(paths), chunk):
            embeddings.append(enc.embed_files(paths[i:i + chunk]))
            log(f"{enc_name}: embedded {min(i+chunk, len(paths))}/{len(paths)}")
        E = np.concatenate(embeddings, axis=0) if embeddings else np.zeros((0, 192), dtype=np.float32)
        emb_by_enc[enc_name] = {cid: E[i] for i, cid in enumerate(ids)}
        np.savez_compressed(npz_path, ids=np.array(ids, dtype=object), emb=E.astype(np.float32))
        emb_meta[enc_name] = {"reused": False, "n": len(ids), "elapsed_s": round(time.time() - t0, 1)}
        log(f"{enc_name} embeddings done in {time.time()-t0:.1f}s")

    # convenience accessors
    base_enc = "ecapa" if "ecapa" in emb_by_enc else (encoders[0] if encoders else None)

    def E(enc_name: str, clip_id: str) -> np.ndarray:
        return emb_by_enc[enc_name][clip_id]

    # maps
    real_primary = [c for c in clips if c["group"] == "real_primary"]
    real_sens = [c for c in clips if c["group"] == "real_sensitivity"]
    synth_clips = [c for c in clips if c["group"] == "synth"]
    anchor_clips = [c for c in clips if c["group"] == "real_anchor"]
    teacher_clips = [c for c in clips if c["group"] == "synth_teacher"]
    real_ref_clips = [c for c in clips if c["group"] == "real_ref"]
    synth_ref_clips = [c for c in clips if c["group"] == "synth_ref"]

    real_spks = inv["real_spks"]
    sens_spks = inv["sens_spks"]
    tids = inv["tids"]
    voices = inv["voices"]
    sens_manifest_conds = sorted({c["condition"] for c in real_sens}) if real_sens else []
    # ref_main is evaluated from the primary clips for the sensitivity speakers/targets
    sens_conds = (["ref_main"] if sens_manifest_conds else []) + sens_manifest_conds
    _sens_tid_set = {c["target_id"] for c in real_sens}
    sens_tids = [t for t in tids if t in _sens_tid_set]

    # ------------------------------------------------------------------ speaker similarity
    def block_for(enc_name: str, group_clips: list[dict], refs_by_spk: dict[str, np.ndarray],
                  speakers: list[str], pairwise: bool = False) -> dict[str, Any]:
        embs: dict[str, list[np.ndarray]] = {s: [] for s in speakers}
        for c in sorted(group_clips, key=lambda x: (x["speaker_id"], str(x["target_id"]))):
            if c["speaker_id"] in embs:
                embs[c["speaker_id"]].append(E(enc_name, c["clip_id"]))
        return trial_block(embs, refs_by_spk, speakers, n_boot=args.n_boot, seed=args.seed, pairwise=pairwise)

    def refs_main(enc_name: str, speakers: list[str]) -> dict[str, np.ndarray]:
        return {s: E(enc_name, f"ref/{s}/ref_main") for s in speakers}

    def refs_cond(enc_name: str, speakers: list[str], cond: str) -> dict[str, np.ndarray]:
        return {s: E(enc_name, f"ref/{s}/{cond}") for s in speakers}

    def refs_synth(enc_name: str) -> dict[str, np.ndarray]:
        return {v: E(enc_name, f"synth_ref/{v}") for v in voices}

    # anchors block (real) & synthetic teacher block
    anchor_blocks: dict[str, dict[str, Any]] = {}
    teacher_blocks: dict[str, dict[str, Any]] = {}
    for enc_name in encoders:
        anchor_blocks[enc_name] = block_for(enc_name, anchor_clips, refs_main(enc_name, real_spks), real_spks, pairwise=True)
        teacher_blocks[enc_name] = block_for(enc_name, teacher_clips, refs_synth(enc_name), voices, pairwise=True)

    # real primary block + calibration
    real_primary_out: dict[str, Any] = {"by_encoder": {}}
    for enc_name in encoders:
        blk = block_for(enc_name, real_primary, refs_main(enc_name, real_spks), real_spks, pairwise=False)
        # extend per-speaker with real-anchor and gen-vs-anchor cosines
        anchors_emb: dict[str, list[np.ndarray]] = {s: [] for s in real_spks}
        for c in anchor_clips:
            if c["speaker_id"] in anchors_emb:
                anchors_emb[c["speaker_id"]].append(E(enc_name, c["clip_id"]))
        for s in real_spks:
            R = E(enc_name, f"ref/{s}/ref_main")
            A = np.stack(anchors_emb[s])
            Ac = em_l2(A.mean(0))
            gen_s = [E(enc_name, c["clip_id"]) for c in real_primary if c["speaker_id"] == s]
            Gc = em_l2(np.stack(gen_s).mean(0))
            blk["per_speaker"][s]["real_anchor_per_clip_mean"] = round(float(np.mean([float(np.dot(a, R)) for a in A])), 4)
            blk["per_speaker"][s]["real_anchor_centroid_cos"] = round(float(np.dot(Ac, R)), 4)
            blk["per_speaker"][s]["gen_vs_real_anchor_centroid_cos"] = round(float(np.dot(Gc, Ac)), 4)
        cal = calibrate(blk, anchor_blocks[enc_name])
        real_primary_out["by_encoder"][enc_name] = {
            "block": blk, "anchor_block": anchor_blocks[enc_name], "calibrated": cal,
        }
    real_primary_out["protocol"] = (
        "Generated target clips (20 heldout sentences per speaker) vs the single clean ~7 s reference used to clone; "
        "real anchors = 20 held-out real LibriTTS-R utterances per speaker (unseen, not reference components). "
        "Saved WAVs are 24 kHz PCM16; encoders see 16 kHz."
    )

    # synthetic control block
    synth_out: dict[str, Any] = {"by_encoder": {}}
    for enc_name in encoders:
        blk = block_for(enc_name, synth_clips, refs_synth(enc_name), voices, pairwise=False)
        cal = calibrate(blk, teacher_blocks[enc_name])
        synth_out["by_encoder"][enc_name] = {"block": blk, "anchor_block": teacher_blocks[enc_name], "calibrated": cal}
    synth_out["protocol"] = (
        "Synthetic control: same runtime, same 8 Kokoro voices as the Phase-1 compact ONNX pilot, single ref_0.wav per voice, "
        "same 20 targets. Synthetic anchor = Kokoro teacher render of the same target vs ref_0 (same single-ref protocol)."
    )

    # sensitivity
    sens_out: dict[str, Any] = {"by_condition": {}, "conditions": {}, "speakers": sens_spks}
    sens_out["conditions"] = {c["condition"]: c["kind"] for c in real_ref_clips}
    for enc_name in encoders:
        sens_out["by_condition"][enc_name] = {}
        for cond in sens_conds:
            # generated clips for this condition
            if cond == "ref_main":
                # Use the primary clips for the sensitivity speakers/targets (same synthesis).
                gen_rows = [c for c in real_primary if c["speaker_id"] in sens_spks and c["target_id"] in sens_tids]
            else:
                gen_rows = [c for c in real_sens if c["condition"] == cond]
            Rc = {s: E(enc_name, f"ref/{s}/{cond}") for s in sens_spks}
            blk_c = block_for(enc_name, gen_rows, Rc, sens_spks, pairwise=False)
            anchor_c = block_for(enc_name, [c for c in anchor_clips if c["speaker_id"] in sens_spks], Rc, sens_spks, pairwise=False)
            cal = calibrate(blk_c, anchor_c)
            # gen vs clean ref_main and anchors vs clean ref_main
            Rclean = {s: E(enc_name, f"ref/{s}/ref_main") for s in sens_spks}
            gen_clean = []
            for c in gen_rows:
                gen_clean.append(float(np.dot(E(enc_name, c["clip_id"]), Rclean[c["speaker_id"]])))
            gen_clean_cent = []
            for s in sens_spks:
                gs = [E(enc_name, c["clip_id"]) for c in gen_rows if c["speaker_id"] == s]
                if gs:
                    gen_clean_cent.append(float(np.dot(em_l2(np.stack(gs).mean(0)), Rclean[s])))
            anc_clean = []
            for c in anchor_clips:
                if c["speaker_id"] in sens_spks:
                    anc_clean.append(float(np.dot(E(enc_name, c["clip_id"]), Rclean[c["speaker_id"]])))
            sens_out["by_condition"][enc_name][cond] = {
                "n_clips": len(gen_rows),
                "block": blk_c,
                "anchor_block": anchor_c,
                "calibrated": cal,
                "gen_vs_clean_ref": {
                    "per_clip_mean": round(float(np.mean(gen_clean)), 4) if gen_clean else None,
                    "centroid_mean": round(float(np.mean(gen_clean_cent)), 4) if gen_clean_cent else None,
                },
                "real_anchor_vs_clean_ref": {"per_clip_mean": round(float(np.mean(anc_clean)), 4) if anc_clean else None},
            }

    # cross-encoder agreement
    cross_enc: dict[str, Any] = {}
    if "ecapa" in emb_by_enc and "wavlm" in emb_by_enc:
        cross_enc["real_primary_same"] = pairwise_enc_agreement(real_primary_out["by_encoder"]["ecapa"]["block"],
                                                                  real_primary_out["by_encoder"]["wavlm"]["block"])
        cross_enc["real_anchor_same"] = pairwise_enc_agreement(anchor_blocks["ecapa"], anchor_blocks["wavlm"])
        cross_enc["synthetic_gen_same"] = pairwise_enc_agreement(synth_out["by_encoder"]["ecapa"]["block"],
                                                                   synth_out["by_encoder"]["wavlm"]["block"])
        cross_enc["synthetic_teacher_anchor_same"] = pairwise_enc_agreement(teacher_blocks["ecapa"], teacher_blocks["wavlm"])

    # ------------------------------------------------------------------ ASR
    asr_clips = [c for c in clips if c["group"] in ("real_primary", "real_sensitivity", "synth", "real_anchor", "synth_teacher")]
    asr_out: dict[str, Any] = {"spec": args.asr, "groups": {}, "by_group": {}, "by_condition": {}, "hypotheses": {},
                               "group_counts": {g: sum(1 for c in asr_clips if c["group"] == g) for g in sorted({c["group"] for c in asr_clips})}}
    if args.asr != "none":
        t0 = time.time()
        asr_hyps_all, asr_elapsed = run_asr(asr_clips, args, cache)
        asr_out["elapsed_s"] = round(asr_elapsed, 1)
        # primary spec = first
        spec0 = [s.strip() for s in args.asr.split(",") if s.strip()][0]
        hyps = asr_hyps_all[spec0]
        asr_out["hypotheses"] = hyps
        asr_out["spec_used"] = spec0
        groups = {
            "real_primary (generated, 6x20)": ([c for c in real_primary], {"speaker_id"}),
            "synthetic_control (generated, 8x20)": ([c for c in synth_clips], {"speaker_id"}),
            "real_anchors (real LibriTTS-R utterances, ASR floor)": ([c for c in anchor_clips], {"speaker_id"}),
            "synthetic_teacher (Kokoro renders, ASR ceiling)": ([c for c in teacher_clips], {"speaker_id"}),
        }
        for label, (cl, by) in groups.items():
            asr_out["groups"][label] = asr_summary(cl, hyps, args.n_boot, seed=args.seed, by=tuple(by))
        # sensitivity
        if real_sens:
            asr_out["groups"]["real_sensitivity (all conditions, 4x5x5)"] = asr_summary(real_sens, hyps, args.n_boot, seed=args.seed, by=("condition",))
            asr_out["by_condition"] = asr_out["groups"]["real_sensitivity (all conditions, 4x5x5)"].get("by_condition", {})
        # per-group hypotheses mapping keyed by clip id
        asr_out["by_group"] = {g: [c["clip_id"] for c in asr_clips if c["group"] == g] for g in sorted({c["group"] for c in asr_clips})}
        log(f"ASR section done in {time.time()-t0:.1f}s")
    else:
        asr_out["note"] = "ASR skipped (--asr none)"

    # ------------------------------------------------------------------ UTMOS
    utmos_clips = [c for c in clips if c["group"] in ("real_primary", "real_sensitivity", "synth", "real_anchor", "real_ref", "synth_ref", "synth_teacher")]
    utmos_out: dict[str, Any] = {"groups": {}, "scores": {}, "elapsed_s": {}}
    if args.utmos != "none":
        t0 = time.time()
        utmos_scores, utmos_times = run_utmos(utmos_clips, args, cache)
        utmos_out["elapsed_s"] = utmos_times
        utmos_out["scores"] = utmos_scores
        group_clips = {
            "real_primary": real_primary,
            "real_sensitivity": real_sens,
            "synthetic_control": synth_clips,
            "real_anchors (real speech)": anchor_clips,
            "real_reference_clips (clean ~7 s)": [c for c in real_ref_clips if c["condition"] == "ref_main"],
            "real_reference_clips (all conditions)": real_ref_clips,
            "synthetic_teacher": teacher_clips,
            "synthetic_reference_clips": synth_ref_clips,
        }
        for label, cl in group_clips.items():
            if not cl:
                continue
            item: dict[str, Any] = {"n": len(cl)}
            for name, sc in utmos_scores.items():
                item[name] = utmos_summary(cl, sc, args.n_boot, seed=args.seed, by=("speaker_id", "condition"))
            utmos_out["groups"][label] = item
        if real_sens:
            item = {"n": len(real_sens)}
            for name, sc in utmos_scores.items():
                item[name] = utmos_summary(real_sens, sc, args.n_boot, seed=args.seed, by=("condition",))
            utmos_out["groups"]["real_sensitivity (by condition)"] = item
        log(f"UTMOS section done in {time.time()-t0:.1f}s")
    else:
        utmos_out["note"] = "UTMOS skipped (--utmos none)"

    # ------------------------------------------------------------------ acoustic summaries
    def ac_stats(ids: list[str], keys: list[str]) -> dict[str, Any]:
        out = {}
        for k in keys:
            vals = [ac_by_id[i].get(k) for i in ids if ac_by_id.get(i)]
            out[k] = mean_ci([v for v in vals if v is not None], n_boot=args.n_boot, seed=args.seed)
        return out

    ac_keys = ["duration_s", "f0_mean_hz", "f0_std_hz", "voiced_fraction", "hnr_2_4khz_db", "hnr_1_9khz_db",
               "spectral_centroid_mean_hz", "spectral_rolloff85_mean_hz", "spectral_flatness_mean", "spectral_tilt_loglog",
               "energy_db_mean", "silence_frac", "clipping_frac_ge_0.99", "words_per_min"]
    ac_groups_clips = {
        "real_primary": real_primary,
        "real_anchors (real speech)": anchor_clips,
        "real_reference_clips (clean ~7 s)": [c for c in real_ref_clips if c["condition"] == "ref_main"],
        "real_reference_clips (all conditions)": real_ref_clips,
        "synthetic_control": synth_clips,
        "synthetic_teacher": teacher_clips,
        "synthetic_reference_clips": synth_ref_clips,
    }
    ac_groups = {}
    for label, cl in ac_groups_clips.items():
        if cl:
            ac_groups[label] = {"n": len(cl), "overall": ac_stats([c["clip_id"] for c in cl], ac_keys)}
    # per-speaker real primary + anchors acoustic
    ac_per_spk = {}
    for s in real_spks:
        g = [c for c in real_primary if c["speaker_id"] == s]
        a = [c for c in anchor_clips if c["speaker_id"] == s]
        r = [c for c in real_ref_clips if c["speaker_id"] == s and c["condition"] == "ref_main"]
        ac_per_spk[s] = {
            "gen": {k: mean_ci([ac_by_id[c["clip_id"]].get(k) for c in g], n_boot=args.n_boot, seed=args.seed) for k in
                    ["duration_s", "f0_mean_hz", "f0_std_hz", "hnr_2_4khz_db", "spectral_centroid_mean_hz"]},
            "anchor": {k: mean_ci([ac_by_id[c["clip_id"]].get(k) for c in a], n_boot=args.n_boot, seed=args.seed) for k in
                       ["duration_s", "f0_mean_hz", "f0_std_hz", "hnr_2_4khz_db", "spectral_centroid_mean_hz"]},
            "ref_main": {k: mean_ci([ac_by_id[c["clip_id"]].get(k) for c in r], n_boot=args.n_boot, seed=args.seed) for k in
                         ["duration_s", "f0_mean_hz", "f0_std_hz", "hnr_2_4khz_db", "spectral_centroid_mean_hz"]},
        }

    # duration ratio real (vs reference speaking rate) and synthetic (vs teacher)
    ref_main_by_spk = {s: next((c for c in real_ref_clips if c["speaker_id"] == s and c["condition"] == "ref_main"), None) for s in real_spks}
    anchor_by_spk = {s: sorted([c for c in anchor_clips if c["speaker_id"] == s], key=lambda x: x["target_index"]) for s in real_spks}
    gen_by_spk = {s: sorted([c for c in real_primary if c["speaker_id"] == s], key=lambda x: x["target_index"]) for s in real_spks}
    dr_per_spk = {}
    for s in real_spks:
        anc = anchor_by_spk[s]
        words = sum(len(c["text"].split()) for c in anc)
        dur = sum(float(ac_by_id[c["clip_id"]].get("duration_s", 0.0)) for c in anc)
        rate = words / dur if dur > 0 else float("nan")
        refc = ref_main_by_spk[s]
        ref_dur = float(ac_by_id[refc["clip_id"]].get("duration_s", 0.0)) if refc else float("nan")
        ref_words = len(refc["text"].split()) if refc else 0
        ref_rate = ref_words / ref_dur if ref_dur > 0 else float("nan")
        g = gen_by_spk[s]
        gen_dur = float(np.mean([ac_by_id[c["clip_id"]].get("duration_s", np.nan) for c in g]))
        exp_dur = float(np.mean([c["n_words"] / rate for c in g])) if rate > 0 else float("nan")
        ratios = [ac_by_id[c["clip_id"]].get("duration_s", np.nan) / (c["n_words"] / rate) if rate > 0 else np.nan for c in g]
        dr_per_spk[s] = {
            "anchor_rate_wps": round(rate, 3), "ref_rate_wps": round(ref_rate, 3),
            "gen_duration_s": round(gen_dur, 3), "expected_duration_s": round(exp_dur, 3),
            "duration_ratio": round(gen_dur / exp_dur, 3) if exp_dur else None,
            "per_clip_ratio_mean": round(float(np.nanmean(ratios)), 3),
            "per_clip_ratio_std": round(float(np.nanstd(ratios)), 3),
            "gen_words_per_min": round(float(np.nanmean([ac_by_id[c["clip_id"]].get("words_per_min", np.nan) for c in g])), 1),
        }
    dr_overall = {
        "gen_duration_s": round(float(np.mean([v["gen_duration_s"] for v in dr_per_spk.values()])), 3),
        "expected_duration_s": round(float(np.mean([v["expected_duration_s"] for v in dr_per_spk.values()])), 3),
        "duration_ratio": round(float(np.mean([v["duration_ratio"] for v in dr_per_spk.values() if v["duration_ratio"]])), 3),
    }
    # synthetic duration ratio vs teacher
    synth_voice_by = {v: sorted([c for c in synth_clips if c["speaker_id"] == v], key=lambda x: x["target_index"]) for v in voices}
    teach_by = {v: sorted([c for c in teacher_clips if c["speaker_id"] == v], key=lambda x: x["target_index"]) for v in voices}
    sdr = {}
    for v in voices:
        g = synth_voice_by.get(v, [])
        t = teach_by.get(v, [])
        if not g or not t:
            continue
        gd = [ac_by_id[c["clip_id"]].get("duration_s", np.nan) for c in g]
        # match by target_index
        tmap = {c["target_index"]: ac_by_id[c["clip_id"]].get("duration_s", np.nan) for c in t}
        td = [tmap.get(c["target_index"], np.nan) for c in g]
        ratios = [a / b if b and np.isfinite(b) and b > 0 else np.nan for a, b in zip(gd, td)]
        sdr[v] = {
            "gen_duration_s": round(float(np.nanmean(gd)), 3), "teacher_duration_s": round(float(np.nanmean(td)), 3),
            "duration_ratio": round(float(np.nanmean(ratios)), 3),
        }
    dr_synth = {
        "per_speaker": sdr,
        "overall": {
            "gen_duration_s": round(float(np.mean([v["gen_duration_s"] for v in sdr.values()])), 3) if sdr else None,
            "teacher_duration_s": round(float(np.mean([v["teacher_duration_s"] for v in sdr.values()])), 3) if sdr else None,
            "duration_ratio": round(float(np.mean([v["duration_ratio"] for v in sdr.values()])), 3) if sdr else None,
        },
    }

    # F0 comparisons
    def spk_mean_f0(clips_: list[dict], spk: str) -> float:
        vals = [ac_by_id[c["clip_id"]].get("f0_mean_hz") for c in clips_ if c["speaker_id"] == spk]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    def f0_compare(gen_cl, ref_cl, anc_cl, speakers: list[str], teacher_cl: list[dict] | None = None) -> dict[str, Any]:
        g = np.array([spk_mean_f0(gen_cl, s) for s in speakers])
        r = np.array([spk_mean_f0(ref_cl, s) for s in speakers])
        ok = np.isfinite(g) & np.isfinite(r)
        out: dict[str, Any] = {
            "gen_mean_f0": round(float(np.nanmean(g)), 2),
            "ref_mean_f0": round(float(np.nanmean(r)), 2),
            "gen_vs_ref_f0_rmse": round(float(np.sqrt(np.nanmean((g - r) ** 2))), 2) if ok.any() else None,
            "gen_vs_ref_mean_abs_delta": round(float(np.nanmean(np.abs(g - r))), 2) if ok.any() else None,
            "gen_vs_ref_pearson_r": round(float(np.corrcoef(g[ok], r[ok])[0, 1]), 3) if ok.sum() > 2 and np.std(g[ok]) > 0 and np.std(r[ok]) > 0 else None,
            "per_speaker": {s: {"gen": None if not np.isfinite(g[i]) else round(float(g[i]), 1),
                                "ref": None if not np.isfinite(r[i]) else round(float(r[i]), 1)} for i, s in enumerate(speakers)},
        }
        if anc_cl is not None:
            a = np.array([spk_mean_f0(anc_cl, s) for s in speakers])
            out["anchor_mean_f0"] = round(float(np.nanmean(a)), 2)
            ok2 = np.isfinite(g) & np.isfinite(a)
            out["gen_vs_anchor_f0_rmse"] = round(float(np.sqrt(np.nanmean((g - a) ** 2))), 2) if ok2.any() else None
            out["gen_vs_anchor_mean_abs_delta"] = round(float(np.nanmean(np.abs(g - a))), 2) if ok2.any() else None
            out["gen_vs_anchor_pearson_r"] = round(float(np.corrcoef(g[ok2], a[ok2])[0, 1]), 3) if ok2.sum() > 2 and np.std(g[ok2]) > 0 and np.std(a[ok2]) > 0 else None
            for i, s in enumerate(speakers):
                out["per_speaker"][s]["anchor"] = None if not np.isfinite(a[i]) else round(float(a[i]), 1)
        if teacher_cl is not None:
            t = np.array([spk_mean_f0(teacher_cl, s) for s in speakers])
            out["teacher_mean_f0"] = round(float(np.nanmean(t)), 2)
            ok3 = np.isfinite(g) & np.isfinite(t)
            out["gen_vs_teacher_f0_rmse"] = round(float(np.sqrt(np.nanmean((g - t) ** 2))), 2) if ok3.any() else None
            for i, s in enumerate(speakers):
                out["per_speaker"][s]["teacher"] = None if not np.isfinite(t[i]) else round(float(t[i]), 1)
        return out

    f0_compare_real = f0_compare(real_primary, [c for c in real_ref_clips if c["condition"] == "ref_main"], anchor_clips, real_spks)
    f0_compare_synth = f0_compare(synth_clips, synth_ref_clips, None, voices, teacher_cl=teacher_clips)

    # sanity counts across all generated clips
    gen_all = real_primary + real_sens + synth_clips
    sanity = {
        "n_generated": len(gen_all),
        "n_nonfinite": int(sum(1 for c in gen_all if ac_by_id.get(c["clip_id"], {}).get("nonfinite"))),
        "n_clipped": int(sum(1 for c in gen_all if (ac_by_id.get(c["clip_id"], {}).get("clipping_frac_ge_0.99") or 0) > 0)),
        "n_silent": int(sum(1 for c in gen_all if ac_by_id.get(c["clip_id"], {}).get("silent"))),
        "max_peak": round(float(max([ac_by_id.get(c["clip_id"], {}).get("peak", 0.0) or 0.0 for c in gen_all])), 4),
        "min_duration_s": round(float(min([ac_by_id.get(c["clip_id"], {}).get("duration_s", 1e9) for c in gen_all])), 3),
        "max_duration_s": round(float(max([ac_by_id.get(c["clip_id"], {}).get("duration_s", 0.0) for c in gen_all])), 3),
    }

    # ------------------------------------------------------------------ per-clip table + failure examples
    # same-speaker cosine per clip
    same_cos: dict[str, dict[str, float]] = {enc: {} for enc in encoders}
    clean_cos: dict[str, dict[str, float]] = {enc: {} for enc in encoders}
    for enc_name in encoders:
        for c in clips:
            g = c["group"]
            if g == "real_primary":
                ref_id = f"ref/{c['speaker_id']}/ref_main"
                same_cos[enc_name][c["clip_id"]] = float(np.dot(E(enc_name, c["clip_id"]), E(enc_name, ref_id)))
                clean_cos[enc_name][c["clip_id"]] = same_cos[enc_name][c["clip_id"]]
            elif g == "real_sensitivity":
                same_cos[enc_name][c["clip_id"]] = float(np.dot(E(enc_name, c["clip_id"]), E(enc_name, f"ref/{c['speaker_id']}/{c['condition']}")))
                clean_cos[enc_name][c["clip_id"]] = float(np.dot(E(enc_name, c["clip_id"]), E(enc_name, f"ref/{c['speaker_id']}/ref_main")))
            elif g == "synth":
                same_cos[enc_name][c["clip_id"]] = float(np.dot(E(enc_name, c["clip_id"]), E(enc_name, f"synth_ref/{c['speaker_id']}")))
                clean_cos[enc_name][c["clip_id"]] = same_cos[enc_name][c["clip_id"]]
            elif g == "real_anchor":
                same_cos[enc_name][c["clip_id"]] = float(np.dot(E(enc_name, c["clip_id"]), E(enc_name, f"ref/{c['speaker_id']}/ref_main")))
            elif g == "synth_teacher":
                same_cos[enc_name][c["clip_id"]] = float(np.dot(E(enc_name, c["clip_id"]), E(enc_name, f"synth_ref/{c['speaker_id']}")))

    # asr per-clip map (spec0)
    asr_pc: dict[str, dict[str, Any]] = {}
    if asr_out.get("hypotheses"):
        from paradee_voice import eval_metrics as em
        spec0 = asr_out["spec_used"]
        hyp = asr_out["hypotheses"]
        # find matching clip group texts
        rows = [c for c in asr_clips if c["clip_id"] in hyp]
        refs = [c["text"] for c in rows]
        hyps = [hyp[c["clip_id"]] for c in rows]
        edits = em.per_utterance_edits(refs, hyps)
        for i, c in enumerate(rows):
            wr = edits["word_ref"][i]
            asr_pc[c["clip_id"]] = {
                "hypothesis": hyps[i],
                "wer": round(float(edits["word_edits"][i] / wr), 4) if wr else None,
                "cer": round(float(edits["char_edits"][i] / max(edits["char_ref"][i], 1.0)), 4),
            }
    utmos_pc: dict[str, dict[str, float]] = {}
    for name, sc in utmos_out.get("scores", {}).items():
        for cid, v in sc.items():
            utmos_pc.setdefault(cid, {})[name] = v

    per_clip_rows = []
    for c in clips:
        cid = c["clip_id"]
        ac = ac_by_id.get(cid, {})
        row = {
            "clip_id": cid, "group": c["group"], "domain": c["domain"], "speaker_id": c["speaker_id"],
            "target_id": c["target_id"], "condition": c["condition"], "target_index": c["target_index"],
            "kind": c["kind"], "text": c["text"], "n_words": c["n_words"],
            "duration_s": ac.get("duration_s"), "f0_mean_hz": ac.get("f0_mean_hz"), "f0_std_hz": ac.get("f0_std_hz"),
            "voiced_fraction": ac.get("voiced_fraction"), "hnr_2_4khz_db": ac.get("hnr_2_4khz_db"),
            "hnr_1_9khz_db": ac.get("hnr_1_9khz_db"), "spectral_centroid_mean_hz": ac.get("spectral_centroid_mean_hz"),
            "spectral_tilt_loglog": ac.get("spectral_tilt_loglog"), "peak": ac.get("peak"),
            "clipping_frac_ge_0.99": ac.get("clipping_frac_ge_0.99"), "nonfinite": ac.get("nonfinite"),
            "wer": asr_pc.get(cid, {}).get("wer"), "cer": asr_pc.get(cid, {}).get("cer"),
            "hypothesis": asr_pc.get(cid, {}).get("hypothesis"),
        }
        for enc_name in encoders:
            row[f"{enc_name}_same_cos"] = round(same_cos[enc_name][cid], 4) if cid in same_cos[enc_name] else None
            if cid in clean_cos[enc_name] and c["group"] == "real_sensitivity":
                row[f"{enc_name}_same_clean_cos"] = round(clean_cos[enc_name][cid], 4)
        for name, v in utmos_pc.get(cid, {}).items():
            row[name] = v
        per_clip_rows.append(row)
    (out / "per_clip.jsonl").write_text("\n".join(json.dumps(jsonable(r)) for r in per_clip_rows) + "\n")
    if asr_out.get("hypotheses"):
        (out / "hypotheses.jsonl").write_text("\n".join(
            json.dumps({"clip_id": cid, "hypothesis": h}) for cid, h in sorted(asr_out["hypotheses"].items())) + "\n")

    pc_by_id = {r["clip_id"]: r for r in per_clip_rows}
    real_pc = [r for r in per_clip_rows if r["group"] == "real_primary"]
    ecapa_key = "ecapa_same_cos" if "ecapa" in encoders else (f"{encoders[0]}_same_cos" if encoders else None)

    def sort_key_low(k: str):
        return lambda r: (r.get(k) if r.get(k) is not None else 1e9)

    failure = {}
    if ecapa_key:
        failure["lowest_ecapa"] = sorted(real_pc, key=sort_key_low(ecapa_key))[:12]
    failure["highest_wer"] = sorted([r for r in real_pc if r.get("wer") is not None], key=lambda r: -r["wer"])[:12]
    if "utmos22_strong" in utmos_out.get("scores", {}):
        failure["lowest_utmos22"] = sorted([r for r in real_pc if r.get("utmos22_strong") is not None], key=lambda r: r["utmos22_strong"])[:12]
    if "utmosv2" in utmos_out.get("scores", {}):
        failure["lowest_utmosv2"] = sorted([r for r in real_pc if r.get("utmosv2") is not None], key=lambda r: r["utmosv2"])[:12]
    by_spk_fail = {}
    for s in real_spks:
        rs = [r for r in real_pc if r["speaker_id"] == s]
        if not rs:
            continue
        d: dict[str, Any] = {}
        if ecapa_key:
            mn = min(rs, key=sort_key_low(ecapa_key))
            d["min_ecapa"] = mn.get(ecapa_key)
            d["min_ecapa_clip"] = mn["clip_id"]
            d["mean_ecapa"] = round(float(np.mean([r[ecapa_key] for r in rs if r.get(ecapa_key) is not None])), 4)
        wr = [r for r in rs if r.get("wer") is not None]
        if wr:
            mx = max(wr, key=lambda r: r["wer"])
            d["max_wer"] = mx["wer"]
            d["max_wer_clip"] = mx["clip_id"]
            d["mean_wer"] = round(float(np.mean([r["wer"] for r in wr])), 4)
        if "utmos22_strong" in utmos_out.get("scores", {}):
            us = [r for r in rs if r.get("utmos22_strong") is not None]
            if us:
                d["mean_utmos22"] = round(float(np.mean([r["utmos22_strong"] for r in us])), 3)
                d["min_utmos22"] = min(r["utmos22_strong"] for r in us)
        by_spk_fail[s] = d
    failure["by_speaker"] = by_spk_fail
    # catastrophic counts
    catastrophic = {
        "wer_ge_0.5": sum(1 for r in real_pc if (r.get("wer") or 0) >= 0.5),
        "wer_ge_1.0": sum(1 for r in real_pc if (r.get("wer") or 0) >= 1.0),
        "empty_hypothesis": sum(1 for r in real_pc if r.get("hypothesis") is not None and not str(r.get("hypothesis")).strip()),
        "ecapa_below_real_diff_mean": sum(
            1 for r in real_pc if ecapa_key and r.get(ecapa_key) is not None
            and r[ecapa_key] < (real_primary_out["by_encoder"]["ecapa"]["calibrated"]["real_anchor_diff_mean"]
                                if "ecapa" in real_primary_out["by_encoder"] else 0.0)
        ),
    }
    failure["catastrophic_counts"] = catastrophic
    (out / "failure_examples.json").write_text(json.dumps(jsonable(failure), indent=2) + "\n")

    # ------------------------------------------------------------------ domain gap
    def enc_summary(enc_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if enc_name in real_primary_out["by_encoder"]:
            rb = real_primary_out["by_encoder"][enc_name]
            sb = synth_out["by_encoder"][enc_name]
            return rb, sb
        return {}, {}

    def utm_group_mean(group: str, name: str) -> float | None:
        g = utmos_out["groups"].get(group)
        if not g or name not in g:
            return None
        return g[name]["overall"]["mean"]

    real_dg: dict[str, Any] = {}
    syn_dg: dict[str, Any] = {}
    for enc_name in encoders:
        rb, sb = enc_summary(enc_name)
        if not rb:
            continue
        real_dg[f"{enc_name}_gen_per_clip"] = rb["block"]["overall"]["same_per_clip_mean"]
        real_dg[f"{enc_name}_gen_centroid"] = rb["block"]["overall"]["same_centroid_mean"]
        real_dg[f"{enc_name}_anchor_same"] = rb["anchor_block"]["overall"]["same_per_clip_mean"]
        real_dg[f"{enc_name}_anchor_centroid"] = rb["anchor_block"]["overall"]["same_centroid_mean"]
        real_dg[f"{enc_name}_cross_floor"] = rb["block"]["overall"]["diff_per_clip_mean"]
        real_dg[f"{enc_name}_normalized"] = rb["calibrated"]["normalized_similarity_per_clip"]
        syn_dg[f"{enc_name}_gen_per_clip"] = sb["block"]["overall"]["same_per_clip_mean"]
        syn_dg[f"{enc_name}_gen_centroid"] = sb["block"]["overall"]["same_centroid_mean"]
        syn_dg[f"{enc_name}_anchor_same"] = sb["anchor_block"]["overall"]["same_per_clip_mean"]
        syn_dg[f"{enc_name}_anchor_centroid"] = sb["anchor_block"]["overall"]["same_centroid_mean"]
        syn_dg[f"{enc_name}_cross_floor"] = sb["block"]["overall"]["diff_per_clip_mean"]
        syn_dg[f"{enc_name}_normalized"] = sb["calibrated"]["normalized_similarity_per_clip"]

    def asr_group_wer(label: str) -> float | None:
        for k, v in asr_out["groups"].items():
            if k.startswith(label):
                return v["overall"]["wer"]
        return None

    domain_gap = {
        "real": {
            **real_dg,
            "wer": asr_group_wer("real_primary"),
            "wer_real_anchor_floor": asr_group_wer("real_anchors"),
            "utmos22": utm_group_mean("real_primary", "utmos22_strong"),
            "utmos22_real_anchor": utm_group_mean("real_anchors (real speech)", "utmos22_strong"),
            "utmosv2": utm_group_mean("real_primary", "utmosv2"),
            "utmosv2_real_anchor": utm_group_mean("real_anchors (real speech)", "utmosv2"),
            "hnr_gen": ac_groups["real_primary"]["overall"]["hnr_2_4khz_db"]["mean"],
            "hnr_real_anchor": ac_groups["real_anchors (real speech)"]["overall"]["hnr_2_4khz_db"]["mean"],
            "duration_ratio": dr_overall["duration_ratio"],
        },
        "synthetic": {
            **syn_dg,
            "wer": asr_group_wer("synthetic_control"),
            "wer_teacher_ceiling": asr_group_wer("synthetic_teacher"),
            "utmos22": utm_group_mean("synthetic_control", "utmos22_strong"),
            "utmos22_teacher": utm_group_mean("synthetic_teacher", "utmos22_strong"),
            "utmosv2": utm_group_mean("synthetic_control", "utmosv2"),
            "utmosv2_teacher": utm_group_mean("synthetic_teacher", "utmosv2"),
            "hnr_gen": ac_groups["synthetic_control"]["overall"]["hnr_2_4khz_db"]["mean"],
            "hnr_teacher": ac_groups["synthetic_teacher"]["overall"]["hnr_2_4khz_db"]["mean"],
            "duration_ratio": dr_synth["overall"]["duration_ratio"],
        },
    }

    # ------------------------------------------------------------------ assemble report
    caveats = [
        "Only 6 unseen speakers from one corpus (LibriTTS-R dev.clean; read US-English audiobook speech, 24 kHz). Accent diversity, spontaneous speech, telephony/noisy channels and non-English speakers are not covered.",
        "The cloning reference is a single clean 6.9-7.2 s utterance per speaker (the offline runtime's enrolment protocol). Phase-1 synthetic results averaged 5 reference clips; the synthetic control here also uses a single ref_0 so real/synthetic are comparable, and the published 5-ref numbers are quoted separately.",
        "Real anchors are 20 held-out utterances per speaker from the same corpus (same speaker, different sentences, same recording conditions). They are an upper reference for identity, not a ceiling on what a TTS model can achieve; real recordings include room/channel variation that generated audio does not.",
        "ECAPA/WavLM are VoxCeleb-trained, evaluation-only encoders. Raw cosine similarities are encoder- and protocol-specific; always read them against the same-encoder anchors from the same protocol. WavLM scores are systematically higher than ECAPA.",
        "Whisper WER is computed on the raw normalised transcript (lowercase; non-alphanumeric to space; digits kept). Target sentences come from upstream heldout_200 (WikiText-derived, research-only prompts) and include numbers/proper nouns; real-text anchors and teacher renders are scored with the same normalisation so the relative comparison is meaningful.",
        "UTMOS22-strong / UTMOSv2 are learned naturalness proxies trained on real speech; they can be fooled by clean synthetic speech and do not measure speaker similarity or expressiveness. Real-speech anchors provide the in-domain reference.",
        "No human MOS/listening was performed. This is a research external-validity probe, not a release evaluation; cloned real-speaker outputs are research artifacts.",
        "LibriTTS-R is CC BY 4.0, derived from LibriVox public-domain audiobooks. Readers did not give explicit consent to voice cloning; outputs must not be released or attributed to the speakers. Speaker names are LibriVox reader names from LibriSpeech SPEAKERS.TXT.",
    ]
    report: dict[str, Any] = {
        "meta": {
            "schema": "paradee-voice/real-speaker-probe-eval/v1",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hostname": platform.node(),
            "device": args.device,
            "python": platform.python_version(),
            "elapsed_s": round(time.time() - t_start, 1),
            "root": str(root),
            "smoke": bool(args.smoke),
            "encoders": encoders,
            "embeddings": emb_meta,
            "fake_encoders": bool(args.fake_encoders),
            "asr": args.asr,
            "utmos": args.utmos,
            "utmos_reps": args.utmos_reps,
            "acoustic_workers": args.acoustic_workers,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "files": {
                "probe_manifest": str(root / "data/probe_manifest.jsonl"),
                "dataset_provenance": str(root / "data/dataset_provenance.json"),
                "synthesis_report": str(root / "synthesis_report.json"),
                "real_anchor_manifest": str(root / "data/real_anchor_manifest.jsonl"),
                "synth_teacher_dir": str(teacher_dir),
                "cache_dir": str(cache),
            },
        },
        "settings": {
            "speaker_gender": {s["speaker_id"]: s["gender"] for s in inv["prov"]["speakers"]},
            "speaker_name": {s["speaker_id"]: s["name"] for s in inv["prov"]["speakers"]},
            "synth_split": {v: inv["prov_synth"][v]["split"] for v in voices},
            "target_sentences": tids,
            "sensitivity_conditions": sens_conds,
            "sensitivity_speakers": sens_spks,
            "sensitivity_targets": sens_tids,
            "reference_lengths_s": {s: {k: v["duration_s"] for k, v in inv["prov_spk"][s]["refs"].items()} for s in real_spks},
        },
        "inventory": {"n_clips": len(clips), "by_group": by_group},
        "anchors": {
            "real": {
                "definition": "20 held-out real LibriTTS-R utterances per speaker vs the speaker's clean ~7 s reference (trial) and real same/different speaker pairwise.",
                "by_encoder": anchor_blocks,
            },
            "synthetic": {
                "definition": "Kokoro-82M teacher render of each target sentence vs the voice's ref_0 (single-reference protocol) and teacher pairwise.",
                "by_encoder": teacher_blocks,
            },
        },
        "speaker_similarity": {
            "real_primary": real_primary_out,
            "synthetic_control": synth_out,
            "real_sensitivity": sens_out,
            "cross_encoder": cross_enc,
            "published_phase1": PHASE1_PUBLISHED,
        },
        "asr": asr_out,
        "utmos": utmos_out,
        "acoustic": {
            "groups": ac_groups,
            "per_speaker_real": ac_per_spk,
            "duration_ratio_real": {"per_speaker": dr_per_spk, "overall": dr_overall},
            "duration_ratio_synthetic": dr_synth,
            "f0_compare": {"real": f0_compare_real, "synthetic": f0_compare_synth},
            "sanity": sanity,
        },
        "failure_examples": failure,
        "domain_gap": domain_gap,
        "caveats": caveats,
    }
    report = jsonable(report)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    try:
        md = build_markdown(report)
        (out / "report.md").write_text(md + "\n")
        log(f"wrote {out/'report.md'}")
    except Exception:
        log("markdown generation failed:\n" + traceback.format_exc())
    log(f"done in {time.time()-t_start:.1f}s; wrote {out/'report.json'}")
    # concise console summary
    try:
        for enc_name in encoders:
            if enc_name in real_primary_out["by_encoder"]:
                rb = real_primary_out["by_encoder"][enc_name]
                sb = synth_out["by_encoder"][enc_name]
                log(f"{enc_name}: real gen-vs-ref {rb['block']['overall']['same_per_clip_mean']} (anchor {rb['anchor_block']['overall']['same_per_clip_mean']}, cross {rb['block']['overall']['diff_per_clip_mean']}, norm {rb['calibrated']['normalized_similarity_per_clip']}) | "
                    f"synth gen-vs-ref {sb['block']['overall']['same_per_clip_mean']} (teacher {sb['anchor_block']['overall']['same_per_clip_mean']}, cross {sb['block']['overall']['diff_per_clip_mean']}, norm {sb['calibrated']['normalized_similarity_per_clip']})")
        for k, v in asr_out["groups"].items():
            log(f"ASR {k}: WER {v['overall']['wer']:.4f} CER {v['overall']['cer']:.4f} (n={v['n']})")
        for k, v in utmos_out["groups"].items():
            parts = []
            for nm in ("utmos22_strong", "utmosv2"):
                if nm in v and isinstance(v[nm], dict) and "overall" in v[nm]:
                    parts.append(f"{nm}={v[nm]['overall']['mean']:.2f}")
            if parts:
                log(f"UTMOS {k}: " + ", ".join(parts))
    except Exception:
        pass
    return 0


def em_l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


if __name__ == "__main__":
    raise SystemExit(main())
