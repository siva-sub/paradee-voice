#!/usr/bin/env python3
"""Generic, calibrated evaluation suite for Paradee Voice model outputs.

Inputs: a directory of WAVs + a JSONL manifest of rows
``{id, text, speaker_id, split, [phonemes], [audio]}``. Rows are keyed
internally by ``(speaker_id, id)``, so the same sentence ids may be reused
across speakers (as in the 200 held-out sentences rendered in 4 voices);
ids must be unique within a speaker.

Outputs (in ``--out``): ``report.json`` (all numbers + per-utterance summary),
``report.md`` (tables + caveats), ``hypotheses.jsonl``, cached embeddings.

Computed evidence
-----------------
* audio sanity: missing/unreadable files, sample rates, NaN/Inf, silence,
  clipping, peak/RMS
* acoustic diagnostics: duration, F0 mean/std/voiced fraction (librosa.pyin),
  energy, leading/trailing silence, words/min, phonemes/s, HNR 2-4 kHz (buzz;
  upstream ``harm_loss`` definition) and 1-9 kHz bands
* speaker-similarity anchors with SpeechBrain ECAPA (primary, Apache-2.0) and
  optionally WavLM-Base-Plus X-Vector (secondary encoder):
    - student self-anchors: same-voice cross-sentence (centroid protocol and
      pairwise protocol) vs cross-voice, ROC-AUC / EER, Platt calibration
      fitted on leave-one-out anchor-reference pairs and checked on targets
    - optional teacher anchors (Kokoro reference clips) and student-vs-teacher
      cross-model similarity, normalized against student and teacher anchors
    - optional cross-draw same-sentence anchors (stochasticity ceiling)
    - cross-encoder agreement
* optional log-mel DTW vs a teacher reference set (upstream ``common.py``
  front-end, same sentence / same voice)
* optional UTMOSv2 and/or UTMOS22-strong naturalness scores
* optional Whisper WER/CER (faster-whisper or openai-whisper), paired
  bootstrap comparisons between runs on common utterances, plus optional
  teacher-reference ASR/UTMOS sanity checks and student-vs-teacher paired WER
* optional student draw-2 stochasticity checks (acoustic, UTMOS, ASR, ECAPA)

Raw ECAPA/WavLM cosine similarity is encoder-specific and pair-type-specific:
always report it with the anchors from the same encoder. The model-agnostic
interface means later pilot checkpoints only need their WAVs and manifest in
the same layout; no code changes are required.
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from paradee_voice import eval_metrics as em  # noqa: E402

SR = em.SR
HARNESS_VERSION = "eval_suite.py v1.0 (2026-12-15)"


# ---------------------------------------------------------------------------
# Logging / JSON helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(f"[eval_suite {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _finite(v: Any) -> bool:
    try:
        return v is not None and np.isfinite(float(v))
    except Exception:
        return False


def _version_or_none(modname: str) -> str | None:
    try:
        import importlib

        m = importlib.import_module(modname)
        return str(getattr(m, "__version__", "unknown"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Manifest / audio resolution
# ---------------------------------------------------------------------------


def row_key(r: dict[str, Any]) -> str:
    """Unique internal key: (speaker_id, id)."""
    return f"{r['speaker_id']}::{r['id']}"


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_manifest(
    path: str | Path,
    split: str | None = None,
    limit_per_speaker: int | None = None,
) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    if split:
        rows = [r for r in rows if r.get("split", "test") == split]
    for r in rows:
        r.setdefault("split", "test")
        if "id" not in r:
            raise ValueError(f"manifest row missing 'id': {r}")
        r.setdefault("speaker_id", "default")
        if "text" not in r:
            r["text"] = ""
    # validate uniqueness within speaker
    seen: set[str] = set()
    for r in rows:
        k = row_key(r)
        if k in seen:
            raise ValueError(f"duplicate (speaker_id, id) in manifest: {k}")
        seen.add(k)
    if limit_per_speaker:
        counts: dict[str, int] = {}
        kept = []
        for r in rows:
            spk = str(r["speaker_id"])
            if counts.get(spk, 0) < int(limit_per_speaker):
                kept.append(r)
                counts[spk] = counts.get(spk, 0) + 1
        rows = kept
    return rows


def resolve_audio(row: dict[str, Any], audio_dir: str | Path) -> Path:
    base = Path(audio_dir)
    cands = []
    if row.get("audio"):
        p = Path(row["audio"])
        cands.append(p if p.is_absolute() else base / p)
    cands.append(base / str(row["speaker_id"]) / f"{row['id']}.wav")
    cands.append(base / f"{row['id']}.wav")
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"no WAV for speaker={row['speaker_id']!r} id={row['id']!r}; tried {[str(c) for c in cands]}"
    )


def _rows_fingerprint(rows: Sequence[dict[str, Any]], paths: dict[str, Path], extra: Any = None) -> str:
    """Stable fingerprint of (row key, audio path size+mtime, extra config) for stage caches."""
    h = hashlib.sha256()
    h.update(json.dumps(extra, sort_keys=True, default=str).encode())
    for r in rows:
        k = row_key(r)
        try:
            st = Path(paths[k]).stat()
            h.update(f"|{k}|{st.st_size}|{int(st.st_mtime)}".encode())
        except Exception:
            h.update(f"|{k}|missing".encode())
    return h.hexdigest()


def _cache_load(cache_dir: str | Path, name: str, fingerprint: str) -> Any:
    p = Path(cache_dir) / f"{name}.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("fingerprint") == fingerprint:
            return d.get("data")
    except Exception:
        return None
    return None


def _cache_store(cache_dir: str | Path, name: str, fingerprint: str, data: Any) -> None:
    p = Path(cache_dir) / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"fingerprint": fingerprint, "data": _jsonable(data)}), encoding="utf-8")
    tmp.replace(p)


def _ordered_speakers(rows: Sequence[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for r in rows:
        s = str(r["speaker_id"])
        if s not in seen:
            seen.append(s)
    return seen


# ---------------------------------------------------------------------------
# Acoustic diagnostics (CPU pool)
# ---------------------------------------------------------------------------


def _acoustic_task(payload: tuple[str, str, str | None, str | None]) -> dict[str, Any]:
    key, path, text, phonemes = payload
    try:
        x, sr = em.read_audio(path)
        s = em.acoustic_summary(x, sr, text=text, phonemes=phonemes)
        s["key"] = key
        return s
    except Exception as e:  # keep the rest of the suite running
        return {"key": key, "error": f"{type(e).__name__}: {e}"}


def run_acoustic(
    rows: Sequence[dict[str, Any]],
    audio_paths: dict[str, Path],
    workers: int = 8,
) -> dict[str, dict[str, Any]]:
    payloads = [
        (row_key(r), str(audio_paths[row_key(r)]), r.get("text"), r.get("phonemes"))
        for r in rows
    ]
    results: dict[str, dict[str, Any]] = {}
    if workers <= 1 or len(payloads) <= 2:
        for p in payloads:
            s = _acoustic_task(p)
            results[s["key"]] = s
        return results
    import multiprocessing as mp

    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = None
    try:
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
            for s in ex.map(_acoustic_task, payloads, chunksize=max(1, len(payloads) // (workers * 4))):
                results[s["key"]] = s
    except Exception as e:
        log(f"acoustic pool failed ({e}); falling back to serial")
        for p in payloads:
            s = _acoustic_task(p)
            results[s["key"]] = s
    return results


ACOUSTIC_CONTINUOUS_KEYS = [
    "duration_s", "f0_mean_hz", "f0_std_hz", "voiced_fraction",
    "energy_db_mean", "energy_db_std", "rms_dbfs", "peak", "dc_offset",
    "silence_frac", "leading_silence_s", "trailing_silence_s",
    "hnr_2_4khz_db", "hnr_2_3khz_db", "hnr_3_4khz_db", "hnr_1_9khz_db",
    "hnr_n_steady_voiced_frames", "hnr_steady_voiced_frac",
    "words_per_min", "phonemes_per_sec", "clipping_frac_ge_0.99",
]


def aggregate_acoustic(
    acoustic: dict[str, dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    speakers: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    by_speaker: dict[str, list[dict[str, Any]]] = {v: [] for v in speakers}
    all_items: list[dict[str, Any]] = []
    errors = []
    for r in rows:
        s = acoustic.get(row_key(r))
        if s is None:
            errors.append({"key": row_key(r), "error": "missing"})
            continue
        if s.get("error"):
            errors.append({"key": row_key(r), "error": s["error"]})
            continue
        by_speaker[str(r["speaker_id"])].append(s)
        all_items.append(s)

    def agg(items: list[dict[str, Any]], seed_off: int) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(items)}
        for k in ACOUSTIC_CONTINUOUS_KEYS:
            vals = [it.get(k) for it in items if _finite(it.get(k))]
            if not vals:
                out[k] = None
                continue
            st = em.bootstrap_mean_ci(vals, n_boot=min(n_boot, 2000), seed=seed + seed_off)
            out[k] = {"mean": st["mean"], "std": st["std"], "median": st["median"],
                      "p05": st["p05"], "p95": st["p95"], "ci95": st["ci95"], "n": st["n"]}
        band_vals: dict[str, list[float]] = {}
        for it in items:
            for bk, bv in (it.get("hnr_bands_db") or {}).items():
                if _finite(bv):
                    band_vals.setdefault(bk, []).append(float(bv))
        out["hnr_bands_db_mean"] = {k: float(np.mean(v)) for k, v in sorted(band_vals.items())}
        out["nonfinite_count"] = int(sum(1 for it in items if it.get("nonfinite")))
        out["silent_count"] = int(sum(1 for it in items if it.get("silent")))
        out["clipping_any_frac"] = float(np.mean([it.get("clipping_frac_ge_0.99", 0.0) > 0 for it in items])) if items else 0.0
        return out

    return {
        "overall": agg(all_items, 0),
        "per_speaker": {v: agg(by_speaker[v], 1000 * (i + 1)) for i, v in enumerate(speakers)},
        "errors": errors,
        "definitions": {
            "f0": "librosa.pyin, 24 kHz, fmin=65 Hz, fmax=500 Hz, 10 ms hop, 25 ms frames; mean/std over voiced frames",
            "energy": "25 ms frames / 10 ms hop in dBFS; silent = more than 35 dB below loudest frame and below -45 dBFS",
            "hnr": "upstream harm_loss definition (harmonic vs inter-harmonic energy per 1 kHz band on steady voiced F0>100 Hz frames); 2-4 kHz = mean of 2-3 and 3-4 kHz bands",
            "rate": "words/min from normalised text; phonemes/s from the manifest phoneme string (non-space chars)",
        },
    }


# ---------------------------------------------------------------------------
# Speaker similarity / anchors
# ---------------------------------------------------------------------------


def _anchor_overall(
    same_by_target: dict[str, float],
    diff_by_target: dict[str, list[float]],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    same = np.array([same_by_target[k] for k in same_by_target], dtype=np.float64)
    diff = np.array([d for k in diff_by_target for d in diff_by_target[k]], dtype=np.float64)
    gap_t = np.array([
        same_by_target[k] - float(np.mean(diff_by_target[k])) for k in same_by_target
    ], dtype=np.float64)
    out = em.anchor_summary(same, diff, n_boot=min(n_boot, 1000), seed=seed)
    if gap_t.size:
        ci = em.bootstrap_mean_ci(gap_t, n_boot=min(n_boot, 1000), seed=seed + 7)
        out["gap_paired_ci95"] = ci["ci95"]
    return out


def _anchor_per_speaker(
    same_by_target: dict[str, dict[str, float]],
    diff_by_target: dict[str, dict[str, list[float]]],
    speakers: Sequence[str],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, v in enumerate(speakers):
        s = list(same_by_target.get(v, {}).values())
        d = [x for vals in diff_by_target.get(v, {}).values() for x in vals]
        keys = list(same_by_target.get(v, {}).keys())
        gap_t = [same_by_target[v][k] - float(np.mean(diff_by_target[v][k])) for k in keys]
        if not s or not d:
            out[v] = {"n_targets": len(s), "same_voice_mean": None, "cross_voice_mean": None, "gap_raw": None}
            continue
        sc = em.bootstrap_mean_ci(s, n_boot=min(n_boot, 1000), seed=seed + 11 * i)
        dc = em.bootstrap_mean_ci(d, n_boot=min(n_boot, 1000), seed=seed + 11 * i + 1)
        gc = em.bootstrap_mean_ci(gap_t, n_boot=min(n_boot, 1000), seed=seed + 11 * i + 2) if gap_t else None
        out[v] = {
            "n_targets": len(s),
            "same_voice_mean": sc["mean"], "same_voice_ci95": sc["ci95"], "same_voice_std": sc["std"],
            "cross_voice_mean": dc["mean"], "cross_voice_ci95": dc["ci95"], "cross_voice_std": dc["std"],
            "gap_raw": (gc["mean"] if gc else float(np.mean(gap_t))),
            "gap_ci95": (gc["ci95"] if gc else None),
        }
    return out


def _loo_centroid_anchor_pairs(
    ref_ids: dict[str, list[str]],
    embs: dict[str, np.ndarray],
    speakers: Sequence[str],
) -> tuple[list[float], list[float]]:
    """Same-voice LOO centroid vs cross-voice centroid scores over anchor ref clips."""
    same: list[float] = []
    diff: list[float] = []
    centroids = {v: em.mean_embedding([embs[i] for i in ref_ids[v]]) for v in speakers if ref_ids.get(v)}
    for v in speakers:
        ids = ref_ids.get(v, [])
        if len(ids) < 3:
            continue
        for i in ids:
            others = [embs[j] for j in ids if j != i]
            c = em.mean_embedding(others)
            same.append(em.cosine(embs[i], c))
            for w in speakers:
                if w != v and w in centroids:
                    diff.append(em.cosine(embs[i], centroids[w]))
    return same, diff


def _pairwise_anchor_scores(
    ref_ids: dict[str, list[str]],
    target_ids: dict[str, list[str]],
    embs: dict[str, np.ndarray],
    speakers: Sequence[str],
) -> tuple[list[float], list[float]]:
    """Pairwise cosine scores: target vs same-voice refs (same) and vs other-voice refs (diff)."""
    ref_emb = {v: [embs[i] for i in ref_ids[v]] for v in speakers}
    same: list[float] = []
    diff: list[float] = []
    for v in speakers:
        for tid in target_ids.get(v, []):
            e = embs[tid]
            for re in ref_emb.get(v, []):
                same.append(em.cosine(e, re))
            for w in speakers:
                if w != v:
                    for re in ref_emb.get(w, []):
                        diff.append(em.cosine(e, re))
    return same, diff


def _teacher_only_analysis(
    teacher_rows: Sequence[dict[str, Any]],
    teacher_embs: dict[str, np.ndarray],
    teacher_draw2_embs: dict[str, np.ndarray] | None,
    speakers: Sequence[str],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Teacher self-anchors: leave-one-out centroid, pairwise and cross-draw."""
    by_spk: dict[str, list[str]] = {v: [] for v in speakers}
    for r in teacher_rows:
        k = row_key(r)
        if r["speaker_id"] in by_spk and k in teacher_embs:
            by_spk[r["speaker_id"]].append(k)
    centroids = {v: em.mean_embedding([teacher_embs[i] for i in ids]) for v, ids in by_spk.items() if ids}
    same_map: dict[str, float] = {}
    diff_map: dict[str, list[float]] = {}
    for v in speakers:
        ids = by_spk.get(v, [])
        for k in ids:
            others = [teacher_embs[j] for j in ids if j != k]
            if not others:
                continue
            c = em.mean_embedding(others)
            same_map[k] = em.cosine(teacher_embs[k], c)
            diff_map[k] = [em.cosine(teacher_embs[k], centroids[w]) for w in speakers if w != v and w in centroids]
    per_spk: dict[str, Any] = {}
    for v in speakers:
        s = [same_map[k] for k in by_spk.get(v, []) if k in same_map]
        d = [x for k in by_spk.get(v, []) for x in diff_map.get(k, [])]
        if s and d:
            per_spk[v] = {
                "n_refs": len(by_spk[v]),
                "same_voice_mean": float(np.mean(s)),
                "same_voice_ci95": em.bootstrap_mean_ci(s, n_boot=min(n_boot, 1000), seed=seed + 3)["ci95"],
                "cross_voice_mean": float(np.mean(d)),
            }
    psame: list[float] = []
    pdiff: list[float] = []
    for v in speakers:
        ids = by_spk.get(v, [])
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                psame.append(em.cosine(teacher_embs[ids[a]], teacher_embs[ids[b]]))
    for ai, va in enumerate(speakers):
        for vb in speakers[ai + 1:]:
            for ia in by_spk.get(va, []):
                for ib in by_spk.get(vb, []):
                    pdiff.append(em.cosine(teacher_embs[ia], teacher_embs[ib]))
    out: dict[str, Any] = {
        "protocol": "teacher reference clips; LOO centroid for same-voice, full centroid for cross-voice",
        "centroid": {
            "overall": _anchor_overall(same_map, diff_map, min(n_boot, 1000), seed) if same_map and diff_map else None,
            "per_speaker": per_spk,
            "n_same": len(same_map), "n_diff": sum(len(x) for x in diff_map.values()),
        },
        "pairwise": em.anchor_summary(psame, pdiff, n_boot=min(n_boot, 500), seed=seed + 21) if psame and pdiff else None,
        "pairwise_n": {"n_same": len(psame), "n_diff": len(pdiff)},
    }
    if teacher_draw2_embs:
        vals: list[float] = []
        per_v: dict[str, list[float]] = {v: [] for v in speakers}
        for r in teacher_rows:
            k = row_key(r)
            if k in teacher_embs and k in teacher_draw2_embs:
                c = em.cosine(teacher_embs[k], teacher_draw2_embs[k])
                vals.append(c)
                per_v[str(r["speaker_id"])].append(c)
        if vals:
            out["cross_draw_same_sentence"] = {
                "n": len(vals), "mean": float(np.mean(vals)),
                "ci95": em.bootstrap_mean_ci(vals, n_boot=min(n_boot, 1000), seed=seed + 31)["ci95"],
                "per_speaker": {v: float(np.mean(x)) for v, x in per_v.items() if x},
                "note": "same voice, same sentence, second Kokoro draw; stochasticity ceiling for same-speaker similarity",
            }
    return out


def compute_similarity_analysis(
    enc_name: str,
    encoder_meta: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    embs: dict[str, np.ndarray],
    speakers: Sequence[str],
    teacher_rows: Sequence[dict[str, Any]] | None = None,
    teacher_embs: dict[str, np.ndarray] | None = None,
    teacher_draw2_embs: dict[str, np.ndarray] | None = None,
    draw2_embs: dict[str, np.ndarray] | None = None,
    ref_clips: int = 30,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """All speaker-similarity anchors and calibration for one encoder."""
    by_spk: dict[str, list[str]] = {v: [] for v in speakers}
    for r in rows:
        if r["speaker_id"] in by_spk:
            by_spk[str(r["speaker_id"])].append(row_key(r))
    # reference / target split (targets use sentences disjoint from refs)
    ref_ids: dict[str, list[str]] = {}
    target_ids: dict[str, list[str]] = {}
    for v in speakers:
        ids = by_spk.get(v, [])
        n = len(ids)
        if n <= 1:
            k = n
        elif n <= 2:
            k = 1
        else:
            k = min(int(ref_clips), max(1, n - max(1, n // 2)))
        ref_ids[v] = ids[:k]
        target_ids[v] = ids[k:]
    centroids = {v: em.mean_embedding([embs[i] for i in ref_ids[v]]) for v in speakers if ref_ids.get(v)}

    # ---- student self anchors: centroid protocol
    same_by_target: dict[str, dict[str, float]] = {v: {} for v in speakers}
    diff_by_target: dict[str, dict[str, list[float]]] = {v: {} for v in speakers}
    for v in speakers:
        for tid in target_ids.get(v, []):
            e = embs[tid]
            same_by_target[v][tid] = em.cosine(e, centroids[v])
            diff_by_target[v][tid] = [em.cosine(e, centroids[w]) for w in speakers if w != v and w in centroids]
    flat_same = {tid: s for v in speakers for tid, s in same_by_target[v].items()}
    flat_diff = {tid: d for v in speakers for tid, d in diff_by_target[v].items()}
    centroid_overall = _anchor_overall(flat_same, flat_diff, n_boot, seed) if flat_same and flat_diff else None
    centroid_per_spk = _anchor_per_speaker(same_by_target, diff_by_target, speakers, n_boot, seed)
    per_target = {
        tid: {"same": float(flat_same[tid]), "diff_mean": float(np.mean(flat_diff[tid]))}
        for tid in flat_same
    }
    loo_same, loo_diff = _loo_centroid_anchor_pairs(ref_ids, embs, speakers)
    platt_eval = None
    if len(loo_same) >= 10 and len(loo_diff) >= 10:
        platt_loo = em.fit_platt(loo_same, loo_diff)
        platt_fit_on = "anchor_ref_leave_one_out_centroid"
        if flat_same and flat_diff:
            y = np.array([1] * len(flat_same) + [0] * sum(len(x) for x in flat_diff.values()))
            scores = np.array(list(flat_same.values()) + [d for x in flat_diff.values() for d in x])
            p = em.apply_platt(scores, platt_loo)
            brier = float(np.mean((p - y) ** 2))
            eps = 1e-12
            logloss = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
            platt_eval = {
                "brier": brier, "log_loss": logloss,
                "mean_pred_same": float(p[y == 1].mean()), "mean_pred_diff": float(p[y == 0].mean()),
                "auc_unchanged": em.roc_auc(scores[y == 1], scores[y == 0]),
                "n_same": int(y.sum()), "n_diff": int((1 - y).sum()),
            }
    else:
        platt_loo = em.fit_platt(list(flat_same.values()), [d for x in flat_diff.values() for d in x]) if flat_same and flat_diff else None
        platt_fit_on = "target_centroid_in_sample (too few anchor refs for LOO)"
    platt_loo_clean = None
    if platt_loo is not None:
        platt_loo_clean = {k: platt_loo[k] for k in ("a", "b", "threshold_cos_at_p0.5", "brier", "log_loss", "mean_pred_same", "mean_pred_diff", "n_same", "n_diff") if k in platt_loo}

    # ---- pairwise protocol
    p_same, p_diff = _pairwise_anchor_scores(ref_ids, target_ids, embs, speakers)
    pairwise = em.anchor_summary(p_same, p_diff, n_boot=min(n_boot, 300), seed=seed + 41) if p_same and p_diff else None
    pairwise_per_spk: dict[str, Any] = {}
    for v in speakers:
        s, d = [], []
        for tid in target_ids.get(v, []):
            e = embs[tid]
            s += [em.cosine(e, embs[i]) for i in ref_ids[v]]
            for w in speakers:
                if w != v:
                    d += [em.cosine(e, embs[i]) for i in ref_ids[w]]
        if s and d:
            pairwise_per_spk[v] = {
                "n_targets": len(target_ids[v]),
                "same_voice_pairwise_mean": float(np.mean(s)),
                "cross_voice_pairwise_mean": float(np.mean(d)),
                "gap_pairwise": float(np.mean(s) - np.mean(d)),
            }

    out: dict[str, Any] = {
        "encoder": enc_name,
        "model": encoder_meta.get("model"),
        "license": encoder_meta.get("license"),
        "embedding_dim": int(next(iter(embs.values())).size) if embs else None,
        "n_embedded": len(embs),
        "protocol": {
            "ref_clips_per_speaker": {v: len(ref_ids[v]) for v in speakers},
            "target_clips_per_speaker": {v: len(target_ids[v]) for v in speakers},
            "same_voice_cross_sentence": "cos(target clip, mean embedding of same-voice reference clips); reference and target sentences are disjoint",
            "cross_voice": "cos(target clip, mean embedding of another voice's reference clips)",
            "pairwise": "cos(target clip, same-voice reference clip) vs cos(target clip, other-voice reference clip)",
            "normalization": "raw encoder cosine is encoder-specific; anchors from the same encoder are the scale",
        },
        "student_self_anchors": {
            "centroid": {
                "overall": centroid_overall,
                "per_speaker": centroid_per_spk,
                "per_target_scores": per_target,
                "platt_fit": platt_loo_clean,
                "platt_fit_on": platt_fit_on,
                "platt_calibration_on_targets": platt_eval,
            },
            "pairwise": {
                "overall": pairwise,
                "per_speaker": pairwise_per_spk,
                "n_same_pairs": len(p_same),
                "n_diff_pairs": len(p_diff),
            },
        },
    }

    # ---- cross-draw same-sentence (student stochasticity ceiling)
    if draw2_embs:
        vals: list[float] = []
        per_v2: dict[str, list[float]] = {v: [] for v in speakers}
        by_key_spk = {row_key(r): str(r["speaker_id"]) for r in rows}
        for k, e2 in draw2_embs.items():
            if k in embs:
                c = em.cosine(embs[k], e2)
                vals.append(c)
                spk = by_key_spk.get(k)
                if spk in per_v2:
                    per_v2[spk].append(c)
        if vals:
            out["student_cross_draw_same_sentence"] = {
                "n": len(vals), "mean": float(np.mean(vals)),
                "ci95": em.bootstrap_mean_ci(vals, n_boot=min(n_boot, 1000), seed=seed + 51)["ci95"],
                "per_speaker": {v: float(np.mean(x)) for v, x in per_v2.items() if x},
                "note": "same model, same voice, same sentence, two independent draws; same-speaker same-sentence ceiling",
            }

    # ---- teacher anchors and student-vs-teacher
    if teacher_rows and teacher_embs:
        teacher_analysis = _teacher_only_analysis(
            teacher_rows, teacher_embs, teacher_draw2_embs, speakers, n_boot, seed + 61
        )
        t_by_spk: dict[str, list[str]] = {v: [] for v in speakers}
        for r in teacher_rows:
            k = row_key(r)
            if r["speaker_id"] in t_by_spk and k in teacher_embs:
                t_by_spk[str(r["speaker_id"])].append(k)
        teacher_centroids = {
            v: em.mean_embedding([teacher_embs[i] for i in t_by_spk[v]]) for v in speakers if t_by_spk.get(v)
        }
        # student targets vs teacher voice centroids
        svt_same: dict[str, dict[str, float]] = {v: {} for v in speakers}
        svt_diff: dict[str, dict[str, list[float]]] = {v: {} for v in speakers}
        for v in speakers:
            for tid in target_ids.get(v, []):
                if v not in teacher_centroids:
                    continue
                e = embs[tid]
                svt_same[v][tid] = em.cosine(e, teacher_centroids[v])
                svt_diff[v][tid] = [em.cosine(e, teacher_centroids[w]) for w in speakers if w != v and w in teacher_centroids]
        flat_ts = {tid: s for v in speakers for tid, s in svt_same[v].items()}
        flat_td = {tid: d for v in speakers for tid, d in svt_diff[v].items()}
        svt_overall = _anchor_overall(flat_ts, flat_td, n_boot, seed + 71) if flat_ts and flat_td else None
        svt_per_spk = _anchor_per_speaker(svt_same, svt_diff, speakers, n_boot, seed + 71)
        svt_per_target = {
            tid: {"same": float(flat_ts[tid]), "diff_mean": float(np.mean(flat_td[tid]))} for tid in flat_ts
        }
        # same-sentence student-vs-teacher (same voice and cross voice)
        same_sent_same: list[float] = []
        same_sent_diff: list[float] = []
        same_sent_by_spk: dict[str, list[float]] = {v: [] for v in speakers}
        for r in rows:
            k = row_key(r)
            v = str(r["speaker_id"])
            if k in embs and k in teacher_embs:
                c = em.cosine(embs[k], teacher_embs[k])
                same_sent_same.append(c)
                same_sent_by_spk[v].append(c)
            for w in speakers:
                if w != v:
                    tk = f"{w}::{r['id']}"
                    if k in embs and tk in teacher_embs:
                        same_sent_diff.append(em.cosine(embs[k], teacher_embs[tk]))
        ss_sep = None
        if same_sent_same and same_sent_diff:
            ss_sep = em.eer(same_sent_same, same_sent_diff)
        svt_out: dict[str, Any] = {
            "overall": svt_overall,
            "per_speaker": svt_per_spk,
            "per_target_scores": svt_per_target,
            "n_targets": len(flat_ts),
            "teacher_ref_clips": {v: len(t_by_spk.get(v, [])) for v in speakers},
            "same_sentence": {
                "same_voice": {
                    "n": len(same_sent_same),
                    "mean": float(np.mean(same_sent_same)) if same_sent_same else None,
                    "ci95": em.bootstrap_mean_ci(same_sent_same, n_boot=min(n_boot, 1000), seed=seed + 81)["ci95"] if same_sent_same else None,
                    "per_speaker": {v: (float(np.mean(x)) if x else None) for v, x in same_sent_by_spk.items()},
                },
                "cross_voice": {
                    "n": len(same_sent_diff),
                    "mean": float(np.mean(same_sent_diff)) if same_sent_diff else None,
                },
                "separation": ss_sep,
                "note": "student clip vs teacher clip of the SAME sentence; inflated by matching content relative to the cross-sentence protocol",
            },
            "calibrated": {},
        }
        if svt_overall and centroid_overall:
            raw = svt_overall["same_mean"]
            svt_out["calibrated"].update({
                "raw_same_voice_mean": raw,
                "raw_cross_voice_mean": svt_overall["diff_mean"],
                "gap_raw": svt_overall["gap_raw"],
                "normalized_vs_student_anchor": em.normalized_similarity(raw, {"same_mean": centroid_overall["same_mean"], "diff_mean": centroid_overall["diff_mean"]}),
                "student_anchor": {"same_mean": centroid_overall["same_mean"], "diff_mean": centroid_overall["diff_mean"]},
                "platt_prob_same_under_student_anchor": float(em.apply_platt([raw], platt_loo)[0]) if platt_loo else None,
            })
        if svt_overall and teacher_analysis.get("centroid") and teacher_analysis["centroid"].get("overall"):
            ta = teacher_analysis["centroid"]["overall"]
            raw = svt_overall["same_mean"]
            svt_out["calibrated"].update({
                "normalized_vs_teacher_anchor": em.normalized_similarity(raw, {"same_mean": ta["same_mean"], "diff_mean": ta["diff_mean"]}),
                "teacher_anchor": {"same_mean": ta["same_mean"], "diff_mean": ta["diff_mean"]},
                "retention_of_teacher_gap": float(svt_overall["gap_raw"] / ta["gap_raw"]) if ta.get("gap_raw") else None,
                "platt_prob_same_under_teacher_anchor": float(em.apply_platt([raw], ta["platt"])[0]) if ta.get("platt") and ta["platt"].get("a") is not None else None,
            })
        out["teacher_anchors"] = teacher_analysis
        out["student_vs_teacher"] = svt_out
    return out


# ---------------------------------------------------------------------------
# UTMOS / ASR evaluation
# ---------------------------------------------------------------------------


def aggregate_scalar_by_speaker(
    values_by_key: dict[str, float],
    rows: Sequence[dict[str, Any]],
    speakers: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    by_spk: dict[str, list[float]] = {v: [] for v in speakers}
    all_vals: list[float] = []
    for r in rows:
        k = row_key(r)
        if k in values_by_key and _finite(values_by_key[k]):
            v = float(values_by_key[k])
            by_spk[str(r["speaker_id"])].append(v)
            all_vals.append(v)
    per: dict[str, Any] = {}
    for i, v in enumerate(speakers):
        vals = by_spk[v]
        if not vals:
            per[v] = {"n": 0, "mean": None, "ci95": None, "std": None}
            continue
        st = em.bootstrap_mean_ci(vals, n_boot=min(n_boot, 2000), seed=seed + 13 * i)
        per[v] = {"n": st["n"], "mean": st["mean"], "std": st["std"], "median": st["median"],
                  "ci95": st["ci95"], "p05": st["p05"], "p95": st["p95"]}
    overall = None
    if all_vals:
        st = em.bootstrap_mean_ci(all_vals, n_boot=min(n_boot, 2000), seed=seed)
        overall = {"n": st["n"], "mean": st["mean"], "std": st["std"], "median": st["median"],
                   "ci95": st["ci95"], "p05": st["p05"], "p95": st["p95"]}
    macro = None
    means = [per[v]["mean"] for v in speakers if per[v]["mean"] is not None]
    if means:
        macro = {"mean_of_speaker_means": float(np.mean(means)), "n_speakers": len(means)}
    return {"overall": overall, "macro": macro, "per_speaker": per}


def _asr_run_name(spec: str) -> str:
    subset = None
    if "@" in spec:
        spec, n = spec.split("@", 1)
        subset = int(n)
    backend, model = spec.split(":", 1)
    return ("faster_whisper_" if backend == "faster" else "openai_whisper_") + model + (f"_first{subset}" if subset else "")


def _make_asr_scorer(spec: str, device: str, cache_dir: str) -> dict[str, Any]:
    subset = None
    if "@" in spec:
        spec, n = spec.split("@", 1)
        subset = int(n)
    backend, model = spec.split(":", 1)
    if backend == "faster":
        return {"scorer": em.FasterWhisperScorer(model_size=model, device=device, compute_type="float16",
                                                 download_root=Path(cache_dir) / "whisper"), "subset": subset,
                "run_name": f"faster_whisper_{model}"}
    if backend == "openai":
        fp16 = False if model == "base" else None
        return {"scorer": em.OpenAIWhisperScorer(model_size=model, device=device,
                                                 download_root=Path(cache_dir) / "whisper", fp16=fp16), "subset": subset,
                "run_name": f"openai_whisper_{model}"}
    raise ValueError(f"unknown ASR backend in spec {spec!r}")


def run_asr_eval(
    scorer: Any,
    rows: Sequence[dict[str, Any]],
    audio_paths: dict[str, Path],
    speakers: Sequence[str],
    subset_per_speaker: int | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    sel = list(rows)
    if subset_per_speaker:
        counts: dict[str, int] = {}
        kept = []
        for r in sel:
            v = str(r["speaker_id"])
            if counts.get(v, 0) < int(subset_per_speaker):
                kept.append(r)
                counts[v] = counts.get(v, 0) + 1
        sel = kept
    keys = [row_key(r) for r in sel]
    paths = [audio_paths[k] for k in keys]
    t0 = time.time()
    hyps = scorer.transcribe_files(paths)
    dt = time.time() - t0
    refs = [r.get("text", "") for r in sel]
    hyp_by_key = {k: h for k, h in zip(keys, hyps)}
    ref_by_key = {k: r.get("text", "") for k, r in zip(keys, sel)}
    per_utt = em.per_utterance_edits(refs, hyps)
    per_utt_map = {}
    for j, r in enumerate(sel):
        k = keys[j]
        per_utt_map[k] = {
            "id": r["id"], "hyp": hyps[j],
            "wer": float(per_utt["word_edits"][j] / per_utt["word_ref"][j]) if per_utt["word_ref"][j] else 0.0,
            "cer": float(per_utt["char_edits"][j] / per_utt["char_ref"][j]) if per_utt["char_ref"][j] else 0.0,
        }
    by_spk: dict[str, tuple[list[str], list[str]]] = {v: ([], []) for v in speakers}
    for r, h in zip(sel, hyps):
        v = str(r["speaker_id"])
        by_spk.setdefault(v, ([], []))
        by_spk[v][0].append(r.get("text", ""))
        by_spk[v][1].append(h)
    per_spk = {}
    for i, v in enumerate(speakers):
        rr, hh = by_spk.get(v, ([], []))
        if not rr:
            per_spk[v] = {"n": 0}
            continue
        point = em.wer_cer(rr, hh)
        ci = em.bootstrap_wer_ci(rr, hh, n_boot=min(n_boot, 2000), seed=seed + 17 * i)
        per_spk[v] = {"n": len(rr), "wer": point["wer"], "wer_ci95": ci["wer_ci95"],
                      "cer": point["cer"], "cer_ci95": ci["cer_ci95"]}
    point = em.wer_cer(refs, hyps)
    ci = em.bootstrap_wer_ci(refs, hyps, n_boot=min(n_boot, 2000), seed=seed)
    macro_wer = float(np.mean([per_spk[v]["wer"] for v in speakers if per_spk[v].get("wer") is not None])) if any(per_spk[v].get("wer") is not None for v in speakers) else None
    return {
        "run_name": None,
        "backend": getattr(scorer, "backend", type(scorer).__name__),
        "model": getattr(scorer, "model_size", None),
        "decode": {"language": getattr(scorer, "language", "en"), "beam_size": getattr(scorer, "beam_size", None),
                   "temperature": 0.0, "condition_on_previous_text": False,
                   "faster_whisper_compute_type": getattr(scorer, "compute_type", None),
                   "openai_whisper_fp16": getattr(scorer, "fp16", None)},
        "n": len(sel), "subset_per_speaker": subset_per_speaker,
        "elapsed_s": round(dt, 2),
        "per_speaker": per_spk,
        "overall": {"n": len(refs), "wer": point["wer"], "wer_ci95": ci["wer_ci95"],
                    "cer": point["cer"], "cer_ci95": ci["cer_ci95"], "backend": point["backend"]},
        "macro_wer": macro_wer,
        "normalization": point["normalization"],
        "hypotheses": hyp_by_key,
        "per_utterance": per_utt_map,
    }


def run_utmos_eval(
    scorer: Any,
    rows: Sequence[dict[str, Any]],
    audio_paths: dict[str, Path],
    speakers: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
    scorer_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    paths = [audio_paths[row_key(r)] for r in rows]
    t0 = time.time()
    scores = scorer.score_files(paths, **(scorer_kwargs or {}))
    dt = time.time() - t0
    values = {row_key(r): float(s) for r, s in zip(rows, scores)}
    agg = aggregate_scalar_by_speaker(values, rows, speakers, n_boot=n_boot, seed=seed)
    return {
        "model": getattr(scorer, "model_id", type(scorer).__name__),
        "license": getattr(scorer, "license", None),
        "scorer_kwargs": scorer_kwargs or {},
        "n": len(values), "elapsed_s": round(dt, 2),
        "per_utterance": values,
        **agg,
    }


# ---------------------------------------------------------------------------
# DTW vs teacher
# ---------------------------------------------------------------------------


def run_dtw_vs_teacher(
    rows: Sequence[dict[str, Any]],
    audio_paths: dict[str, Path],
    teacher_rows: Sequence[dict[str, Any]],
    teacher_paths: dict[str, Path],
    speakers: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    teacher_by_key = {row_key(r): r for r in teacher_rows}
    per_utt: dict[str, dict[str, float]] = {}
    by_spk: dict[str, list[dict[str, float]]] = {v: [] for v in speakers}
    for r in rows:
        k = row_key(r)
        if k not in teacher_by_key or k not in teacher_paths:
            continue
        trow = teacher_by_key[k]
        if trow["speaker_id"] != r["speaker_id"]:
            continue
        x, _ = em.read_audio(audio_paths[k], target_sr=SR)
        t, _ = em.read_audio(teacher_paths[k], target_sr=SR)
        c = em.compare_logmel(x, t, sr=SR)
        per_utt[k] = c
        by_spk[str(r["speaker_id"])].append(c)

    def agg(items: list[dict[str, float]], seed_off: int) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(items)}
        for key in ("raw_logmel_l1", "dtw_logmel_l1", "abs_duration_delta_ms"):
            vals = [it[key] for it in items]
            if vals:
                st = em.bootstrap_mean_ci(vals, n_boot=min(n_boot, 1000), seed=seed + seed_off)
                out[key] = {"mean": st["mean"], "std": st["std"], "ci95": st["ci95"], "n": st["n"]}
            else:
                out[key] = None
        return out

    all_items = [it for v in speakers for it in by_spk[v]]
    return {
        "method": "upstream common.py: RMS-normalised 80-bin HTK log-mel (n_fft=1024, hop=256), L1 DTW path mean",
        "pairs": "student clip vs teacher clip of the same sentence and voice (24 kHz)",
        "overall": agg(all_items, 0),
        "per_speaker": {v: agg(by_spk[v], 1000 * (i + 1)) for i, v in enumerate(speakers)},
        "per_utterance": per_utt,
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------


def _load_embeddings(
    encoder: Any,
    rows: Sequence[dict[str, Any]],
    paths: dict[str, Path],
    out_cache: Path,
    tag: str,
    force: bool = False,
) -> dict[str, np.ndarray]:
    keys = [row_key(r) for r in rows]
    fp = _rows_fingerprint(rows, paths, {"encoder": getattr(encoder, "model_id", "unknown")})
    existing = out_cache / f"embeddings_{tag}.npz"
    if existing.exists() and not force:
        try:
            z = np.load(existing, allow_pickle=False)
            zk = [str(k) for k in z["keys"].tolist()]
            if zk == keys and "fingerprint" in z.files and str(z["fingerprint"]) == fp:
                return {k: z["emb"][j] for j, k in enumerate(zk)}
        except Exception:
            pass
    E = encoder.embed_files([paths[k] for k in keys])
    out_cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(existing, keys=np.array(keys), emb=E, fingerprint=np.array(fp))
    return {k: E[j] for j, k in enumerate(keys)}


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    t_start = time.time()
    out_dir = Path(config["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(config.get("cache_dir") or (out_dir / "cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = config.get("device", "cuda")
    seed = int(config.get("seed", 0))
    n_boot = int(config.get("n_boot", 1000))
    workers = int(config.get("acoustic_workers", min(8, os.cpu_count() or 4)))
    run_name = config.get("run_name") or out_dir.name or "eval"
    log(f"run={run_name} device={device} seed={seed} n_boot={n_boot} workers={workers}")

    rows = load_manifest(config["manifest"], split=config.get("split"),
                         limit_per_speaker=config.get("limit_per_speaker"))
    speakers = _ordered_speakers(rows)
    audio_paths: dict[str, Path] = {}
    missing: list[str] = []
    for r in rows:
        k = row_key(r)
        try:
            audio_paths[k] = resolve_audio(r, config["audio_dir"])
        except FileNotFoundError as e:
            missing.append(str(e))
    rows = [r for r in rows if row_key(r) in audio_paths]
    if not rows:
        raise RuntimeError(f"no audio resolved; missing: {missing[:5]}")
    log(f"rows={len(rows)} speakers={speakers} missing={len(missing)}")

    # ---------------- acoustic diagnostics
    log("acoustic diagnostics ...")
    t0 = time.time()
    ac_fp = _rows_fingerprint(rows, audio_paths, {"stage": "acoustic", "defs": "v1"})
    acoustic = _cache_load(cache_dir, f"acoustic_{run_name}", ac_fp)
    if acoustic is None:
        acoustic = run_acoustic(rows, audio_paths, workers=workers)
        _cache_store(cache_dir, f"acoustic_{run_name}", ac_fp, acoustic)
    else:
        log("  acoustic: cache hit")
    acoustic_report = aggregate_acoustic(acoustic, rows, speakers, n_boot=n_boot, seed=seed)
    acoustic_report["elapsed_s"] = round(time.time() - t0, 2)
    sr_counts: dict[int, int] = {}
    bad_files = []
    for r in rows:
        k = row_key(r)
        try:
            _x, sr = em.read_audio(audio_paths[k])
            sr_counts[int(sr)] = sr_counts.get(int(sr), 0) + 1
        except Exception as e:
            bad_files.append({"key": k, "error": str(e)})
    acoustic_report["file_sanity"] = {
        "n": len(rows), "missing": missing, "unreadable": bad_files,
        "sr_counts": {str(k): v for k, v in sr_counts.items()},
        "nonfinite_ids": [row_key(r) for r in rows if acoustic.get(row_key(r), {}).get("nonfinite")],
        "silent_ids": [row_key(r) for r in rows if acoustic.get(row_key(r), {}).get("silent")],
    }
    log(f"acoustic done in {acoustic_report['elapsed_s']}s")

    # ---------------- optional inputs: teacher refs, draw2
    teacher_rows: list[dict[str, Any]] = []
    teacher_paths: dict[str, Path] = {}
    teacher_manifest = config.get("teacher_manifest")
    if config.get("teacher_dir") and teacher_manifest:
        teacher_rows = load_manifest(teacher_manifest)
        for r in teacher_rows:
            try:
                teacher_paths[row_key(r)] = resolve_audio(r, config["teacher_dir"])
            except FileNotFoundError:
                pass
        teacher_rows = [r for r in teacher_rows if row_key(r) in teacher_paths]
        log(f"teacher refs={len(teacher_rows)}")
        # acoustic diagnostics on teacher references too (same HNR / F0 / energy definitions)
        t0 = time.time()
        tac_fp = _rows_fingerprint(teacher_rows, teacher_paths, {"stage": "acoustic_teacher", "defs": "v1"})
        teacher_acoustic = _cache_load(cache_dir, f"acoustic_teacher_{run_name}", tac_fp)
        if teacher_acoustic is None:
            teacher_acoustic = run_acoustic(teacher_rows, teacher_paths, workers=workers)
            _cache_store(cache_dir, f"acoustic_teacher_{run_name}", tac_fp, teacher_acoustic)
        teacher_ac_report = aggregate_acoustic(teacher_acoustic, teacher_rows, speakers, n_boot=n_boot, seed=seed + 500)
        acoustic_report["teacher_refs"] = teacher_ac_report
        common_t = [row_key(r) for r in rows if row_key(r) in teacher_paths and row_key(r) in acoustic and row_key(r) in teacher_acoustic]
        paired_t: dict[str, Any] = {}
        for kk in ACOUSTIC_CONTINUOUS_KEYS:
            pairs = []
            for key in common_t:
                a = acoustic.get(key, {}).get(kk)
                b = teacher_acoustic.get(key, {}).get(kk)
                if _finite(a) and _finite(b):
                    pairs.append((float(a), float(b)))
            if len(pairs) >= 3:
                xs = [p[0] for p in pairs]; ys = [p[1] for p in pairs]
                paired_t[kk] = {
                    "n": len(pairs), "student_mean": float(np.mean(xs)), "teacher_mean": float(np.mean(ys)),
                    "paired_delta_student_minus_teacher": em.bootstrap_delta_ci(xs, ys, n_boot=min(n_boot, 1000), seed=seed + 501),
                }
        acoustic_report["student_vs_teacher_paired"] = {
            "n_pairs": len(common_t),
            "note": "paired on the teacher reference sentences (first sentences of the held-out set, same voice); student minus teacher",
            "metrics": paired_t,
        }
        log(f"teacher acoustic done in {time.time()-t0:.1f}s (n={len(teacher_rows)}, paired n={len(common_t)})")
    teacher_draw2_rows: list[dict[str, Any]] = []
    teacher_draw2_paths: dict[str, Path] = {}
    if config.get("teacher_draw2_dir") and config.get("teacher_draw2_manifest"):
        teacher_draw2_rows = load_manifest(config["teacher_draw2_manifest"])
        for r in teacher_draw2_rows:
            try:
                teacher_draw2_paths[row_key(r)] = resolve_audio(r, config["teacher_draw2_dir"])
            except FileNotFoundError:
                pass
        teacher_draw2_rows = [r for r in teacher_draw2_rows if row_key(r) in teacher_draw2_paths]
    draw2_rows: list[dict[str, Any]] = []
    draw2_paths: dict[str, Path] = {}
    if config.get("draw2_dir") and config.get("draw2_manifest"):
        draw2_rows = load_manifest(config["draw2_manifest"])
        for r in draw2_rows:
            try:
                draw2_paths[row_key(r)] = resolve_audio(r, config["draw2_dir"])
            except FileNotFoundError:
                pass
        draw2_rows = [r for r in draw2_rows if row_key(r) in draw2_paths and row_key(r) in audio_paths]
        log(f"student draw2 clips={len(draw2_rows)}")

    # ---------------- speaker encoders
    encoders_cfg = [e.strip() for e in config.get("encoders", ["ecapa"]) if e.strip() and e.strip() != "none"]
    enc_meta: dict[str, dict[str, Any]] = {}
    embs_by_enc: dict[str, dict[str, np.ndarray]] = {}
    teacher_embs_by_enc: dict[str, dict[str, np.ndarray]] = {}
    teacher_draw2_embs_by_enc: dict[str, dict[str, np.ndarray]] = {}
    draw2_embs_by_enc: dict[str, dict[str, np.ndarray]] = {}
    encoder_errors: dict[str, str] = {}
    enc_objs: dict[str, Any] = {}
    for enc_name in encoders_cfg:
        try:
            log(f"loading speaker encoder {enc_name} ...")
            enc = em.make_speaker_encoder(enc_name, device=device)
            enc_objs[enc_name] = enc
            enc_meta[enc_name] = {"model": enc.model_id, "license": enc.license}
            t0 = time.time()
            embs_by_enc[enc_name] = _load_embeddings(enc, rows, audio_paths, cache_dir, f"student_{enc_name}_{run_name}")
            log(f"  embedded {len(embs_by_enc[enc_name])} student clips in {time.time()-t0:.1f}s")
            if teacher_rows:
                t0 = time.time()
                teacher_embs_by_enc[enc_name] = _load_embeddings(enc, teacher_rows, teacher_paths, cache_dir, f"teacher_{enc_name}")
                log(f"  embedded {len(teacher_embs_by_enc[enc_name])} teacher clips in {time.time()-t0:.1f}s")
            if teacher_draw2_rows:
                td2 = [r for r in teacher_draw2_rows if row_key(r) in teacher_embs_by_enc.get(enc_name, {})]
                if td2:
                    teacher_draw2_embs_by_enc[enc_name] = _load_embeddings(enc, td2, teacher_draw2_paths, cache_dir, f"teacher_draw2_{enc_name}")
                    # restrict to rows embedded for this encoder
                    teacher_draw2_rows = [r for r in teacher_draw2_rows if row_key(r) in teacher_draw2_embs_by_enc[enc_name]]
            if draw2_rows:
                draw2_embs_by_enc[enc_name] = _load_embeddings(enc, draw2_rows, draw2_paths, cache_dir, f"draw2_{enc_name}")
        except Exception as e:
            encoder_errors[enc_name] = f"{type(e).__name__}: {e}"
            log(f"  encoder {enc_name} FAILED: {encoder_errors[enc_name]}")
            traceback.print_exc()

    # keep only draw2 rows embedded by all encoders that succeeded
    if draw2_rows and draw2_embs_by_enc:
        common = set.intersection(*[set(v.keys()) for v in draw2_embs_by_enc.values()])
        draw2_embs_by_enc = {e: {k: v for k, v in d.items() if k in common} for e, d in draw2_embs_by_enc.items()}
        draw2_rows = [r for r in draw2_rows if row_key(r) in common]

    similarity: dict[str, Any] = {}
    for enc_name in enc_objs:
        if enc_name not in embs_by_enc:
            continue
        log(f"speaker-similarity anchors [{enc_name}] ...")
        t0 = time.time()
        sim = compute_similarity_analysis(
            enc_name, enc_meta[enc_name], rows, embs_by_enc[enc_name], speakers,
            teacher_rows=teacher_rows or None,
            teacher_embs=teacher_embs_by_enc.get(enc_name),
            teacher_draw2_embs=teacher_draw2_embs_by_enc.get(enc_name),
            draw2_embs=draw2_embs_by_enc.get(enc_name),
            ref_clips=int(config.get("anchor_ref_clips", 30)),
            n_boot=n_boot, seed=seed,
        )
        sim["elapsed_s"] = round(time.time() - t0, 2)
        similarity[enc_name] = sim
        log(f"  anchors done in {sim['elapsed_s']}s")

    # cross-encoder agreement
    cross_encoder: dict[str, Any] = {}
    enc_names = [e for e in enc_objs if e in similarity]
    for i in range(len(enc_names)):
        for j in range(i + 1, len(enc_names)):
            a, b = enc_names[i], enc_names[j]
            sa = similarity[a]["student_self_anchors"]["centroid"]
            sb = similarity[b]["student_self_anchors"]["centroid"]
            ta = sa.get("per_target_scores") or {}
            tb = sb.get("per_target_scores") or {}
            common = sorted(set(ta) & set(tb))
            entry: dict[str, Any] = {"n_common_targets": len(common)}
            if len(common) >= 5:
                xa = np.array([ta[k]["same"] for k in common]); xb = np.array([tb[k]["same"] for k in common])
                ya = np.array([ta[k]["diff_mean"] for k in common]); yb = np.array([tb[k]["diff_mean"] for k in common])
                entry.update({
                    "same_voice_score_pearson": float(np.corrcoef(xa, xb)[0, 1]),
                    "same_voice_score_spearman": float(np.corrcoef(em._rankdata_average(xa), em._rankdata_average(xb))[0, 1]),
                    "cross_voice_score_pearson": float(np.corrcoef(ya, yb)[0, 1]),
                })
                # student-vs-teacher target scores if both have them
                va = similarity[a].get("student_vs_teacher", {}).get("per_target_scores") or {}
                vb = similarity[b].get("student_vs_teacher", {}).get("per_target_scores") or {}
                c2 = sorted(set(va) & set(vb))
                if len(c2) >= 5:
                    sa2 = np.array([va[k]["same"] for k in c2]); sb2 = np.array([vb[k]["same"] for k in c2])
                    entry["student_vs_teacher_same_score_pearson"] = float(np.corrcoef(sa2, sb2)[0, 1])
            ao = sa.get("overall") or {}
            bo = sb.get("overall") or {}
            if ao and bo:
                entry.update({
                    "same_voice_gap_raw": {a: ao.get("gap_raw"), b: bo.get("gap_raw")},
                    "eer": {a: ao["separation"]["eer"], b: bo["separation"]["eer"]},
                    "roc_auc": {a: ao["separation"]["roc_auc"], b: bo["separation"]["roc_auc"]},
                    "same_anchor_mean": {a: ao.get("same_mean"), b: bo.get("same_mean")},
                    "cross_anchor_mean": {a: ao.get("diff_mean"), b: bo.get("diff_mean")},
                })
            cross_encoder[f"{a}_vs_{b}"] = entry

    # ---------------- UTMOS
    utmos_cfg = [u.strip() for u in config.get("utmos", ["utmos22_strong"]) if u.strip() and u.strip() != "none"]
    utmos_results: dict[str, Any] = {}
    utmos_errors: dict[str, str] = {}
    for uname in utmos_cfg:
        try:
            log(f"UTMOS [{uname}] ...")
            if uname == "utmos22_strong":
                scorer = em.UTMOS22StrongScorer(device=device); kw = {}
            elif uname == "utmosv2":
                scorer = em.UTMOSv2Scorer(device=device, cache_dir=cache_dir / "utmosv2")
                kw = {"num_repetitions": int(config.get("utmosv2_reps", 5)), "seed": seed,
                      "batch_size": int(config.get("utmosv2_batch_size", 8)),
                      "num_workers": int(config.get("utmosv2_workers", 4))}
            else:
                raise ValueError(f"unknown UTMOS scorer {uname!r}")
            u_fp = _rows_fingerprint(rows, audio_paths, {"stage": "utmos", "scorer": uname, "kwargs": kw})
            res = _cache_load(cache_dir, f"utmos_{uname}_{run_name}", u_fp)
            if res is None:
                res = run_utmos_eval(scorer, rows, audio_paths, speakers, n_boot=n_boot, seed=seed, scorer_kwargs=kw)
                _cache_store(cache_dir, f"utmos_{uname}_{run_name}", u_fp, res)
            else:
                log(f"  UTMOS [{uname}] student: cache hit")
            if teacher_rows:
                tu_fp = _rows_fingerprint(teacher_rows, teacher_paths, {"stage": "utmos_teacher", "scorer": uname, "kwargs": kw})
                tres = _cache_load(cache_dir, f"utmos_{uname}_teacher", tu_fp)
                if tres is None:
                    tres = run_utmos_eval(scorer, teacher_rows, teacher_paths, speakers, n_boot=n_boot, seed=seed + 101, scorer_kwargs=kw)
                    _cache_store(cache_dir, f"utmos_{uname}_teacher", tu_fp, tres)
                else:
                    log(f"  UTMOS [{uname}] teacher: cache hit")
                res["teacher_refs"] = tres
            utmos_results[uname] = res
            log(f"  UTMOS [{uname}] done in {res['elapsed_s']}s (overall {res['overall']['mean']:.3f})")
        except Exception as e:
            utmos_errors[uname] = f"{type(e).__name__}: {e}"
            log(f"  UTMOS [{uname}] FAILED: {utmos_errors[uname]}")
            traceback.print_exc()
    utmos_paired: dict[str, Any] = {}
    unames = list(utmos_results)
    for i in range(len(unames)):
        for j in range(i + 1, len(unames)):
            a, b = unames[i], unames[j]
            common = [row_key(r) for r in rows if row_key(r) in utmos_results[a]["per_utterance"] and row_key(r) in utmos_results[b]["per_utterance"]]
            va = [utmos_results[a]["per_utterance"][k] for k in common]
            vb = [utmos_results[b]["per_utterance"][k] for k in common]
            utmos_paired[f"{a}_minus_{b}"] = em.bootstrap_delta_ci(va, vb, n_boot=n_boot, seed=seed + 5)
    # student vs teacher UTMOS on teacher-ref sentences (paired)
    utmos_svt: dict[str, Any] = {}
    for uname, res in utmos_results.items():
        tr = res.get("teacher_refs")
        if not tr:
            continue
        common = [row_key(r) for r in teacher_rows if row_key(r) in res["per_utterance"] and row_key(r) in tr["per_utterance"]]
        if common:
            utmos_svt[uname] = em.bootstrap_delta_ci([res["per_utterance"][k] for k in common],
                                                     [tr["per_utterance"][k] for k in common],
                                                     n_boot=min(n_boot, 1000), seed=seed + 105)

    # ---------------- ASR
    asr_runs_cfg = [s.strip() for s in config.get("asr_runs", []) if s.strip() and s.strip() != "none"]
    asr_results: dict[str, Any] = {}
    asr_errors: dict[str, str] = {}
    for spec in asr_runs_cfg:
        try:
            log(f"ASR [{spec}] ...")
            run_name_asr = _asr_run_name(spec)
            a_fp = _rows_fingerprint(rows, audio_paths, {"stage": "asr", "spec": spec, "seed": seed})
            res = _cache_load(cache_dir, f"asr_{run_name_asr}_{run_name}", a_fp)
            if res is None:
                built = _make_asr_scorer(spec, device=device, cache_dir=str(cache_dir))
                res = run_asr_eval(built["scorer"], rows, audio_paths, speakers,
                                   subset_per_speaker=built["subset"], n_boot=n_boot, seed=seed)
                res["run_name"] = run_name_asr
                res["spec"] = spec
                _cache_store(cache_dir, f"asr_{run_name_asr}_{run_name}", a_fp, res)
            else:
                log(f"  ASR [{spec}]: cache hit")
            asr_results[run_name_asr] = res
            log(f"  ASR [{spec}] done in {res['elapsed_s']}s (overall WER {res['overall']['wer']*100:.2f}%)")
        except Exception as e:
            asr_errors[spec] = f"{type(e).__name__}: {e}"
            log(f"  ASR [{spec}] FAILED: {asr_errors[spec]}")
            traceback.print_exc()

    # teacher refs: ASR with the first full (non-subset) run + paired student-vs-teacher
    teacher_asr: dict[str, Any] = {}
    student_vs_teacher_asr: dict[str, Any] = {}
    first_full = next((n for n in asr_results if not asr_results[n].get("subset_per_speaker")), None)
    if teacher_rows and first_full:
        res0 = asr_results[first_full]
        try:
            log(f"ASR teacher refs using {res0['spec']} ...")
            ta_fp = _rows_fingerprint(teacher_rows, teacher_paths, {"stage": "asr_teacher", "spec": res0["spec"], "seed": seed + 201})
            tres = _cache_load(cache_dir, f"asr_teacher_{res0['run_name']}", ta_fp)
            if tres is None:
                built = _make_asr_scorer(res0["spec"], device=device, cache_dir=str(cache_dir))
                tres = run_asr_eval(built["scorer"], teacher_rows, teacher_paths, speakers,
                                    subset_per_speaker=None, n_boot=n_boot, seed=seed + 201)
                tres["run_name"] = res0["run_name"] + "_teacher_refs"
                _cache_store(cache_dir, f"asr_teacher_{res0['run_name']}", ta_fp, tres)
            else:
                log("  teacher-ref ASR: cache hit")
            teacher_asr[first_full] = tres
            common = [row_key(r) for r in teacher_rows if row_key(r) in res0["hypotheses"] and row_key(r) in tres["hypotheses"]]
            if common:
                ref_map = {row_key(r): r.get("text", "") for r in teacher_rows}
                refs = [ref_map[k] for k in common]
                sh = [res0["hypotheses"][k] for k in common]
                th = [tres["hypotheses"][k] for k in common]
                student_vs_teacher_asr = {
                    "run_name": res0["run_name"], "n": len(common), "keys": common,
                    "student_wer": em.wer_cer(refs, sh)["wer"], "teacher_wer": em.wer_cer(refs, th)["wer"],
                    "student_cer": em.wer_cer(refs, sh)["cer"], "teacher_cer": em.wer_cer(refs, th)["cer"],
                    "paired_bootstrap": em.paired_bootstrap_wer(refs, sh, th, n_boot=min(n_boot, 1000), seed=seed + 211),
                    "note": "paired on the teacher reference sentences only (n=10 per voice); sanity check, not the 200-sentence WER",
                }
            log(f"  teacher-ref ASR done (n={tres['n']}, WER {tres['overall']['wer']*100:.2f}%)")
        except Exception as e:
            asr_errors[f"teacher_refs::{res0['spec']}"] = f"{type(e).__name__}: {e}"
            log(f"  teacher-ref ASR FAILED: {asr_errors.get('teacher_refs::' + str(res0.get('spec')))}")
            traceback.print_exc()

    # paired comparisons between ASR runs on common utterances
    asr_paired: dict[str, Any] = {}
    names = list(asr_results)
    ref_map_all = {row_key(r): r.get("text", "") for r in rows}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            common = [k for k in asr_results[a]["hypotheses"] if k in asr_results[b]["hypotheses"]]
            if len(common) < 5:
                continue
            rr = [ref_map_all[k] for k in common]
            ha = [asr_results[a]["hypotheses"][k] for k in common]
            hb = [asr_results[b]["hypotheses"][k] for k in common]
            comp = em.paired_bootstrap_wer(rr, ha, hb, n_boot=min(n_boot, 1000), seed=seed + 301)
            comp["wer_a"] = em.wer_cer(rr, ha)["wer"]
            comp["wer_b"] = em.wer_cer(rr, hb)["wer"]
            comp["n_common"] = len(common)
            asr_paired[f"{a}_minus_{b}"] = comp

    # ---------------- DTW vs teacher
    dtw_report = None
    if teacher_rows:
        log("DTW vs teacher ...")
        try:
            dtw_fp = _rows_fingerprint(rows, audio_paths, {"stage": "dtw", "teacher": _rows_fingerprint(teacher_rows, teacher_paths)})
            dtw_report = _cache_load(cache_dir, f"dtw_{run_name}", dtw_fp)
            if dtw_report is None:
                dtw_report = run_dtw_vs_teacher(rows, audio_paths, teacher_rows, teacher_paths, speakers, n_boot=n_boot, seed=seed)
                _cache_store(cache_dir, f"dtw_{run_name}", dtw_fp, dtw_report)
            else:
                log("  DTW: cache hit")
            log(f"  DTW done (n={dtw_report['overall']['n']}, dtwL1 {dtw_report['overall']['dtw_logmel_l1']['mean']:.3f})")
        except Exception as e:
            log(f"  DTW FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            dtw_report = {"error": f"{type(e).__name__}: {e}"}

    # ---------------- stochasticity checks on student draw2
    stochasticity: dict[str, Any] = {}
    if draw2_rows:
        log("stochasticity checks (student draw2) ...")
        draw2_keys = [row_key(r) for r in draw2_rows]
        dac_fp = _rows_fingerprint(draw2_rows, draw2_paths, {"stage": "acoustic_draw2", "defs": "v1"})
        draw2_acoustic = _cache_load(cache_dir, f"acoustic_draw2_{run_name}", dac_fp)
        if draw2_acoustic is None:
            draw2_acoustic = run_acoustic(draw2_rows, draw2_paths, workers=workers)
            _cache_store(cache_dir, f"acoustic_draw2_{run_name}", dac_fp, draw2_acoustic)
        per_metric: dict[str, Any] = {}
        for k in ACOUSTIC_CONTINUOUS_KEYS:
            pairs = []
            for key in draw2_keys:
                a = acoustic.get(key, {}).get(k)
                b = draw2_acoustic.get(key, {}).get(k)
                if _finite(a) and _finite(b):
                    pairs.append((float(a), float(b)))
            if len(pairs) >= 3:
                xs = [p[0] for p in pairs]; ys = [p[1] for p in pairs]
                per_metric[k] = {
                    "n": len(pairs), "draw1_mean": float(np.mean(xs)), "draw2_mean": float(np.mean(ys)),
                    "paired_delta": em.bootstrap_delta_ci(ys, xs, n_boot=min(n_boot, 1000), seed=seed + 401),
                }
        utmos_stoch: dict[str, Any] = {}
        for uname, res in utmos_results.items():
            try:
                if uname == "utmos22_strong":
                    sc = em.UTMOS22StrongScorer(device=device); kw = {}
                else:
                    sc = em.UTMOSv2Scorer(device=device, cache_dir=cache_dir / "utmosv2")
                    kw = {"num_repetitions": int(config.get("utmosv2_reps", 5)), "seed": seed,
                          "batch_size": int(config.get("utmosv2_batch_size", 8)),
                          "num_workers": int(config.get("utmosv2_workers", 4))}
                d2_fp = _rows_fingerprint(draw2_rows, draw2_paths, {"stage": "utmos_draw2", "scorer": uname, "kwargs": kw})
                d2_scores = _cache_load(cache_dir, f"utmos_{uname}_draw2", d2_fp)
                if d2_scores is None:
                    d2_scores = sc.score_files([draw2_paths[k] for k in draw2_keys], **kw)
                    _cache_store(cache_dir, f"utmos_{uname}_draw2", d2_fp, d2_scores)
                pairs = []
                for key, s2 in zip(draw2_keys, d2_scores):
                    s1 = res["per_utterance"].get(key)
                    if _finite(s1) and _finite(s2):
                        pairs.append((float(s1), float(s2)))
                if len(pairs) >= 3:
                    utmos_stoch[uname] = {
                        "n": len(pairs),
                        "draw1_mean": float(np.mean([p[0] for p in pairs])),
                        "draw2_mean": float(np.mean([p[1] for p in pairs])),
                        "paired_delta": em.bootstrap_delta_ci([p[1] for p in pairs], [p[0] for p in pairs], n_boot=min(n_boot, 1000), seed=seed + 402),
                    }
            except Exception as e:
                utmos_stoch[uname] = {"error": f"{type(e).__name__}: {e}"}
        asr_stoch: dict[str, Any] = {}
        for rn, res in asr_results.items():
            try:
                da_fp = _rows_fingerprint(draw2_rows, draw2_paths, {"stage": "asr_draw2", "spec": res["spec"], "seed": seed + 403})
                d2_asr = _cache_load(cache_dir, f"asr_draw2_{rn}", da_fp)
                if d2_asr is None:
                    built = _make_asr_scorer(res["spec"], device=device, cache_dir=str(cache_dir))
                    d2_asr = run_asr_eval(built["scorer"], draw2_rows, draw2_paths, speakers, subset_per_speaker=None,
                                          n_boot=min(n_boot, 1000), seed=seed + 403)
                    _cache_store(cache_dir, f"asr_draw2_{rn}", da_fp, d2_asr)
                common = [k for k in draw2_keys if k in res["hypotheses"] and k in d2_asr["hypotheses"]]
                if common:
                    ref_map = {row_key(r): r.get("text", "") for r in draw2_rows}
                    refs = [ref_map[k] for k in common]
                    h1 = [res["hypotheses"][k] for k in common]
                    h2 = [d2_asr["hypotheses"][k] for k in common]
                    asr_stoch[rn] = {
                        "n": len(common),
                        "wer_draw1": em.wer_cer(refs, h1)["wer"], "wer_draw2": em.wer_cer(refs, h2)["wer"],
                        "paired_bootstrap": em.paired_bootstrap_wer(refs, h2, h1, n_boot=min(n_boot, 1000), seed=seed + 404),
                    }
            except Exception as e:
                asr_stoch[rn] = {"error": f"{type(e).__name__}: {e}"}
        stochasticity["student_draw2"] = {
            "n": len(draw2_keys), "speakers": sorted({str(r["speaker_id"]) for r in draw2_rows}),
            "note": "second independent ONNX draw for the same sentences; paired differences estimate run-to-run noise of each metric",
            "acoustic": per_metric, "utmos": utmos_stoch, "asr": asr_stoch,
            "speaker_cross_draw": {enc: similarity[enc].get("student_cross_draw_same_sentence") for enc in similarity},
        }

    # ---------------- assemble report
    report: dict[str, Any] = {
        "meta": {
            "harness": HARNESS_VERSION,
            "run_name": run_name,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "argv": sys.argv,
            "host": platform.node(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": _version_or_none("torch"),
            "device": device,
            "manifest": str(config["manifest"]),
            "audio_dir": str(config["audio_dir"]),
            "n_utterances": len(rows),
            "n_speakers": len(speakers),
            "speakers": speakers,
            "split": config.get("split"),
            "limit_per_speaker": config.get("limit_per_speaker"),
            "seed": seed,
            "n_boot": n_boot,
            "anchor_ref_clips": int(config.get("anchor_ref_clips", 30)),
            "teacher_manifest": str(teacher_manifest) if teacher_manifest else None,
            "n_teacher_refs": len(teacher_rows),
            "encoders": list(similarity.keys()),
            "utmos_models": list(utmos_results.keys()),
            "asr_runs": list(asr_results.keys()),
            "elapsed_s": round(time.time() - t_start, 1),
            "versions": {
                "speechbrain": _version_or_none("speechbrain"),
                "transformers": _version_or_none("transformers"),
                "whisper": _version_or_none("whisper"),
                "faster_whisper": _version_or_none("faster_whisper"),
                "utmosv2": _version_or_none("utmosv2"),
                "librosa": _version_or_none("librosa"),
                "jiwer": _version_or_none("jiwer"),
                "ctranslate2": _version_or_none("ctranslate2"),
                "torchaudio": _version_or_none("torchaudio"),
            },
        },
        "protocol": {
            "row_key": "(speaker_id, id); ids may repeat across speakers but must be unique within a speaker",
            "anchor_ref_clips_per_speaker": int(config.get("anchor_ref_clips", 30)),
            "anchor_definition": "reference clips = first N clips per speaker in manifest order; targets = remaining clips; same-voice cross-sentence = target vs mean embedding of same-voice refs; cross-voice = target vs mean embedding of other voices' refs",
            "pairwise_definition": "cos(target, same-voice ref) vs cos(target, other-voice ref)",
            "calibration": "Platt scaling P(same|cos)=sigmoid(a*cos+b) fitted on anchor-ref leave-one-out centroid pairs; probabilities are relative to that anchor protocol",
            "teacher_refs": "Kokoro-82M teacher clips for the first sentences of the held-out set (disjoint from student anchor targets)",
            "wer_normalization": "lowercase; [^a-z0-9 ] -> space; collapse whitespace (same as upstream wer.py)",
        },
        "audio_sanity": acoustic_report["file_sanity"],
        "acoustic": acoustic_report,
        "speaker_similarity": {
            "encoders": similarity,
            "cross_encoder_agreement": cross_encoder,
            "errors": encoder_errors,
            "warning": (
                "Raw ECAPA (or WavLM) cosine similarity is encoder-specific and pair-type-specific. "
                "Report it only alongside the anchors from the same encoder: same-voice cross-sentence "
                "vs cross-voice, and cross-draw same-sentence. ECAPA is trained on VoxCeleb; it is not "
                "a perceptual listener and its absolute scale does not transfer between encoders."
            ),
        },
        "utmos": {
            "models": utmos_results,
            "paired_comparisons": utmos_paired,
            "student_vs_teacher_on_teacher_sentences": utmos_svt,
            "errors": utmos_errors,
            "note": "UTMOS models are trained mostly on English naturalness ratings; absolute values are only comparable within the same predictor and model version.",
        },
        "asr": {
            "runs": asr_results,
            "paired_comparisons": asr_paired,
            "teacher_refs": teacher_asr,
            "student_vs_teacher_teacher_sentences": student_vs_teacher_asr,
            "errors": asr_errors,
            "note": "WER/CER computed after upstream normalisation; Whisper large-v3 spelling/format variation can dominate small differences.",
        },
        "dtw_vs_teacher": dtw_report,
        "stochasticity": stochasticity,
    }

    # per-utterance table
    per_utt_out: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = row_key(r)
        rec = {"id": r["id"], "speaker_id": r["speaker_id"], "split": r.get("split"), "text": r.get("text"),
               "audio": str(audio_paths[k])}
        ac = acoustic.get(k, {})
        rec["acoustic"] = {kk: ac.get(kk) for kk in ACOUSTIC_CONTINUOUS_KEYS}
        rec["acoustic"].update({"hnr_bands_db": ac.get("hnr_bands_db"), "nonfinite": ac.get("nonfinite"), "silent": ac.get("silent")})
        for uname, res in utmos_results.items():
            rec[f"utmos_{uname}"] = res["per_utterance"].get(k)
        for rn, res in asr_results.items():
            pu = res["per_utterance"].get(k)
            if pu:
                rec[f"asr_{rn}"] = {"wer": pu["wer"], "cer": pu["cer"], "hyp": pu["hyp"]}
        if k in (dtw_report or {}).get("per_utterance", {}):
            rec["dtw_vs_teacher"] = dtw_report["per_utterance"][k]
        per_utt_out[k] = rec
    report["per_utterance_summary"] = per_utt_out

    report = _jsonable(report)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(out_dir / "hypotheses.jsonl", "w", encoding="utf-8") as f:
        for k, rec in per_utt_out.items():
            row = {"key": k, "id": rec["id"], "speaker_id": rec["speaker_id"], "text": rec["text"]}
            for rn, res in asr_results.items():
                row[f"hyp_{rn}"] = res["hypotheses"].get(k)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    md = render_markdown(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    log(f"wrote {out_dir/'report.json'} and {out_dir/'report.md'} ({report['meta']['elapsed_s']}s total)")
    return report


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _fmt(v: Any, nd: int = 2, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "n/a"
    try:
        x = float(v)
    except Exception:
        return str(v)
    if pct:
        x *= 100.0
    return f"{x:.{nd}f}"


def _fmt_ci(mean: Any, ci: Any, nd: int = 2, pct: bool = False, sd: Any = None) -> str:
    if mean is None or (isinstance(mean, float) and not math.isfinite(mean)):
        return "n/a"
    s = _fmt(mean, nd, pct)
    if sd is not None and math.isfinite(float(sd)):
        s += f" ± {_fmt(sd, nd, pct)}"
    if ci:
        s += f" [{_fmt(ci[0], nd, pct)}, {_fmt(ci[1], nd, pct)}]"
    return s


def _pair(arr: Any) -> tuple[Any, Any]:
    if arr and len(arr) >= 2:
        return arr[0], arr[1]
    return None, None


def render_markdown(report: dict[str, Any]) -> str:
    L: list[str] = []
    meta = report["meta"]
    ac = report["acoustic"]
    speakers = meta["speakers"]
    L.append(f"# Evaluation report — {meta['run_name']}")
    L.append("")
    L.append(f"*Generated {meta['generated_at']} by `{meta['harness']}`; n = {meta['n_utterances']} utterances, "
             f"{meta['n_speakers']} speakers; seed {meta['seed']}; bootstrap {meta['n_boot']} resamples.*")
    L.append("")
    L.append(f"- **Audio:** `{meta['audio_dir']}`")
    L.append(f"- **Manifest:** `{meta['manifest']}`")
    if meta.get("teacher_manifest"):
        L.append(f"- **Teacher references:** `{meta['teacher_manifest']}` ({meta['n_teacher_refs']} clips)")
    L.append(f"- **Speaker encoders:** {', '.join(meta.get('encoders') or []) or 'none'}")
    L.append(f"- **UTMOS:** {', '.join(meta.get('utmos_models') or []) or 'none'}")
    L.append(f"- **ASR:** {', '.join(meta.get('asr_runs') or []) or 'none'}")
    L.append(f"- **Versions:** `{json.dumps(meta.get('versions', {}))}`")
    L.append("")
    L.append("> **Speaker-similarity warning.** Raw ECAPA/WavLM cosine similarity is encoder-specific and pair-type-specific. "
             "Only read it against the same-encoder anchors below (same-voice cross-sentence vs cross-voice; cross-draw same-sentence). "
             "ECAPA is trained on VoxCeleb and is not a perceptual listener.")
    L.append("")

    san = report["audio_sanity"]
    L.append("## 1. Audio sanity")
    L.append("")
    L.append(f"- Files: {san['n']} resolved, {len(san.get('missing') or [])} missing, {len(san.get('unreadable') or [])} unreadable")
    L.append(f"- Sample rates: {san.get('sr_counts')}")
    L.append(f"- Non-finite waveforms: {len(san.get('nonfinite_ids') or [])}; silent (< -50 dBFS): {len(san.get('silent_ids') or [])}")
    L.append("")

    L.append("## 2. Acoustic diagnostics")
    L.append("")
    L.append("*Duration, F0 (pyin, voiced frames), voicing, energy, HNR 2-4 kHz (upstream `harm_loss` definition; higher = cleaner / less buzzy), "
             "silence, rate and clipping. Brackets are 95% bootstrap CIs over utterances.*")
    L.append("")
    L.append("| Speaker | n | Duration s | F0 Hz | Voiced % | Energy dBFS | HNR 2–4 kHz dB | HNR 1–9 kHz dB | Silence % | Rate wpm | Clip ≥0.99 % |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def ac_row(name: str, g: dict[str, Any]) -> str:
        def m(k: str, nd: int = 2, pct: bool = False) -> str:
            v = g.get(k)
            if not isinstance(v, dict):
                return "n/a"
            return _fmt_ci(v.get("mean"), v.get("ci95"), nd, pct)
        return (f"| {name} | {g.get('n', 0)} | {m('duration_s')} | {m('f0_mean_hz', 1)} | "
                f"{m('voiced_fraction', 1, True)} | {m('energy_db_mean', 1)} | {m('hnr_2_4khz_db')} | "
                f"{m('hnr_1_9khz_db')} | {m('silence_frac', 1, True)} | {m('words_per_min', 0)} | {m('clipping_frac_ge_0.99', 3, True)} |")

    L.append(ac_row("**Overall**", ac["overall"]))
    for v in speakers:
        L.append(ac_row(v, ac["per_speaker"].get(v, {"n": 0})))
    L.append("")
    if ac["overall"].get("hnr_bands_db_mean"):
        L.append("HNR by 1 kHz band (overall mean, dB): " + ", ".join(
            f"{k}: {v:.2f}" for k, v in ac["overall"]["hnr_bands_db_mean"].items()))
        L.append("")
    tac = ac.get("teacher_refs")
    if tac:
        L.append("**Teacher reference clips (Kokoro, same sentences as the teacher anchors)**")
        L.append("")
        L.append("| Speaker | n | Duration s | F0 Hz | Voiced % | Energy dBFS | HNR 2–4 kHz dB | HNR 1–9 kHz dB | Silence % |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        def tac_row(name: str, g: dict[str, Any]) -> str:
            def m(k: str, nd: int = 2, pct: bool = False) -> str:
                v = g.get(k)
                if not isinstance(v, dict):
                    return "n/a"
                return _fmt_ci(v.get("mean"), v.get("ci95"), nd, pct)
            return (f"| {name} | {g.get('n', 0)} | {m('duration_s')} | {m('f0_mean_hz', 1)} | {m('voiced_fraction', 1, True)} | "
                    f"{m('energy_db_mean', 1)} | {m('hnr_2_4khz_db')} | {m('hnr_1_9khz_db')} | {m('silence_frac', 1, True)} |")
        L.append(tac_row("**Overall**", tac["overall"]))
        for v in speakers:
            L.append(tac_row(v, tac["per_speaker"].get(v, {"n": 0})))
        L.append("")
    paired_ac = ac.get("student_vs_teacher_paired")
    if paired_ac and paired_ac.get("metrics"):
        L.append(f"Paired student vs teacher acoustic diagnostics on the same sentences (n={paired_ac['n_pairs']}; student − teacher):")
        L.append("")
        L.append("| Metric | Student mean | Teacher mean | Paired Δ [95% CI] | p |")
        L.append("|---|---:|---:|---|---:|")
        for kk in ("duration_s", "f0_mean_hz", "voiced_fraction", "energy_db_mean", "hnr_2_4khz_db", "hnr_1_9khz_db", "hnr_2_3khz_db", "hnr_3_4khz_db", "silence_frac", "words_per_min"):
            m = paired_ac["metrics"].get(kk)
            if not m:
                continue
            pd = m["paired_delta_student_minus_teacher"]
            L.append(f"| {kk} | {_fmt(m['student_mean'], 3)} | {_fmt(m['teacher_mean'], 3)} | {_fmt(pd['delta_mean'], 3)} [{_fmt(pd['ci95'][0], 3)}, {_fmt(pd['ci95'][1], 3)}] | {_fmt(pd['p_two_sided'], 3)} |")
        L.append("")

    L.append("## 3. Naturalness (UTMOS)")
    L.append("")
    for uname, res in (report["utmos"].get("models") or {}).items():
        L.append(f"### {uname} — `{res.get('model')}` (n={res['n']}, {res.get('elapsed_s')}s)")
        if res.get("scorer_kwargs"):
            L.append(f"Scorer settings: `{res['scorer_kwargs']}`")
        L.append("")
        L.append("| Speaker | n | Mean | 95% CI | SD | Median |")
        L.append("|---|---:|---:|---|---:|---:|")
        ov = res["overall"]
        L.append(f"| **Overall** | {ov['n']} | {_fmt(ov['mean'], 3)} | [{_fmt(ov['ci95'][0], 3)}, {_fmt(ov['ci95'][1], 3)}] | {_fmt(ov['std'], 3)} | {_fmt(ov['median'], 3)} |")
        for v in speakers:
            p = res["per_speaker"].get(v, {})
            if not p.get("n"):
                L.append(f"| {v} | 0 | n/a | n/a | n/a | n/a |")
                continue
            L.append(f"| {v} | {p['n']} | {_fmt(p['mean'], 3)} | [{_fmt(p['ci95'][0], 3)}, {_fmt(p['ci95'][1], 3)}] | {_fmt(p['std'], 3)} | {_fmt(p['median'], 3)} |")
        if res.get("macro"):
            L.append("")
            L.append(f"Macro mean of speaker means: {_fmt(res['macro']['mean_of_speaker_means'], 3)} ({res['macro']['n_speakers']} speakers).")
        L.append("")
        if res.get("teacher_refs"):
            tr = res["teacher_refs"]
            L.append(f"Teacher references (Kokoro, n={tr['n']}): overall {_fmt(tr['overall']['mean'], 3)} "
                     f"[{_fmt(tr['overall']['ci95'][0], 3)}, {_fmt(tr['overall']['ci95'][1], 3)}]; per speaker: " +
                     ", ".join(f"{v} {_fmt(tr['per_speaker'][v].get('mean'), 3)} (n={tr['per_speaker'][v].get('n')})" for v in speakers))
            L.append("")
    if report["utmos"].get("paired_comparisons"):
        L.append("Paired UTMOS comparisons (same utterances, paired bootstrap):")
        L.append("")
        for name, c in report["utmos"]["paired_comparisons"].items():
            L.append(f"- {name}: Δ {_fmt(c['delta_mean'], 3)} [{_fmt(c['ci95'][0], 3)}, {_fmt(c['ci95'][1], 3)}], p={_fmt(c['p_two_sided'], 3)}, n={c['n']}")
        L.append("")
    if report["utmos"].get("student_vs_teacher_on_teacher_sentences"):
        L.append("Student vs teacher UTMOS on the teacher reference sentences (paired):")
        L.append("")
        for name, c in report["utmos"]["student_vs_teacher_on_teacher_sentences"].items():
            L.append(f"- {name}: Δ(student−teacher) {_fmt(c['delta_mean'], 3)} [{_fmt(c['ci95'][0], 3)}, {_fmt(c['ci95'][1], 3)}], p={_fmt(c['p_two_sided'], 3)}, n={c['n']} (teacher mean {_fmt(c['b_mean'], 3)})")
        L.append("")
    if report["utmos"].get("errors"):
        L.append(f"UTMOS errors: `{report['utmos']['errors']}`")
        L.append("")

    L.append("## 4. Intelligibility (Whisper WER / CER)")
    L.append("")
    for rn, res in (report["asr"].get("runs") or {}).items():
        L.append(f"### {rn} — `{res.get('backend')}` (n={res['n']}, {res.get('elapsed_s')}s)")
        L.append(f"Decode: `{res.get('decode')}`")
        L.append("")
        L.append("| Speaker | n | WER % [95% CI] | CER % [95% CI] |")
        L.append("|---|---:|---|---|")
        ov = res["overall"]
        L.append(f"| **Overall** | {ov['n']} | {_fmt(ov['wer'], 2, True)} [{_fmt(ov['wer_ci95'][0], 2, True)}, {_fmt(ov['wer_ci95'][1], 2, True)}] | "
                 f"{_fmt(ov['cer'], 2, True)} [{_fmt(ov['cer_ci95'][0], 2, True)}, {_fmt(ov['cer_ci95'][1], 2, True)}] |")
        for v in speakers:
            p = res["per_speaker"].get(v, {})
            if not p.get("n"):
                L.append(f"| {v} | 0 | n/a | n/a |")
                continue
            L.append(f"| {v} | {p['n']} | {_fmt(p['wer'], 2, True)} [{_fmt(p['wer_ci95'][0], 2, True)}, {_fmt(p['wer_ci95'][1], 2, True)}] | "
                     f"{_fmt(p['cer'], 2, True)} [{_fmt(p['cer_ci95'][0], 2, True)}, {_fmt(p['cer_ci95'][1], 2, True)}] |")
        L.append("")
        if res.get("macro_wer") is not None:
            L.append(f"Macro mean of speaker WERs: {_fmt(res['macro_wer'], 2, True)}%.")
            L.append("")
    if report["asr"].get("paired_comparisons"):
        L.append("### Paired WER comparisons (common utterances, paired bootstrap)")
        L.append("")
        L.append("| Comparison | n | WER A % | WER B % | Δ (A−B) pp | 95% CI pp | p (two-sided) |")
        L.append("|---|---:|---:|---:|---:|---|---:|")
        for name, c in report["asr"]["paired_comparisons"].items():
            lo, hi = _pair(c.get("delta_ci95"))
            L.append(f"| {name} | {c.get('n_common', c.get('n'))} | {_fmt(c.get('wer_a'), 2, True)} | {_fmt(c.get('wer_b'), 2, True)} | "
                     f"{_fmt(c.get('delta'), 2, True)} | [{_fmt(lo, 2, True)}, {_fmt(hi, 2, True)}] | {_fmt(c.get('p_two_sided'), 3)} |")
        L.append("")
    if report["asr"].get("teacher_refs"):
        L.append("### Teacher reference sanity (Kokoro clips, same ASR pipeline)")
        L.append("")
        for rn, res in report["asr"]["teacher_refs"].items():
            L.append(f"- {rn}: n={res['n']}, overall WER {_fmt(res['overall']['wer'], 2, True)}% "
                     f"[{_fmt(res['overall']['wer_ci95'][0], 2, True)}, {_fmt(res['overall']['wer_ci95'][1], 2, True)}], "
                     f"CER {_fmt(res['overall']['cer'], 2, True)}%; per speaker: " +
                     ", ".join(f"{v} {_fmt(res['per_speaker'][v].get('wer'), 2, True)}% (n={res['per_speaker'][v].get('n')})" for v in speakers))
        L.append("")
    svt = report["asr"].get("student_vs_teacher_teacher_sentences")
    if svt:
        pb = svt.get("paired_bootstrap", {})
        lo, hi = _pair(pb.get("delta_ci95"))
        L.append(f"Paired student vs teacher WER on the teacher sentences (n={svt['n']}): student {_fmt(svt['student_wer'], 2, True)}%, "
                 f"teacher {_fmt(svt['teacher_wer'], 2, True)}%, Δ(student−teacher) {_fmt(pb.get('delta'), 2, True)} pp "
                 f"[{_fmt(lo, 2, True)}, {_fmt(hi, 2, True)}], p={_fmt(pb.get('p_two_sided'), 3)}.")
        L.append("")
    if report["asr"].get("errors"):
        L.append(f"ASR errors: `{report['asr']['errors']}`")
        L.append("")

    L.append("## 5. Speaker similarity anchors and calibration")
    L.append("")
    for enc_name, sim in (report["speaker_similarity"].get("encoders") or {}).items():
        L.append(f"### Encoder: {enc_name} — `{sim.get('model')}` (dim {sim.get('embedding_dim')}, n={sim.get('n_embedded')})")
        L.append("")
        L.append(f"Protocol: reference clips per speaker `{sim['protocol']['ref_clips_per_speaker']}`; "
                 f"targets `{sim['protocol']['target_clips_per_speaker']}`.")
        L.append("")
        c = sim["student_self_anchors"]["centroid"]
        p = sim["student_self_anchors"]["pairwise"]
        L.append("**Student self-anchors**")
        L.append("")
        L.append("| Quantity | Value |")
        L.append("|---|---|")
        if c.get("overall"):
            co = c["overall"]
            L.append(f"| Same-voice cross-sentence (centroid) | {_fmt(co['same_mean'], 3)} (p05–p95 {_fmt(co['same_p05'], 3)}–{_fmt(co['same_p95'], 3)}) |")
            L.append(f"| Cross-voice (centroid) | {_fmt(co['diff_mean'], 3)} (p05–p95 {_fmt(co['diff_p05'], 3)}–{_fmt(co['diff_p95'], 3)}) |")
            lo, hi = _pair(co.get("gap_ci95"))
            L.append(f"| **Gap (same − cross)** | **{_fmt(co['gap_raw'], 3)}**, 95% CI [{_fmt(lo, 3)}, {_fmt(hi, 3)}] |")
            sep = co["separation"]
            L.append(f"| ROC-AUC (same vs cross, centroid) | {_fmt(sep['roc_auc'], 4)} [{_fmt(sep['roc_auc_ci95'][0], 4)}, {_fmt(sep['roc_auc_ci95'][1], 4)}] |")
            L.append(f"| EER (centroid) | {_fmt(sep['eer'], 4)} [{_fmt(sep['eer_ci95'][0], 4)}, {_fmt(sep['eer_ci95'][1], 4)}] at cos {_fmt(sep['eer_threshold_cos'], 3)} |")
        if c.get("platt_fit"):
            pf = c["platt_fit"]
            L.append(f"| Platt calibration (fit on {c.get('platt_fit_on')}) | P = sigmoid({_fmt(pf['a'], 3)}·cos {_fmt(pf['b'], 3)}); p=0.5 at cos {_fmt(pf['threshold_cos_at_p0.5'], 3)}; Brier {_fmt(pf['brier'], 3)} |")
        if c.get("platt_calibration_on_targets"):
            pe = c["platt_calibration_on_targets"]
            L.append(f"| Calibration check on target centroid pairs | Brier {_fmt(pe['brier'], 3)}, log-loss {_fmt(pe['log_loss'], 3)}, mean p(same) {_fmt(pe['mean_pred_same'], 3)}, mean p(diff) {_fmt(pe['mean_pred_diff'], 3)} |")
        if p.get("overall"):
            po = p["overall"]
            L.append(f"| Pairwise same-voice / cross-voice / gap | {_fmt(po['same_mean'], 3)} / {_fmt(po['diff_mean'], 3)} / {_fmt(po['gap_raw'], 3)} (n pairs {po['n_same']}/{po['n_diff']}) |")
            psep = po["separation"]
            L.append(f"| Pairwise ROC-AUC / EER | {_fmt(psep['roc_auc'], 4)} / {_fmt(psep['eer'], 4)} at cos {_fmt(psep['eer_threshold_cos'], 3)} |")
        L.append("")
        L.append("| Speaker | n targets | Same-voice (centroid) | Cross-voice | Gap |")
        L.append("|---|---:|---|---|---|")
        for v in speakers:
            ps = c["per_speaker"].get(v, {})
            if not ps.get("n_targets"):
                continue
            lo, hi = _pair(ps.get("same_voice_ci95"))
            L.append(f"| {v} | {ps['n_targets']} | {_fmt(ps['same_voice_mean'], 3)} [{_fmt(lo, 3)}, {_fmt(hi, 3)}] | "
                     f"{_fmt(ps['cross_voice_mean'], 3)} | {_fmt(ps['gap_raw'], 3)} |")
        L.append("")
        if sim.get("student_cross_draw_same_sentence"):
            cd = sim["student_cross_draw_same_sentence"]
            L.append(f"Cross-draw same-sentence anchor (same model/voice/sentence, 2 independent draws; n={cd['n']}): "
                     f"**{_fmt(cd['mean'], 3)}** [{_fmt(cd['ci95'][0], 3)}, {_fmt(cd['ci95'][1], 3)}]. Stochasticity ceiling for same-speaker similarity.")
            L.append("")
        if sim.get("teacher_anchors"):
            ta = sim["teacher_anchors"]
            L.append("**Teacher anchors (Kokoro reference clips)**")
            L.append("")
            L.append("| Quantity | Value |")
            L.append("|---|---|")
            if ta.get("centroid") and ta["centroid"].get("overall"):
                to = ta["centroid"]["overall"]
                L.append(f"| Same-voice cross-sentence (centroid) | {_fmt(to['same_mean'], 3)} (n={to['n_same']}) |")
                L.append(f"| Cross-voice (centroid) | {_fmt(to['diff_mean'], 3)} (n={to['n_diff']}) |")
                lo, hi = _pair(to.get("gap_ci95"))
                L.append(f"| **Gap** | **{_fmt(to['gap_raw'], 3)}** [{_fmt(lo, 3)}, {_fmt(hi, 3)}] |")
                tsep = to["separation"]
                L.append(f"| ROC-AUC / EER | {_fmt(tsep['roc_auc'], 4)} / {_fmt(tsep['eer'], 4)} at cos {_fmt(tsep['eer_threshold_cos'], 3)} |")
            if ta.get("pairwise"):
                tp = ta["pairwise"]
                L.append(f"| Pairwise same-voice / cross-voice / gap | {_fmt(tp['same_mean'], 3)} / {_fmt(tp['diff_mean'], 3)} / {_fmt(tp['gap_raw'], 3)} |")
                L.append(f"| Pairwise ROC-AUC / EER | {_fmt(tp['separation']['roc_auc'], 4)} / {_fmt(tp['separation']['eer'], 4)} |")
            if ta.get("cross_draw_same_sentence"):
                td = ta["cross_draw_same_sentence"]
                L.append(f"| Cross-draw same-sentence (teacher, n={td['n']}) | {_fmt(td['mean'], 3)} [{_fmt(td['ci95'][0], 3)}, {_fmt(td['ci95'][1], 3)}] |")
            L.append("")
        if sim.get("student_vs_teacher"):
            sv = sim["student_vs_teacher"]
            L.append("**Student vs teacher (cross-model; targets are disjoint sentences from teacher refs)**")
            L.append("")
            L.append("| Speaker | n targets | Student vs teacher same-voice | Cross-voice | Gap |")
            L.append("|---|---:|---|---|---|")
            for v in speakers:
                ps = sv["per_speaker"].get(v, {})
                if not ps.get("n_targets"):
                    continue
                lo, hi = _pair(ps.get("same_voice_ci95"))
                L.append(f"| {v} | {ps['n_targets']} | {_fmt(ps['same_voice_mean'], 3)} [{_fmt(lo, 3)}, {_fmt(hi, 3)}] | "
                         f"{_fmt(ps['cross_voice_mean'], 3)} | {_fmt(ps['gap_raw'], 3)} |")
            L.append("")
            if sv.get("overall"):
                so = sv["overall"]
                ssep = so["separation"]
                L.append(f"- Overall student-vs-teacher same-voice **{_fmt(so['same_mean'], 3)}**, cross-voice {_fmt(so['diff_mean'], 3)}, "
                         f"gap **{_fmt(so['gap_raw'], 3)}** (n targets {sv['n_targets']}, teacher refs {sv['teacher_ref_clips']}).")
                L.append(f"- Separation of the target teacher voice: ROC-AUC {_fmt(ssep['roc_auc'], 4)}, EER {_fmt(ssep['eer'], 4)} at cos {_fmt(ssep['eer_threshold_cos'], 3)}.")
            same_sentence = sv.get("same_sentence", {})
            ss = same_sentence.get("same_voice", {})
            if ss.get("mean") is not None:
                lo, hi = _pair(ss.get("ci95"))
                L.append(f"- Same-sentence same-voice student-vs-teacher (n={ss['n']}): **{_fmt(ss['mean'], 3)}** [{_fmt(lo, 3)}, {_fmt(hi, 3)}] "
                         f"(cross-voice same-sentence: {_fmt(same_sentence.get('cross_voice', {}).get('mean'), 3)}; "
                         f"EER {_fmt((same_sentence.get('separation') or {}).get('eer'), 4)}) — inflated by matching content; the cross-sentence score is the honest one.")
            cal = sv.get("calibrated") or {}
            if cal:
                L.append("")
                L.append("| Calibrated quantity | Value |")
                L.append("|---|---|")
                for k, v in cal.items():
                    if isinstance(v, dict):
                        L.append(f"| {k} | same {_fmt(v.get('same_mean'), 3)} / cross {_fmt(v.get('diff_mean'), 3)} |")
                    else:
                        L.append(f"| {k} | {_fmt(v, 4) if isinstance(v, (int, float)) else v} |")
            L.append("")
        L.append("")
    if report["speaker_similarity"].get("cross_encoder_agreement"):
        L.append("### Cross-encoder agreement")
        L.append("")
        L.append("```json")
        L.append(json.dumps(report["speaker_similarity"]["cross_encoder_agreement"], indent=2))
        L.append("```")
        L.append("")
    if report["speaker_similarity"].get("errors"):
        L.append(f"Encoder errors: `{report['speaker_similarity']['errors']}`")
        L.append("")

    d = report.get("dtw_vs_teacher")
    if isinstance(d, dict) and "overall" in d:
        L.append("## 6. Log-mel DTW vs Kokoro teacher (same sentence, same voice)")
        L.append("")
        L.append(f"Method: {d['method']}.")
        L.append("")
        L.append("| Speaker | n | Raw log-mel L1 | DTW log-mel L1 | |Δdur| ms |")
        L.append("|---|---:|---:|---:|---:|")
        for name, g in [("**Overall**", d["overall"])] + [(v, d["per_speaker"].get(v, {"n": 0})) for v in speakers]:
            if not g.get("n"):
                continue

            def gm(k: str) -> str:
                x = g.get(k)
                return _fmt_ci(x["mean"], x["ci95"], 3) if isinstance(x, dict) else "n/a"
            L.append(f"| {name} | {g['n']} | {gm('raw_logmel_l1')} | {gm('dtw_logmel_l1')} | {gm('abs_duration_delta_ms')} |")
        L.append("")

    sto = report.get("stochasticity") or {}
    if sto.get("student_draw2"):
        s = sto["student_draw2"]
        L.append("## 7. Run-to-run stochasticity (second independent draw)")
        L.append("")
        L.append(f"n={s['n']} clips, speakers={s['speakers']}. {s['note']}")
        L.append("")
        rows_tbl = []
        for k in ("duration_s", "f0_mean_hz", "voiced_fraction", "hnr_2_4khz_db", "hnr_1_9khz_db", "energy_db_mean", "rms_dbfs"):
            if k in s.get("acoustic", {}):
                a = s["acoustic"][k]; pd = a["paired_delta"]
                rows_tbl.append(f"| acoustic {k} | {_fmt(a['draw1_mean'], 3)} | {_fmt(a['draw2_mean'], 3)} | {_fmt(pd['delta_mean'], 3)} [{_fmt(pd['ci95'][0], 3)}, {_fmt(pd['ci95'][1], 3)}] |")
        for uname, u in s.get("utmos", {}).items():
            if "paired_delta" in u:
                pd = u["paired_delta"]
                rows_tbl.append(f"| UTMOS {uname} | {_fmt(u['draw1_mean'], 3)} | {_fmt(u['draw2_mean'], 3)} | {_fmt(pd['delta_mean'], 3)} [{_fmt(pd['ci95'][0], 3)}, {_fmt(pd['ci95'][1], 3)}] |")
        if rows_tbl:
            L.append("| Metric | Draw 1 | Draw 2 | Paired Δ (draw2 − draw1) [95% CI] |")
            L.append("|---|---:|---:|---|")
            L.extend(rows_tbl)
            L.append("")
        for rn, a in s.get("asr", {}).items():
            if "paired_bootstrap" in a:
                pb = a["paired_bootstrap"]
                L.append(f"- ASR {rn}: WER draw1 {_fmt(a['wer_draw1'], 2, True)}% vs draw2 {_fmt(a['wer_draw2'], 2, True)}% "
                         f"(n={a['n']}, paired Δ {_fmt(pb['delta'], 2, True)} pp, p={_fmt(pb['p_two_sided'], 3)}).")
        for enc, cd in (s.get("speaker_cross_draw") or {}).items():
            if cd:
                L.append(f"- {enc} cross-draw same-sentence cosine: {_fmt(cd['mean'], 3)} [{_fmt(cd['ci95'][0], 3)}, {_fmt(cd['ci95'][1], 3)}] (n={cd['n']}).")
        L.append("")

    eng = report.get("engineering")
    if eng and eng.get("generation_timing"):
        g = eng["generation_timing"]
        L.append("## 8. Engineering: ONNX synthesis timing and verification")
        L.append("")
        L.append(f"Model: `{g.get('model')}` ({g.get('model_mb')} MB), onnxruntime {g.get('onnxruntime')}, {g.get('threads')} CPU thread, "
                 f"reps={g.get('reps')}, n={g.get('n_utts')} held-out sentences per voice.")
        L.append("")
        L.append("| Voice | Cold load s | Audio s | Synth s | RTF | ×RT | Latency mean ms | p50 ms | p95 ms | Duration mean s |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for v, r in (g.get("voice_timing") or {}).items():
            L.append(f"| {v} | {_fmt(r.get('cold_load_s'), 3)} | {_fmt(r.get('audio_s'), 1)} | {_fmt(r.get('synth_s'), 2)} | "
                     f"{_fmt(r.get('rtf'), 4)} | {_fmt(r.get('x_realtime'), 1)} | {_fmt(r.get('latency_ms_mean'), 1)} | "
                     f"{_fmt(r.get('latency_ms_p50'), 1)} | {_fmt(r.get('latency_ms_p95'), 1)} | {_fmt(r.get('duration_s_mean'), 2)} |")
        L.append("")
        br = g.get("baseline_report_ref")
        if br:
            L.append("Verification against the committed `results/baseline_v13/onnx_af_heart/baseline_report.json` (af_heart, int8):")
            L.append("")
            L.append("| Quantity | Reported | Re-measured | Δ |")
            L.append("|---|---:|---:|---:|")
            for k in br.get("reported_int8", {}):
                L.append(f"| {k} | {_fmt(br['reported_int8'].get(k), 4)} | {_fmt(br['remeasured_af_heart'].get(k), 4)} | {_fmt(br.get('delta', {}).get(k), 4)} |")
            L.append("")
        dc = g.get("determinism_check")
        if dc:
            L.append(f"Stochasticity: ONNX head has an unseeded noise source. Canonical af_heart WAVs vs a new draw: "
                     f"length match {dc.get('canonical_vs_new_draw_length_match')}/{dc.get('n')}, waveform cosine "
                     f"{_fmt(dc.get('waveform_cos_mean'), 4)} [{_fmt(dc.get('waveform_cos_min'), 4)}, {_fmt(dc.get('waveform_cos_max'), 4)}]; "
                     f"second draw on {dc.get('draw2_n')} clips cosine {_fmt(dc.get('draw2_cos_mean'), 4)}.")
            L.append("")
        L.append("")

    L.append("## Notes and caveats")
    L.append("")
    L.append("- Raw ECAPA/WavLM cosine similarity is encoder-specific and pair-type-specific; compare only with the same-encoder anchors.")
    L.append("- The anchor protocol uses the evaluated audio itself as reference (self-anchor); student-vs-teacher uses Kokoro reference clips for the first sentences only.")
    L.append("- Platt-calibrated probabilities are relative to the anchor pairs used to fit them; they are not a universal same-speaker probability.")
    L.append("- Teacher reference clips come from Kokoro-82M with the released voicepacks and the same held-out phoneme strings; the teacher is stochastic and seeded where stated.")
    L.append("- WER/CER use Whisper (a pretrained ASR model) with upstream wer.py normalisation; large-v3 spelling and number formatting can dominate sub-point differences.")
    L.append("- UTMOS models are trained mostly on English naturalness ratings; UTMOSv2 averages random 3 s crops over repetitions. Use only for relative comparisons with the same predictor.")
    L.append("- HNR is a diagnostic for the upper-band buzz artefact (upstream `harm_loss` definition); it is sensitive to F0 estimation and to the noise draw, so use the set mean rather than single clips.")
    L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Calibrated evaluation suite for Paradee Voice WAV directories.")
    ap.add_argument("--manifest", required=True, help="JSONL rows: id, text, speaker_id, split, optional phonemes/audio")
    ap.add_argument("--audio-dir", required=True, help="directory with <speaker_id>/<id>.wav (or <id>.wav / manifest audio path)")
    ap.add_argument("--out", required=True, help="output directory for report.json, report.md, hypotheses.jsonl")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--split", default=None, help="only evaluate rows with this split")
    ap.add_argument("--limit-per-speaker", type=int, default=None, help="smoke testing: first N rows per speaker")
    ap.add_argument("--teacher-manifest", default=None, help="JSONL for teacher reference clips")
    ap.add_argument("--teacher-dir", default=None, help="directory for teacher reference clips")
    ap.add_argument("--teacher-draw2-manifest", default=None)
    ap.add_argument("--teacher-draw2-dir", default=None)
    ap.add_argument("--draw2-manifest", default=None, help="JSONL for a second student draw (same speaker/id keys)")
    ap.add_argument("--draw2-dir", default=None)
    ap.add_argument("--encode-speakers", default="ecapa", help="comma list: ecapa,wavlm,resnet or none")
    ap.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    ap.add_argument("--anchor-ref-clips", type=int, default=30, help="reference clips per speaker for the anchor protocol")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--acoustic-workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--utmos", default="utmos22_strong", help="comma list: utmosv2,utmos22_strong or none")
    ap.add_argument("--utmosv2-reps", type=int, default=5)
    ap.add_argument("--asr-runs", default="none", help="comma list of backend:model[@N], e.g. faster:large-v3,openai:base,openai:large-v3@50")
    ap.add_argument("--cache-dir", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    config = vars(args).copy()
    config["encoders"] = [e.strip() for e in args.encode_speakers.split(",") if e.strip()]
    config["utmos"] = [u.strip() for u in args.utmos.split(",") if u.strip()]
    config["asr_runs"] = [s.strip() for s in args.asr_runs.split(",") if s.strip()]
    report = run_evaluation(config)
    print(json.dumps({"out": args.out, "n": report["meta"]["n_utterances"],
                      "elapsed_s": report["meta"]["elapsed_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
