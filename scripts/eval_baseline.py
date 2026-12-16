#!/usr/bin/env python3
"""Baseline v1.3 data generation + teacher references + evaluation driver.

Stages
------
generate : run the released Paradee-8M v1.3 int8 ONNX graph on the 200 upstream
           held-out sentences for the 4 English voices (af_heart, bf_isabella,
           am_puck, bm_fable), verify the existing af_heart baseline WAVs,
           measure cold start / RTF / latency on one CPU thread (verifying
           ``results/baseline_v13/onnx_af_heart/baseline_report.json``) and
           produce a second independent af_heart draw (30 clips) for the
           stochasticity anchor.  WAVs are written only if missing (or
           ``--force``), so re-running only refreshes the timing report.
           ``af_heart`` uses the canonical WAVs already in
           ``results/baseline_v13/onnx_af_heart/paradee_int8`` (copied once).
teacher  : synthesize Kokoro-82M teacher reference clips (10 held-out
           sentences x 4 voices, plus a second seeded draw) with the released
           voicepacks and the upstream held-out phoneme strings.  Runs on GPU
           (needed in Modal; requires kokoro + torch).
eval     : build/refresh the manifests and run ``scripts/eval_suite.py`` with
           ECAPA + WavLM anchors, UTMOSv2 + UTMOS22-strong, Whisper (large-v3
           via faster-whisper; base and subset large-v3 via openai-whisper),
           DTW vs teacher and run-to-run stochasticity checks.  Runs on GPU in
           Modal; also usable on CPU with reduced model set.
all      : teacher + eval (for Modal).

Examples
--------
Local generation + timing (CPU):
    .venv/bin/python scripts/eval_baseline.py --stage generate

Modal (from the modal_eval.py entrypoint):
    modal run modal_eval.py --stage all
    modal run modal_eval.py --stage smoke
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

DEFAULT_HELDOUT = _REPO / "vendor/paradee/training/data/heldout_200.jsonl"
DEFAULT_ASSETS = _REPO / "assets/paradee_v13"
ENGLISH_VOICES = ["af_heart", "bf_isabella", "am_puck", "bm_fable"]
BASELINE_V13_AF_HEART = _REPO / "results/baseline_v13/onnx_af_heart/paradee_int8"
BASELINE_REPORT = _REPO / "results/baseline_v13/onnx_af_heart/baseline_report.json"
SR = 24000


def log(msg: str) -> None:
    print(f"[eval_baseline {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------


def build_student_manifest(
    heldout_path: str | Path, voices: list[str], out_path: str | Path, audio_prefix: str = ""
) -> list[dict[str, Any]]:
    held = load_jsonl(heldout_path)
    rows = []
    for v in voices:
        for r in held:
            rows.append({
                "id": r["id"], "speaker_id": v, "text": r["text"], "phonemes": r["phonemes"],
                "split": "heldout", "audio": f"{audio_prefix}{v}/{r['id']}.wav",
            })
    write_jsonl(out_path, rows)
    return rows


def build_draw2_manifest(
    heldout_path: str | Path, out_path: str | Path, n_clips: int = 30, voice: str = "af_heart",
    audio_prefix: str = "af_heart_draw2/",
) -> list[dict[str, Any]]:
    held = load_jsonl(heldout_path)[:n_clips]
    rows = [{
        "id": r["id"], "speaker_id": voice, "text": r["text"], "phonemes": r["phonemes"],
        "split": "heldout_draw2", "audio": f"{audio_prefix}{r['id']}.wav",
    } for r in held]
    write_jsonl(out_path, rows)
    return rows


# ---------------------------------------------------------------------------
# Stage: generate (ONNX, CPU, 1 thread)
# ---------------------------------------------------------------------------


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    a = a[:n].astype(np.float64); b = b[:n].astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def stage_generate(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort
    import soundfile as sf

    root = Path(args.root)
    audio_root = Path(args.audio_root or (root / "audio"))
    stoch_root = Path(args.stochastic_root or (root / "audio_stochastic"))
    audio_root.mkdir(parents=True, exist_ok=True)
    stoch_root.mkdir(parents=True, exist_ok=True)

    assets = Path(args.assets)
    model_path = assets / "onnx/paradee_int8.onnx"
    cfg = json.load(open(assets / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    voices = [v for v in cfg["voices"] if v in ENGLISH_VOICES][:4]
    held = load_jsonl(args.heldout)
    assert len(held) == 200, f"expected 200 held-out rows, got {len(held)}"
    log(f"generate: model={model_path} voices={voices} n={len(held)}")
    report: dict[str, Any] = {
        "model": str(model_path), "model_bytes": model_path.stat().st_size,
        "model_mb": round(model_path.stat().st_size / 1e6, 3),
        "voices": voices, "n_utts": len(held), "reps": int(args.reps), "threads": 1,
        "onnxruntime": ort.__version__, "numpy": np.__version__,
        "python": platform.python_version(), "machine": platform.machine(),
        "cpu_count": os_cpu_count(), "heldout": str(args.heldout),
        "notes": "Paradee v1.3 int8 ONNX contains an unseeded RandomNormalLike in the head (noise source): waveform draws differ run to run (~0.95 cosine), durations are deterministic.",
        "voice_timing": {}, "existing_af_heart_check": {}, "determinism_check": {},
    }

    # canonical af_heart WAVs (already produced by scripts/baseline_onnx.py)
    src = Path(args.af_heart_canonical)
    dst = audio_root / "af_heart"
    dst.mkdir(parents=True, exist_ok=True)
    if src.exists() and sorted(src.glob("held_*.wav")):
        files = sorted(src.glob("held_*.wav"))
        for f in files:
            if not (dst / f.name).exists() or args.force:
                shutil.copy2(f, dst / f.name)
        bad, durs, peaks, rmsv = [], [], [], []
        clip99, n_samp = 0, 0
        for f in files:
            x, sr = sf.read(f, dtype="float32")
            if sr != SR or x.ndim != 1:
                bad.append((f.name, sr, x.shape))
            if not np.isfinite(x).all():
                bad.append((f.name, "nonfinite"))
            durs.append(len(x) / SR); peaks.append(float(np.abs(x).max())); rmsv.append(float(np.sqrt((x ** 2).mean())))
            clip99 += int((np.abs(x) >= 0.99).sum()); n_samp += len(x)
        report["existing_af_heart_check"] = {
            "source_dir": str(src), "n": len(files), "bad": bad[:10],
            "duration_s_mean": round(float(np.mean(durs)), 5), "duration_s_sum": round(float(np.sum(durs)), 2),
            "peak_max": round(float(np.max(peaks)), 4), "rms_mean": round(float(np.mean(rmsv)), 5),
            "clipping_frac_ge_0.99": clip99 / max(n_samp, 1),
            "bytes": int(sum(f.stat().st_size for f in files)),
        }
        log(f"canonical af_heart: {json.dumps(report['existing_af_heart_check'])}")

    def make_ids(r: dict[str, Any]) -> list[int]:
        return [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]

    def make_sess():
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])

    for vi, v in enumerate(voices):
        t0 = time.perf_counter()
        sess = make_sess()
        cold = time.perf_counter() - t0
        vdir = audio_root / v
        vdir.mkdir(parents=True, exist_ok=True)
        missing = [r["id"] for r in held if not (vdir / f"{r['id']}.wav").exists()]
        write = (vi > 0) and (bool(missing) or args.force)
        times: list[float] = []
        durs: list[float] = []
        refs: dict[str, np.ndarray] = {}
        for rep in range(int(args.reps)):
            for r in held:
                ids = make_ids(r)
                feed = {
                    "input_ids": np.array([ids], dtype=np.int64),
                    "speed": np.array([1.0], dtype=np.float32),
                    "voice": np.array([vi], dtype=np.int64),
                }
                t = time.perf_counter()
                y = sess.run(None, feed)[0][0].astype(np.float32)
                dt = time.perf_counter() - t
                if rep == int(args.reps) - 1:
                    times.append(dt); durs.append(len(y) / SR)
                    if vi > 0 and write:
                        sf.write(vdir / f"{r['id']}.wav", y, SR)
                    elif vi == 0:
                        refs[r["id"]] = y
        audio_s = float(sum(durs)); synth_s = float(sum(times)); lat = np.array(times) * 1000.0
        rv = {
            "cold_load_s": round(cold, 3), "n_utts": len(held),
            "audio_s": round(audio_s, 2), "synth_s": round(synth_s, 3),
            "rtf": round(synth_s / audio_s, 4), "x_realtime": round(audio_s / synth_s, 2),
            "latency_ms_mean": round(float(lat.mean()), 2),
            "latency_ms_p50": round(float(np.median(lat)), 2),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
            "latency_ms_std": round(float(lat.std(ddof=1)), 2),
            "duration_s_mean": round(float(np.mean(durs)), 2),
            "duration_s_min": round(float(np.min(durs)), 2),
            "duration_s_max": round(float(np.max(durs)), 2),
            "duration_s_sum": round(audio_s, 2),
            "wavs_written": (len(held) if write else 0),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        }
        report["voice_timing"][v] = rv
        log(f"voice {v}: {json.dumps(rv)}")
        if vi == 0 and src.exists():
            cosl, maxdiff, lenmatch = [], [], 0
            for r in held:
                x, _sr = sf.read(src / f"{r['id']}.wav", dtype="float32")
                y = refs[r["id"]]
                if len(x) == len(y):
                    lenmatch += 1
                    maxdiff.append(float(np.abs(x - y).max()))
                cosl.append(_cos(x, y))
            report["determinism_check"] = {
                "n": len(held), "canonical_vs_new_draw_length_match": lenmatch,
                "waveform_cos_mean": round(float(np.mean(cosl)), 4),
                "waveform_cos_min": round(float(np.min(cosl)), 4),
                "waveform_cos_max": round(float(np.max(cosl)), 4),
                "maxdiff_mean": round(float(np.mean(maxdiff)), 4) if maxdiff else None,
            }
            log(f"af_heart determinism: {json.dumps(report['determinism_check'])}")
            # second independent draw for the first `draw2_count` utterances
            d2dir = stoch_root / "af_heart_draw2"
            d2dir.mkdir(parents=True, exist_ok=True)
            n2 = int(args.draw2_count)
            cos2 = []
            for r in held[:n2]:
                ids = make_ids(r)
                y = sess.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                                    "speed": np.array([1.0], dtype=np.float32),
                                    "voice": np.array([0], dtype=np.int64)})[0][0].astype(np.float32)
                if args.force or not (d2dir / f"{r['id']}.wav").exists():
                    sf.write(d2dir / f"{r['id']}.wav", y, SR)
                x, _sr = sf.read(src / f"{r['id']}.wav", dtype="float32")
                cos2.append(_cos(x, y))
            report["determinism_check"]["draw2_n"] = n2
            report["determinism_check"]["draw2_cos_mean"] = round(float(np.mean(cos2)), 4)
            report["determinism_check"]["draw2_cos_min"] = round(float(np.min(cos2)), 4)
            log(f"draw2 cos mean={np.mean(cos2):.4f} min={np.min(cos2):.4f}")

    # compare with the committed baseline_report.json (voice 0 / af_heart)
    br_path = Path(args.baseline_report)
    if br_path.exists():
        br = json.load(open(br_path, encoding="utf-8"))
        runs = br.get("runs", [])
        int8 = next((r for r in runs if r.get("model") == "paradee_int8.onnx"), runs[0] if runs else None)
        if int8:
            measured = report["voice_timing"].get("af_heart", {})
            keys = ["cold_load_s", "n_utts", "audio_s", "synth_s", "rtf", "x_realtime",
                    "latency_ms_mean", "latency_ms_p50", "latency_ms_p95", "duration_s_mean"]
            report["baseline_report_ref"] = {
                "path": str(br_path), "environment": br.get("environment"),
                "reported_int8": {k: int8.get(k) for k in keys},
                "remeasured_af_heart": {k: measured.get(k) for k in keys},
                "delta": {k: (round(measured[k] - int8[k], 3) if isinstance(measured.get(k), (int, float)) and isinstance(int8.get(k), (int, float)) else None) for k in keys},
            }
            log(f"baseline_report verification: {json.dumps(report['baseline_report_ref']['delta'])}")

    _write_json(root / "generation_timing.json", report)
    # manifests (student + draw2) next to the audio
    build_student_manifest(args.heldout, voices, root / "manifest.jsonl")
    build_draw2_manifest(args.heldout, root / "draw2_manifest.jsonl", n_clips=int(args.draw2_count))
    log(f"wrote {root/'generation_timing.json'}, manifests; audio under {audio_root}")
    return report


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 0


# ---------------------------------------------------------------------------
# Stage: teacher (Kokoro-82M reference clips, seeded)
# ---------------------------------------------------------------------------


def _kokoro_run(km, ps: str, pack, device: str, speed: float = 1.0) -> np.ndarray:
    """Run Kokoro-82M on a phoneme string with a voicepack; identical to probe_utils.kokoro_run."""
    import torch

    vocab = km.vocab
    ids = torch.LongTensor([[0, *[vocab[c] for c in ps if c in vocab], 0]]).to(device)
    T = ids.shape[1]
    r = pack[T - 3].to(device)
    if r.dim() == 1:
        r = r[None]
    L = torch.full((1,), T, device=device)
    mask = torch.zeros(1, T, dtype=torch.bool, device=device)
    with torch.no_grad():
        bert_dur = km.bert(ids, attention_mask=(~mask).int())
        d_en = km.bert_encoder(bert_dur).transpose(-1, -2)
        s = r[:, 128:]
        d = km.predictor.text_encoder(d_en, s, L, mask)
        x, _ = km.predictor.lstm(d)
        dur = torch.sigmoid(km.predictor.duration_proj(x)).sum(-1)
        pred_dur = torch.round(dur / speed).clamp(min=1).long().squeeze(0)
        idx = torch.repeat_interleave(torch.arange(T, device=device), pred_dur)
        aln = torch.zeros(T, idx.shape[0], device=device)
        aln[idx, torch.arange(idx.shape[0], device=device)] = 1
        aln = aln[None]
        en = d.transpose(-1, -2) @ aln
        F0, Nn = km.predictor.F0Ntrain(en, s)
        t_en = km.text_encoder(ids, L, mask)
        asr = t_en @ aln
        audio = km.decoder(asr, F0, Nn, r[:, :128]).squeeze()
    return audio.detach().float().cpu().numpy()


def stage_teacher(args: argparse.Namespace) -> dict[str, Any]:
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from kokoro import KPipeline

    root = Path(args.root)
    teacher_root = Path(args.teacher_root or (root / "teacher_refs"))
    draw2_root = Path(args.teacher_draw2_root or (root / "teacher_refs_draw2"))
    teacher_root.mkdir(parents=True, exist_ok=True)
    draw2_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        log("CUDA not available; teacher synthesis falls back to CPU")
        device = "cpu"

    held = load_jsonl(args.heldout)[: int(args.n_teacher)]
    voices = ENGLISH_VOICES
    log(f"teacher: Kokoro-82M on {device}; {len(voices)} voices x {len(held)} sentences x 2 draws")
    pipe = KPipeline(lang_code="a", device=str(device), repo_id="hexgrad/Kokoro-82M")
    km = pipe.model.eval()
    packs = {}
    for v in voices:
        p = hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt")
        packs[v] = torch.load(p, map_location="cpu", weights_only=True).float()

    rows, rows_d2 = [], []
    per_voice: dict[str, Any] = {}
    t_all = time.time()
    for vi, v in enumerate(voices):
        vdir = teacher_root / v
        vdir_d2 = draw2_root / v
        vdir.mkdir(parents=True, exist_ok=True)
        vdir_d2.mkdir(parents=True, exist_ok=True)
        durs, durs2, cosl = [], [], []
        t0 = time.time()
        for j, r in enumerate(held):
            ps, pack = r["phonemes"], packs[v]
            seed1 = 1000 + 100 * vi + j
            torch.manual_seed(seed1); torch.cuda.manual_seed_all(seed1); np.random.seed(seed1 % (2 ** 32))
            y1 = _kokoro_run(km, ps, pack, device)
            seed2 = 1050 + 100 * vi + j
            torch.manual_seed(seed2); torch.cuda.manual_seed_all(seed2); np.random.seed(seed2 % (2 ** 32))
            y2 = _kokoro_run(km, ps, pack, device)
            if args.force or not (vdir / f"{r['id']}.wav").exists():
                sf.write(vdir / f"{r['id']}.wav", y1, SR)
            if args.force or not (vdir_d2 / f"{r['id']}.wav").exists():
                sf.write(vdir_d2 / f"{r['id']}.wav", y2, SR)
            durs.append(len(y1) / SR); durs2.append(len(y2) / SR)
            n = min(len(y1), len(y2))
            cosl.append(float(y1[:n] @ y2[:n] / (np.linalg.norm(y1[:n]) * np.linalg.norm(y2[:n]) + 1e-12)))
            rows.append({"id": r["id"], "speaker_id": v, "text": r["text"], "phonemes": r["phonemes"],
                         "split": "teacher_ref", "audio": f"{v}/{r['id']}.wav", "seed": seed1})
            rows_d2.append({"id": r["id"], "speaker_id": v, "text": r["text"], "phonemes": r["phonemes"],
                            "split": "teacher_ref_draw2", "audio": f"{v}/{r['id']}.wav", "seed": seed2})
        per_voice[v] = {
            "n": len(held), "elapsed_s": round(time.time() - t0, 2),
            "duration_s_mean": round(float(np.mean(durs)), 3),
            "duration_s_mean_draw2": round(float(np.mean(durs2)), 3),
            "draw1_vs_draw2_waveform_cos_mean": round(float(np.mean(cosl)), 4),
        }
        log(f"teacher {v}: {json.dumps(per_voice[v])}")
    write_jsonl(teacher_root / "manifest.jsonl", rows)
    write_jsonl(draw2_root / "manifest.jsonl", rows_d2)
    meta = {
        "teacher": "hexgrad/Kokoro-82M",
        "voices": voices,
        "n_sentences": len(held),
        "sentences": [r["id"] for r in held],
        "seeds": {"draw1": "1000 + 100*voice_index + sentence_index", "draw2": "1050 + 100*voice_index + sentence_index"},
        "phonemes": "upstream training/data/heldout_200.jsonl G2P strings (same for all voices, as in probe_oracle.py)",
        "sample_rate": SR,
        "device": device,
        "torch": torch.__version__,
        "elapsed_s": round(time.time() - t_all, 1),
        "per_voice": per_voice,
        "stochasticity_note": "Kokoro decoder noise is seeded with torch.manual_seed before each draw; draw2 is seeded differently and gives a cross-draw same-sentence anchor",
    }
    _write_json(teacher_root / "teacher_synthesis.json", meta)
    log(f"wrote teacher refs: {teacher_root} ({len(rows)} clips) + draw2: {draw2_root}")
    return meta


# ---------------------------------------------------------------------------
# Stage: evaluate (calls eval_suite.run_evaluation)
# ---------------------------------------------------------------------------


def stage_eval(args: argparse.Namespace) -> dict[str, Any]:
    import eval_suite as ev

    root = Path(args.root)
    audio_root = Path(args.audio_root or (root / "audio"))
    teacher_root = Path(args.teacher_root or (root / "teacher_refs"))
    teacher_draw2_root = Path(args.teacher_draw2_root or (root / "teacher_refs_draw2"))
    eval_out = Path(args.eval_out or (root / "eval"))
    manifest = Path(args.generation_manifest or (root / "manifest.jsonl"))
    if not manifest.exists():
        # build from heldout + voices
        held = load_jsonl(args.heldout)
        rows = []
        for v in ENGLISH_VOICES:
            for r in held:
                rows.append({"id": r["id"], "speaker_id": v, "text": r["text"], "phonemes": r["phonemes"],
                             "split": "heldout", "audio": f"{v}/{r['id']}.wav"})
        write_jsonl(manifest, rows)
    draw2_manifest = Path(args.draw2_manifest or (root / "draw2_manifest.jsonl"))
    if not draw2_manifest.exists():
        build_draw2_manifest(args.heldout, draw2_manifest, n_clips=int(args.draw2_count))
    config: dict[str, Any] = {
        "manifest": str(manifest),
        "audio_dir": str(audio_root),
        "out": str(eval_out),
        "run_name": args.run_name or "baseline_v13_int8",
        "teacher_manifest": str(teacher_root / "manifest.jsonl") if (teacher_root / "manifest.jsonl").exists() else None,
        "teacher_dir": str(teacher_root) if (teacher_root / "manifest.jsonl").exists() else None,
        "teacher_draw2_manifest": str(teacher_draw2_root / "manifest.jsonl") if (teacher_draw2_root / "manifest.jsonl").exists() else None,
        "teacher_draw2_dir": str(teacher_draw2_root) if (teacher_draw2_root / "manifest.jsonl").exists() else None,
        "draw2_manifest": str(draw2_manifest) if draw2_manifest.exists() else None,
        "draw2_dir": str(Path(args.stochastic_root or (root / "audio_stochastic"))),
        "encoders": [e.strip() for e in args.encoders.split(",") if e.strip()],
        "utmos": [u.strip() for u in args.utmos.split(",") if u.strip()],
        "asr_runs": [s.strip() for s in args.asr_runs.split(",") if s.strip()],
        "anchor_ref_clips": int(args.anchor_ref_clips),
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
        "limit_per_speaker": args.limit_per_speaker,
        "device": resolve_device(args.device),
        "acoustic_workers": int(args.acoustic_workers),
        "cache_dir": str(Path(args.cache_dir or (root / "cache"))),
        "utmosv2_reps": int(args.utmosv2_reps),
        "utmosv2_batch_size": int(args.utmosv2_batch_size),
        "utmosv2_workers": int(args.utmosv2_workers),
    }
    log("eval config: " + json.dumps({k: v for k, v in config.items() if k not in ("manifest",)}, default=str))
    report = ev.run_evaluation(config)

    # attach engineering/timing evidence to the report and re-render markdown
    timing_path = Path(args.timing_json or (root / "generation_timing.json"))
    if getattr(args, "no_timing", False):
        timing_path = Path("/nonexistent/__skip__")
    if timing_path.exists():
        try:
            report["engineering"] = {
                "generation_timing": json.load(open(timing_path, encoding="utf-8")),
                "eval_environment": {"host": platform.node(), "python": platform.python_version(),
                                     "torch": report["meta"].get("torch"), "device": resolve_device(args.device)},
            }
            report = ev._jsonable(report)
            (eval_out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            (eval_out / "report.md").write_text(ev.render_markdown(report), encoding="utf-8")
            log(f"attached engineering timing from {timing_path} and re-rendered report")
        except Exception as e:
            log(f"could not attach timing: {type(e).__name__}: {e}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Paradee v1.3 baseline generation, teacher refs and evaluation.")
    ap.add_argument("--stage", choices=["generate", "teacher", "eval", "all"], default="eval")
    ap.add_argument("--root", default=str(_REPO / "results/baseline_eval"), help="baseline_eval working root")
    ap.add_argument("--assets", default=str(DEFAULT_ASSETS))
    ap.add_argument("--heldout", default=str(DEFAULT_HELDOUT))
    ap.add_argument("--af-heart-canonical", default=str(BASELINE_V13_AF_HEART))
    ap.add_argument("--baseline-report", default=str(BASELINE_REPORT))
    ap.add_argument("--device", default="auto", help="cuda, cpu, or auto (cuda if torch+CUDA available)")
    ap.add_argument("--teacher-device", default=None, help="(unused; teacher uses --device)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--draw2-count", type=int, default=30)
    ap.add_argument("--force", action="store_true", help="overwrite existing WAVs / teacher clips")
    ap.add_argument("--n-teacher", type=int, default=10, help="teacher reference sentences per voice")
    # paths (default under --root)
    ap.add_argument("--audio-root", default=None)
    ap.add_argument("--stochastic-root", default=None)
    ap.add_argument("--teacher-root", default=None)
    ap.add_argument("--teacher-draw2-root", default=None)
    ap.add_argument("--eval-out", default=None)
    ap.add_argument("--generation-manifest", default=None)
    ap.add_argument("--draw2-manifest", default=None)
    ap.add_argument("--timing-json", default=None)
    ap.add_argument("--no-timing", action="store_true", help="do not attach baseline ONNX timing to the report (pilot models)")
    ap.add_argument("--cache-dir", default=None)
    # evaluation settings
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--limit-per-speaker", type=int, default=None)
    ap.add_argument("--encoders", default="ecapa,wavlm", help="comma list: ecapa,wavlm,resnet or none")
    ap.add_argument("--utmos", default="utmosv2,utmos22_strong", help="comma list: utmosv2,utmos22_strong or none")
    ap.add_argument("--asr-runs", default="faster:large-v3,openai:base,openai:large-v3@50",
                    help="comma list backend:model[@N]")
    ap.add_argument("--anchor-ref-clips", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--utmosv2-reps", type=int, default=5)
    ap.add_argument("--utmosv2-batch-size", type=int, default=8)
    ap.add_argument("--utmosv2-workers", type=int, default=4)
    ap.add_argument("--acoustic-workers", type=int, default=min(8, os_cpu_count() or 4))
    return ap


def resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "generate":
        stage_generate(args)
    elif args.stage == "teacher":
        stage_teacher(args)
    elif args.stage == "eval":
        stage_eval(args)
    elif args.stage == "all":
        stage_teacher(args)
        stage_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
