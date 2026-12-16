#!/usr/bin/env python3
"""Paradee Voice — evaluation jobs on Modal (baseline v1.3 + reusable harness).

The image is the same base as ``modal_app.py`` (torch, kokoro, speechbrain,
openai-whisper, librosa, torchaudio) plus the evaluation-only dependencies:
faster-whisper (CTranslate2 Whisper), timm and UTMOSv2 (pinned GitHub commit).
Data lives on the shared ``paradee-voice`` volume under ``/data``:
  /data/hf-cache                         Hugging Face cache (ECAPA, Kokoro, WavLM, timm)
  /data/assets/paradee_v13               released Paradee-1.3 ONNX/PyTorch + config
  /data/runs/baseline_eval/audio         student WAVs (uploaded with `modal volume put`)
  /data/runs/baseline_eval/cache         whisper / utmosv2 / embeddings caches
  /data/runs/baseline_eval/teacher_refs  Kokoro teacher reference clips + manifest
  /data/runs/baseline_eval/eval          report.json / report.md / hypotheses.jsonl

Usage (from paradee_voice/):
  modal run modal_eval.py --stage smoke    # 2 clips/voice end-to-end + model downloads/caches
  modal run modal_eval.py --stage bench    # timing of UTMOSv2 / Whisper / acoustic stages
  modal run modal_eval.py --stage full     # full 4-voice x 200 baseline evaluation
  modal run modal_eval.py --stage pilot --root /data/runs/exp_corrected_split   # any pilot checkpoint dir

Upload baseline audio + manifests first:
  modal volume put paradee-voice results/baseline_eval/audio runs/baseline_eval/audio
  modal volume put paradee-voice results/baseline_eval/manifest.jsonl runs/baseline_eval/manifest.jsonl
  modal volume put paradee-voice results/baseline_eval/draw2_manifest.jsonl runs/baseline_eval/draw2_manifest.jsonl
  modal volume put paradee-voice results/baseline_eval/audio_stochastic runs/baseline_eval/audio_stochastic
  modal volume put paradee-voice results/baseline_eval/generation_timing.json runs/baseline_eval/generation_timing.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "paradee-voice-eval"
VOLUME_NAME = "paradee-voice"
DATA = Path("/data")
HF_CACHE = DATA / "hf-cache"
EVAL_ROOT = DATA / "runs/baseline_eval"
SMOKE_ROOT = DATA / "runs/baseline_eval_smoke"
SHARED_CACHE = EVAL_ROOT / "cache"
ROOT = Path(__file__).resolve().parent

UTMOSV2_COMMIT = "cc2700db57bb83ee13dc31ebe1b868c254e15d09"  # sarulab-speech/UTMOSv2 main, 2026-04-02

# Base layers identical to modal_app.py so their build cache is reused; the
# second pip layer adds the eval-only packages.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("espeak-ng", "ffmpeg", "git", "libsndfile1")
    .pip_install(
        "torch>=2.4",
        "torchaudio>=2.4",
        "kokoro>=0.9.2",
        "huggingface_hub",
        "soundfile>=0.12",
        "numpy>=1.26",
        "pyyaml>=6.0",
        "datasets>=3.0",
        "pyarrow",
        "tqdm",
        "phonemizer-fork>=3.3.2",
        "espeakng-loader>=0.2.4",
        "misaki[en]>=0.9.4",
        "onnx>=1.16",
        "onnxruntime>=1.18",
        "transformers>=4.40",
        "torchcodec",
        "opencc-python-reimplemented",
    )
    .pip_install("speechbrain==1.1.2", "librosa", "scipy", "jiwer", "openai-whisper", "matplotlib")
    .pip_install("faster-whisper", "timm>=1.0.7", f"utmosv2 @ git+https://github.com/sarulab-speech/UTMOSv2.git@{UTMOSV2_COMMIT}")
    # CTranslate2 (faster-whisper) is linked against CUDA 12; torch here is CUDA 13.
    # Install the pip CUDA-12 runtime libraries so the isolated faster-whisper
    # subprocess (see eval_metrics.FasterWhisperScorer) can find libcublas.so.12.
    .pip_install("nvidia-cublas-cu12", "nvidia-cudnn-cu12", "nvidia-cuda-runtime-cu12")
    .add_local_dir(str(ROOT / "vendor/paradee/training/data"), remote_path="/app/vendor/paradee/training/data")
    .add_local_dir(str(ROOT / "scripts"), remote_path="/app/scripts")
    .add_local_dir(str(ROOT / "src"), remote_path="/app/src")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

ENV = {
    "HF_HOME": str(HF_CACHE),
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "UTMOSV2_CHACHE": str(SHARED_CACHE / "utmosv2"),
    "TORCH_HOME": str(SHARED_CACHE / "torch"),
}


def _run(cmd: list[str], cwd: str = "/app") -> int:
    """Run a subprocess, streaming output to the Modal log."""
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    tail: list[str] = []
    for line in p.stdout:
        print(line, end="", flush=True)
        tail.append(line)
        if len(tail) > 400:
            tail = tail[-200:]
    rc = p.wait()
    print(f"[exit {rc} in {time.time()-t0:.1f}s]", flush=True)
    return rc


@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=600)
def env_smoke() -> str:
    """Check the evaluation environment and model package availability."""
    import importlib
    import platform

    info = {"python": platform.python_version(), "cuda": None, "gpu": None}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:
        info["torch_error"] = str(e)
    for m in ("speechbrain", "transformers", "whisper", "faster_whisper", "utmosv2", "timm", "librosa", "jiwer",
              "torchaudio", "kokoro", "onnxruntime", "huggingface_hub"):
        try:
            mod = importlib.import_module(m)
            info[m] = str(getattr(mod, "__version__", "installed"))
        except Exception as e:
            info[m] = f"MISSING ({type(e).__name__}: {e})"
    try:
        from transformers import WavLMForXVector  # noqa: F401

        info["WavLMForXVector"] = True
    except Exception as e:
        info["WavLMForXVector"] = f"MISSING ({type(e).__name__}: {e})"
    info["eval_root_exists"] = EVAL_ROOT.exists()
    info["audio_uploaded"] = (EVAL_ROOT / "audio/af_heart/held_000.wav").exists()
    return json.dumps(info, indent=2)


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=2400, memory=32768)
def smoke() -> str:
    """Tiny end-to-end run: 2 clips/voice + 2 teacher refs/voice, all models."""
    rc1 = _run([
        sys.executable, "/app/scripts/eval_baseline.py", "--stage", "teacher",
        "--root", str(SMOKE_ROOT), "--n-teacher", "2", "--device", "cuda", "--force",
    ])
    if rc1 != 0:
        vol.commit()
        raise RuntimeError(f"teacher smoke failed rc={rc1}")
    rc2 = _run([
        sys.executable, "/app/scripts/eval_baseline.py", "--stage", "eval",
        "--root", str(SMOKE_ROOT),
        "--audio-root", str(EVAL_ROOT / "audio"),
        "--teacher-root", str(SMOKE_ROOT / "teacher_refs"),
        "--teacher-draw2-root", str(SMOKE_ROOT / "teacher_refs_draw2"),
        "--eval-out", str(SMOKE_ROOT / "eval"),
        "--cache-dir", str(SHARED_CACHE),
        "--generation-manifest", str(EVAL_ROOT / "manifest.jsonl"),
        "--draw2-manifest", str(EVAL_ROOT / "draw2_manifest.jsonl"),
        "--timing-json", str(EVAL_ROOT / "generation_timing.json"),
        "--limit-per-speaker", "2", "--anchor-ref-clips", "1", "--n-boot", "20",
        "--utmosv2-reps", "1", "--encoders", "ecapa,wavlm",
        "--utmos", "utmosv2,utmos22_strong",
        "--asr-runs", "faster:large-v3,openai:base,openai:large-v3@1",
        "--device", "cuda", "--acoustic-workers", "8",
    ])
    vol.commit()
    if rc2 != 0:
        raise RuntimeError(f"eval smoke failed rc={rc2}")
    out = SMOKE_ROOT / "eval"
    summary = {"ok": True, "report_json": str(out / "report.json"), "report_md": str(out / "report.md")}
    if (out / "report.json").exists():
        r = json.loads((out / "report.json").read_text())
        summary["meta"] = r.get("meta")
        summary["warnings"] = {
            "encoders": r.get("speaker_similarity", {}).get("errors"),
            "utmos": r.get("utmos", {}).get("errors"),
            "asr": r.get("asr", {}).get("errors"),
        }
    return json.dumps(summary, indent=2, default=str)


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def full(
    utmos_reps: int = 5,
    utmos_batch: int = 4,
    utmos_workers: int = 8,
    asr_runs: str = "faster:large-v3,openai:large-v3@50,openai:base@50",
) -> str:
    """Full baseline evaluation: 4 voices x 200 held-out utterances.

    Timings measured on L4 in bench/bench2 (2026-12-15): UTMOSv2 ~0.23 s per
    clip per repetition at batch_size=4 / num_workers=8; faster-whisper
    large-v3 ~0.5-0.8 s/clip; openai-whisper large-v3 ~1.4 s/clip; openai
    base ~0.3-0.7 s/clip; acoustic ~0.5 s/clip wall at 8 workers.
    """
    rc = _run([
        sys.executable, "/app/scripts/eval_baseline.py", "--stage", "all",
        "--root", str(EVAL_ROOT),
        "--device", "cuda",
        "--n-teacher", "10",
        "--encoders", "ecapa,wavlm",
        "--utmos", "utmosv2,utmos22_strong",
        "--asr-runs", asr_runs,
        "--anchor-ref-clips", "30", "--n-boot", "1000",
        "--utmosv2-reps", str(utmos_reps),
        "--utmosv2-batch-size", str(utmos_batch),
        "--utmosv2-workers", str(utmos_workers),
        "--acoustic-workers", "8",
        "--cache-dir", str(SHARED_CACHE),
    ])
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"full eval failed rc={rc}")
    out = EVAL_ROOT / "eval"
    summary = {"ok": True, "report_json": str(out / "report.json"), "report_md": str(out / "report.md")}
    if (out / "report.json").exists():
        r = json.loads((out / "report.json").read_text())
        summary["meta"] = r.get("meta")
        summary["warnings"] = {
            "encoders": r.get("speaker_similarity", {}).get("errors"),
            "utmos": r.get("utmos", {}).get("errors"),
            "asr": r.get("asr", {}).get("errors"),
        }
    return json.dumps(summary, indent=2, default=str)


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def bench() -> str:
    """Measure the throughput of the expensive evaluation stages before the full run."""
    import sys as _sys
    import time as _time
    import traceback as _tb

    _sys.path.insert(0, "/app/src")
    _sys.path.insert(0, "/app/scripts")
    from paradee_voice import eval_metrics as em
    import eval_suite as ev

    out: dict = {"nvidia_lib_dirs": em._nvidia_lib_dirs()}
    audio = EVAL_ROOT / "audio" / "af_heart"
    paths = [audio / f"held_{i:03d}.wav" for i in range(64)]
    paths = [str(p) for p in paths if p.exists()]

    # 1) faster-whisper large-v3 (isolated subprocess with CUDA-12 libs)
    try:
        fw = em.FasterWhisperScorer(model_size="large-v3", device="cuda", compute_type="float16",
                                    download_root=str(SHARED_CACHE / "whisper"))
        t0 = _time.time(); texts = fw.transcribe_files(paths[:16]); dt = _time.time() - t0
        out["faster_whisper_large_v3"] = {"ok": True, "n": 16, "elapsed_s": round(dt, 2),
                                          "s_per_clip": round(dt / 16, 3), "sample": texts[:2]}
    except Exception as e:
        out["faster_whisper_large_v3"] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": _tb.format_exc()[-1500:]}

    # 2) openai-whisper base / large-v3 timings (model load excluded where possible)
    for model_name, n in (("base", 16), ("large-v3", 8)):
        try:
            sc = em.OpenAIWhisperScorer(model_size=model_name, device="cuda",
                                        download_root=str(SHARED_CACHE / "whisper"),
                                        fp16=False if model_name == "base" else None)
            t0 = _time.time(); tx = sc.transcribe_files(paths[:n]); dt = _time.time() - t0
            out[f"openai_whisper_{model_name}"] = {"ok": True, "n": n, "elapsed_s": round(dt, 2),
                                                    "s_per_clip": round(dt / n, 3), "sample": tx[:1]}
        except Exception as e:
            out[f"openai_whisper_{model_name}"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # 3) UTMOSv2 per-file vs batched input_dir
    try:
        s = em.UTMOSv2Scorer(device="cuda", cache_dir=SHARED_CACHE / "utmosv2")
        _ = s.score_files(paths[:2], num_repetitions=1, seed=0, force_per_file=True)  # warmup
        t0 = _time.time(); sc_pf = s.score_files(paths[:8], num_repetitions=1, seed=0, force_per_file=True); t_pf = _time.time() - t0
        t0 = _time.time(); sc_b1 = s.score_files(paths[:24], num_repetitions=1, batch_size=8, num_workers=4, seed=0); t_b1 = _time.time() - t0
        t0 = _time.time(); sc_b3 = s.score_files(paths[:24], num_repetitions=3, batch_size=8, num_workers=4, seed=0); t_b3 = _time.time() - t0
        t0 = _time.time(); sc_b5 = s.score_files(paths[:24], num_repetitions=5, batch_size=8, num_workers=4, seed=0); t_b5 = _time.time() - t0
        out["utmosv2"] = {
            "per_file_8_reps1_s": round(t_pf, 2), "per_file_s_per_clip": round(t_pf / 8, 2),
            "batched_24_reps1_s": round(t_b1, 2), "batched_24_reps1_s_per_clip": round(t_b1 / 24, 2),
            "batched_24_reps3_s": round(t_b3, 2), "batched_24_reps3_s_per_clip": round(t_b3 / 24, 2),
            "batched_24_reps5_s": round(t_b5, 2), "batched_24_reps5_s_per_clip": round(t_b5 / 24, 2),
            "per_file_scores_8": [round(x, 3) for x in sc_pf],
            "batched_reps1_scores_8": [round(x, 3) for x in sc_b1[:8]],
            "batched_reps3_scores_8": [round(x, 3) for x in sc_b3[:8]],
            "batched_reps5_scores_8": [round(x, 3) for x in sc_b5[:8]],
        }
    except Exception as e:
        out["utmosv2"] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": _tb.format_exc()[-1500:]}

    # 4) acoustic throughput (32 clips, 8 workers)
    try:
        rws = [{"id": f"held_{i:03d}", "speaker_id": "af_heart", "text": "x", "phonemes": ""} for i in range(32)]
        ap = {ev.row_key(r): Path(paths[i]) for i, r in enumerate(rws)}
        t0 = _time.time(); ac = ev.run_acoustic(rws, ap, workers=8); dt = _time.time() - t0
        out["acoustic_32_clips_8_workers"] = {"elapsed_s": round(dt, 2), "s_per_clip_wall": round(dt / 32, 3)}
    except Exception as e:
        out["acoustic"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return json.dumps(out, indent=2, default=str)


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def bench2() -> str:
    """Benchmark faster-whisper (after decode fix) and UTMOSv2 batching configurations."""
    import sys as _sys
    import time as _time
    import traceback as _tb

    _sys.path.insert(0, "/app/src")
    _sys.path.insert(0, "/app/scripts")
    from paradee_voice import eval_metrics as em

    out: dict = {}
    audio = EVAL_ROOT / "audio" / "af_heart"
    paths = [str(audio / f"held_{i:03d}.wav") for i in range(40)]
    paths = [p for p in paths if Path(p).exists()]
    try:
        fw = em.FasterWhisperScorer(model_size="large-v3", device="cuda", compute_type="float16",
                                    download_root=str(SHARED_CACHE / "whisper"))
        t0 = _time.time(); texts = fw.transcribe_files(paths[:16]); dt = _time.time() - t0
        out["faster_whisper_large_v3"] = {"ok": True, "n": 16, "elapsed_s": round(dt, 2),
                                          "s_per_clip": round(dt / 16, 3), "texts": texts[:2]}
    except Exception as e:
        out["faster_whisper_large_v3"] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": _tb.format_exc()[-1200:]}
    try:
        s = em.UTMOSv2Scorer(device="cuda", cache_dir=SHARED_CACHE / "utmosv2")
        _ = s.score_files(paths[:2], num_repetitions=1, seed=0, force_per_file=True)
        res = {}
        for bs, nw in ((8, 4), (8, 8), (16, 8), (16, 4), (4, 8)):
            t0 = _time.time()
            sc = s.score_files(paths[:24], num_repetitions=2, batch_size=bs, num_workers=nw, seed=0)
            dt = _time.time() - t0
            res[f"bs{bs}_nw{nw}"] = {"n": 24, "reps": 2, "elapsed_s": round(dt, 2), "s_per_clip": round(dt / 24, 2),
                                     "mean_score": round(float(sum(sc) / len(sc)), 3)}
        out["utmosv2_configs"] = res
    except Exception as e:
        out["utmosv2_configs"] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": _tb.format_exc()[-1200:]}
    return json.dumps(out, indent=2, default=str)


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def pilot(
    root: str,
    manifest: str = "",
    audio_root: str = "",
    eval_out: str = "",
    asr_runs: str = "faster:large-v3,openai:large-v3@50",
    utmos_reps: int = 5,
    utmos_batch: int = 4,
    utmos_workers: int = 8,
    anchor_ref_clips: int = 30,
    limit_per_speaker: int = 0,
    encoders: str = "ecapa,wavlm",
    utmos: str = "utmosv2,utmos22_strong",
) -> str:
    """Evaluate an arbitrary pilot checkpoint directory with the same harness.

    ``root`` is a directory on the ``paradee-voice`` volume, e.g.
    ``/data/runs/exp_corrected_split``. Expected layout::

        <root>/audio/<speaker_id>/<id>.wav      # same ids as the baseline manifest
        <root>/manifest.jsonl                   # optional; defaults to baseline manifest
        <root>/draw2_manifest.jsonl + audio_stochastic/  # optional second draw

    Teacher references are reused from /data/runs/baseline_eval/teacher_refs.
    Outputs go to <root>/eval/report.json + report.md.
    """
    rootp = Path(root)
    cmd = [
        sys.executable, "/app/scripts/eval_baseline.py", "--stage", "eval",
        "--root", str(rootp),
        "--audio-root", audio_root or str(rootp / "audio"),
        "--teacher-root", str(EVAL_ROOT / "teacher_refs"),
        "--teacher-draw2-root", str(EVAL_ROOT / "teacher_refs_draw2"),
        "--eval-out", eval_out or str(rootp / "eval"),
        "--generation-manifest", manifest or str(EVAL_ROOT / "manifest.jsonl"),
        "--cache-dir", str(rootp / "cache"),
        "--no-timing",
        "--device", "cuda",
        "--encoders", encoders,
        "--utmos", utmos,
        "--asr-runs", asr_runs,
        "--anchor-ref-clips", str(anchor_ref_clips),
        "--n-boot", "1000",
        "--utmosv2-reps", str(utmos_reps),
        "--utmosv2-batch-size", str(utmos_batch),
        "--utmosv2-workers", str(utmos_workers),
        "--acoustic-workers", "8",
    ]
    if limit_per_speaker:
        cmd += ["--limit-per-speaker", str(limit_per_speaker)]
    rc = _run(cmd)
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"pilot eval failed rc={rc}")
    out = Path(eval_out or str(rootp / "eval"))
    summary = {"ok": True, "root": str(rootp), "report_json": str(out / "report.json"), "report_md": str(out / "report.md")}
    if (out / "report.json").exists():
        r = json.loads((out / "report.json").read_text())
        summary["meta"] = {k: r.get("meta", {}).get(k) for k in ("run_name", "n_utterances", "speakers", "encoders", "utmos_models", "asr_runs", "elapsed_s")}
        summary["warnings"] = {
            "encoders": r.get("speaker_similarity", {}).get("errors"),
            "utmos": r.get("utmos", {}).get("errors"),
            "asr": r.get("asr", {}).get("errors"),
        }
    return json.dumps(summary, indent=2, default=str)



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def custom_eval(root: str, manifest: str, teacher_root: str, eval_out: str, asr_runs: str = "faster:large-v3",
                utmos_reps: int = 1, utmos: str = "utmosv2,utmos22_strong", limit_per_speaker: int = 0) -> str:
    """Evaluate an arbitrary pilot manifest/audio dir with custom teacher reference clips."""
    cmd = [
        sys.executable, "/app/scripts/eval_baseline.py", "--stage", "eval",
        "--root", root, "--audio-root", f"{root}/audio",
        "--teacher-root", teacher_root,
        "--eval-out", eval_out,
        "--generation-manifest", manifest,
        "--cache-dir", "/data/runs/baseline_eval/cache",
        "--no-timing", "--device", "cuda",
        "--encoders", "ecapa,wavlm", "--utmos", utmos,
        "--asr-runs", asr_runs,
        "--anchor-ref-clips", "5", "--n-boot", "1000",
        "--utmosv2-reps", str(utmos_reps), "--utmosv2-batch-size", "4", "--utmosv2-workers", "8",
        "--acoustic-workers", "8",
    ]
    if limit_per_speaker:
        cmd += ["--limit-per-speaker", str(limit_per_speaker)]
    rc = _run(cmd)
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"custom_eval failed rc={rc}")
    return json.dumps({"ok": True, "eval_out": eval_out, "report": f"{eval_out}/report.json"})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def private_metrics() -> str:
    rc = _run([sys.executable, "/app/scripts/private_voice_metrics.py"])
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"private_metrics failed rc={rc}")
    return "ok"



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def real_audio_metrics(dirs: str, speakers: str, asr: bool = True) -> str:
    cmd = [sys.executable, "/app/scripts/real_audio_metrics.py", "--dirs", dirs, "--speakers", speakers,
           "--out", "/data/runs/real_audio_metrics.json"] + (["--asr"] if asr else [])
    rc = _run(cmd)
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_audio_metrics failed rc={rc}")
    return "ok"


@app.local_entrypoint()
def main(
    stage: str = "env",
    utmos_reps: int = 5,
    utmos_batch: int = 4,
    utmos_workers: int = 8,
    asr_runs: str = "faster:large-v3,openai:large-v3@50,openai:base@50",
    root: str = "",
    manifest: str = "",
    audio_root: str = "",
    eval_out: str = "",
    limit_per_speaker: int = 0,
):
    if stage == "env":
        print(env_smoke.remote())
    elif stage == "bench":
        print(bench.remote())
    elif stage == "bench2":
        print(bench2.remote())
    elif stage == "smoke":
        print(smoke.remote())
    elif stage == "full":
        print(full.remote(utmos_reps=utmos_reps, utmos_batch=utmos_batch,
                          utmos_workers=utmos_workers, asr_runs=asr_runs))
    elif stage == "real_audio_metrics":
        print(real_audio_metrics.remote(dirs=manifest or "/data/runs/eval_real_base,/data/runs/eval_real_v1", speakers=root or "2086,251,6345,siva", asr=True))
    elif stage == "private_metrics":
        print(private_metrics.remote())
    elif stage == "custom_eval":
        print(custom_eval.remote(root=root, manifest=manifest, teacher_root=audio_root or f"{root}/refs",
                                 eval_out=eval_out or f"{root}/eval", asr_runs=asr_runs, limit_per_speaker=limit_per_speaker))
    elif stage == "pilot":
        if not root:
            raise SystemExit("--root is required for stage=pilot (e.g. --root /data/runs/exp_corrected_split)")
        print(pilot.remote(root=root, manifest=manifest, audio_root=audio_root, eval_out=eval_out,
                           asr_runs=asr_runs, utmos_reps=utmos_reps, utmos_batch=utmos_batch,
                           utmos_workers=utmos_workers, limit_per_speaker=limit_per_speaker))
    else:
        raise SystemExit(f"unknown stage {stage!r}")
