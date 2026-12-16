#!/usr/bin/env python3
"""Paradee Voice — real-speaker external probe on Modal (GPU evaluation).

The probe evaluates the offline compact ONNX continuous prototype on unseen
human speakers from LibriTTS-R dev.clean (6 speakers, 3 M / 3 F) plus an
apples-to-apples synthetic Kokoro control. Inputs live on the shared
``paradee-voice`` volume under ``/data/runs/real_speaker_probe``:

  data/probe_manifest.jsonl          380 synthesis jobs (real primary, sensitivity, synthetic control)
  data/real_anchor_manifest.jsonl    120 held-out real LibriTTS-R anchor utterances
  data/refs/...                      clean / short / long / noisy references
  audio/...                          generated WAVs (real, sensitivity, synth)
  synthesis_report.json

Evaluation reuses the Phase-1 baseline-eval caches on the volume:
  /data/runs/baseline_eval/cache/{ecapa,whisper,utmosv2,torch}
and the synthetic teacher renders:
  /data/runs/onnx_pilot_eval/teacher/<voice>/<voice>_<split>_<idx:03d>.wav

Usage (from paradee_voice/):
  modal run modal_real_eval.py --stage smoke     # tiny end-to-end check on uploaded data
  modal run modal_real_eval.py --stage eval      # full real-speaker probe evaluation (L4, <=3600s)
  modal run modal_real_eval.py --stage synth     # optional: synthesize on Modal instead of locally
  modal run modal_real_eval.py --stage all

Upload probe inputs first:
  modal volume put paradee-voice results/real_speaker_probe/data runs/real_speaker_probe/data
  modal volume put paradee-voice results/real_speaker_probe/audio runs/real_speaker_probe/audio
  modal volume put paradee-voice results/real_speaker_probe/synthesis_report.json runs/real_speaker_probe/synthesis_report.json

Fetch results:
  modal volume get paradee-voice runs/real_speaker_probe/eval results/real_speaker_probe/eval
  modal volume get paradee-voice runs/real_speaker_probe/audio results/real_speaker_probe/audio
  modal volume get paradee-voice runs/real_speaker_probe/data results/real_speaker_probe/data
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "paradee-voice-real-eval"
VOLUME_NAME = "paradee-voice"
DATA = Path("/data")
HF_CACHE = DATA / "hf-cache"
PROBE_ROOT = DATA / "runs/real_speaker_probe"
BASELINE_CACHE = DATA / "runs/baseline_eval/cache"
TEACHER_DIR = DATA / "runs/onnx_pilot_eval/teacher"
ROOT = Path(__file__).resolve().parent

UTMOSV2_COMMIT = "cc2700db57bb83ee13dc31ebe1b868c254e15d09"  # sarulab-speech/UTMOSv2 main, 2026-04-02

# Base layers identical to modal_eval.py / modal_app.py so their build cache is
# reused; local scripts/src are added on top.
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
    .pip_install("nvidia-cublas-cu12", "nvidia-cudnn-cu12", "nvidia-cuda-runtime-cu12")
    .add_local_dir(str(ROOT / "vendor/paradee/training/data"), remote_path="/app/vendor/paradee/training/data")
    .add_local_dir(str(ROOT / "scripts"), remote_path="/app/scripts")
    .add_local_dir(str(ROOT / "src"), remote_path="/app/src")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

ENV = {
    "HF_HOME": str(HF_CACHE),
    "TORCH_HOME": str(BASELINE_CACHE / "torch"),
    "UTMOSV2_CHACHE": str(BASELINE_CACHE / "utmosv2"),
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def _run(cmd: list[str], cwd: str = "/app") -> int:
    """Run a subprocess, streaming output to the Modal log."""
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"[exit {rc} in {time.time()-t0:.1f}s]", flush=True)
    return rc


def _report_summary(out_dir: str = "") -> dict:
    out = Path(out_dir) if out_dir else (PROBE_ROOT / "eval")
    summary: dict = {"ok": False, "eval_dir": str(out)}
    p = out / "report.json"
    if not p.exists():
        return summary
    r = json.loads(p.read_text())
    summary["ok"] = True
    summary["meta"] = r.get("meta")
    summary["inventory"] = r.get("inventory")
    summary["domain_gap"] = r.get("domain_gap")
    return summary


@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=3600, memory=32768)
def synthesize(root: str = str(PROBE_ROOT), jobs_regex: str = "", skip_existing: bool = True) -> str:
    """Optional: synthesize the probe on Modal CPU (same ONNX runtime as local)."""
    cmd = [sys.executable, "/app/scripts/real_speaker_synthesize.py", "--root", root,
           "--model-dir", "/data/models/continuous_pilot", "--assets-dir", "/data/assets/paradee_v13"]
    if skip_existing:
        cmd.append("--skip-existing")
    if jobs_regex:
        cmd += ["--jobs-regex", jobs_regex]
    rc = _run(cmd)
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"synthesis failed rc={rc}")
    return json.dumps({"ok": True, "root": root}, indent=2)


def _evaluate_impl(root: str, smoke: bool, asr: str, utmos: str, utmos_reps: int, n_boot: int,
                   acoustic_workers: int, out: str, reuse_embeddings: bool, skip_acoustic: bool,
                   encoders: str) -> str:
    out_dir = out or str(Path(root) / "eval")
    cmd = [
        sys.executable, "/app/scripts/real_speaker_eval.py",
        "--root", root, "--out", out_dir,
        "--cache-dir", str(BASELINE_CACHE),
        "--synth-teacher-dir", str(TEACHER_DIR),
        "--device", "cuda",
        "--encoders", encoders,
        "--asr", asr,
        "--utmos", utmos,
        "--utmos-reps", str(utmos_reps),
        "--acoustic-workers", str(acoustic_workers),
        "--n-boot", str(n_boot),
    ]
    if smoke:
        cmd.append("--smoke")
    if reuse_embeddings:
        cmd.append("--reuse-embeddings")
    if skip_acoustic:
        cmd.append("--skip-acoustic")
    rc = _run(cmd)
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"evaluation failed rc={rc}")
    return json.dumps(_report_summary(out_dir), indent=2, default=str)


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def evaluate(root: str = str(PROBE_ROOT), smoke: bool = False, asr: str = "faster:large-v3",
             utmos: str = "utmosv2,utmos22_strong", utmos_reps: int = 5, n_boot: int = 1000,
             acoustic_workers: int = 8, out: str = "", reuse_embeddings: bool = False,
             skip_acoustic: bool = False, encoders: str = "ecapa,wavlm") -> str:
    """Full real-speaker probe evaluation on an L4."""
    return _evaluate_impl(root, smoke, asr, utmos, utmos_reps, n_boot, acoustic_workers, out,
                          reuse_embeddings, skip_acoustic, encoders)


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def smoke() -> str:
    """Tiny end-to-end check (2 real speakers, 2 synthetic voices, 2 targets)."""
    return _evaluate_impl(str(PROBE_ROOT), True, "faster:large-v3", "utmosv2,utmos22_strong", 1, 100,
                          4, str(PROBE_ROOT / "eval_smoke"), False, False, "ecapa,wavlm")


@app.local_entrypoint()
def main(stage: str = "eval", root: str = str(PROBE_ROOT), smoke_flag: str = "",
         asr: str = "faster:large-v3", utmos: str = "utmosv2,utmos22_strong",
         utmos_reps: int = 5, n_boot: int = 1000, reuse_embeddings: bool = False,
         skip_acoustic: bool = False, jobs_regex: str = "", acoustic_workers: int = 8,
         encoders: str = "ecapa,wavlm"):
    if stage == "smoke":
        print(smoke.remote())
    elif stage == "synth":
        print(synthesize.remote(root=root, jobs_regex=jobs_regex))
    elif stage == "eval":
        print(evaluate.remote(root=root, smoke=smoke_flag.lower() in ("1", "true", "yes"), asr=asr, utmos=utmos,
                              utmos_reps=utmos_reps, n_boot=n_boot, reuse_embeddings=reuse_embeddings,
                              skip_acoustic=skip_acoustic, acoustic_workers=acoustic_workers, encoders=encoders))
    elif stage == "all":
        if not (Path(root) / "audio").exists():
            print(synthesize.remote(root=root))
        print(evaluate.remote(root=root, smoke=smoke_flag.lower() in ("1", "true", "yes"), asr=asr, utmos=utmos,
                              utmos_reps=utmos_reps, n_boot=n_boot, skip_acoustic=skip_acoustic,
                              acoustic_workers=acoustic_workers, encoders=encoders))
    else:
        raise SystemExit(f"unknown stage {stage!r}")
