#!/usr/bin/env python3
"""Paradee Voice - E5 voice-design prototype Modal jobs.

Own Modal app (does not modify modal_app.py), reusing the same image recipe and
the `paradee-voice` volume. State lives under /data/runs/design (volume), with
inputs from /data/corpus/kokoro28, /data/assets/paradee_v13 and
/data/models/continuous_pilot.

Run from paradee_voice/:
  modal run modal_design.py --stage corpus
  modal run modal_design.py --stage sweep
  modal run modal_design.py --stage eval
  modal run modal_design.py --stage probe
  modal run modal_design.py --stage all

After a run, download results:
  modal volume get paradee-voice /runs/design/eval results/design/eval
  modal volume get paradee-voice /runs/design/sweep_report.json results/design/sweep_report.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "paradee-voice-design"
VOLUME_NAME = "paradee-voice"
DATA = Path("/data")
ROOT = Path(__file__).resolve().parent

# Same image recipe as modal_app.py so cached layers are reused.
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
    .pip_install("speechbrain==1.1.2", "librosa", "scipy", "jiwer", "openai-whisper", "matplotlib", "pytest")
    .add_local_dir(str(ROOT / "vendor/paradee"), remote_path="/app/vendor/paradee")
    .add_local_dir(str(ROOT / "scripts"), remote_path="/app/scripts")
    .add_local_dir(str(ROOT / "src"), remote_path="/app/src")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

ENV = {
    "HF_HOME": str(DATA / "hf-cache"),
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

DESIGN = DATA / "runs/design"
CORPUS = DATA / "corpus/kokoro28"
HELDOUT = "/app/vendor/paradee/training/data/heldout_200.jsonl"


def J(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def run_stream(cmd, log_path: str = "", env: dict | None = None) -> int:
    """Run a subprocess, echo live, tee to a log on the volume."""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True) if log_path else None
    lf = open(log_path, "w") if log_path else None
    proc = subprocess.Popen([str(c) for c in cmd], cwd="/app", env=env or os.environ.copy(),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
        if lf:
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    if lf:
        lf.close()
    return rc


@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=1800, memory=16384)
def corpus() -> str:
    e = os.environ.copy()
    cmd = [sys.executable, "/app/scripts/design_corpus.py", "--corpus", str(CORPUS),
           "--heldout", HELDOUT, "--out", str(DESIGN / "data")]
    rc = run_stream(cmd, str(DESIGN / "logs/corpus.log"), env=e)
    vol.commit()
    return J({"stage": "corpus", "returncode": rc})


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def sweep(configs: str = "", steps: int = 1200, select_tag: str = "") -> str:
    e = os.environ.copy()
    cmd = [sys.executable, "/app/scripts/design_sweep.py", "--corpus", str(CORPUS),
           "--data", str(DESIGN / "data"), "--heldout", HELDOUT,
           "--models-dir", str(DESIGN / "models"), "--best-out", str(DESIGN / "model.pt"),
           "--steps", str(steps), "--device", "cuda"]
    if configs:
        cmd += ["--configs", configs]
    if select_tag:
        cmd += ["--select-tag", select_tag]
    rc = run_stream(cmd, str(DESIGN / "logs/sweep.log"), env=e)
    vol.commit()
    return J({"stage": "sweep", "returncode": rc})


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def eval_design(workers: int = 8, limit_voices: int = 0, sentences: int = 20, secondary: int = 5,
                skip_audio: bool = False, tag: str = "") -> str:
    e = os.environ.copy()
    cmd = [sys.executable, "/app/scripts/design_eval.py",
           "--corpus", str(CORPUS), "--heldout", HELDOUT,
           "--data", str(DESIGN / "data"), "--model", str(DESIGN / "model.pt"),
           "--direct-model", str(DESIGN / "models/direct_kl002/model.pt"),
           "--assets", str(DATA / "assets/paradee_v13"),
           "--synthesis", str(DATA / "models/continuous_pilot/synthesis_int8.onnx"),
           "--out", str(DESIGN / "eval"), "--audio", str(DESIGN / "audio"),
           "--ecapa-cache", str(DATA / "runs/baseline_eval/cache/ecapa"),
           "--workers", str(workers), "--sentences", str(sentences), "--secondary", str(secondary),
           "--skip-feature", "--clean"]
    if limit_voices:
        cmd += ["--limit-voices", str(limit_voices)]
    if skip_audio:
        cmd += ["--skip-audio"]
    if tag:
        cmd += ["--tag", tag]
    rc = run_stream(cmd, str(DESIGN / "logs/eval.log"), env=e)
    vol.commit()
    return J({"stage": "eval", "returncode": rc})


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def probe() -> str:
    e = os.environ.copy()
    cmd = [sys.executable, "/app/scripts/design_probe.py",
           "--corpus", str(CORPUS), "--heldout", HELDOUT,
           "--assets", str(DATA / "assets/paradee_v13"),
           "--synthesis", str(DATA / "models/continuous_pilot/synthesis_int8.onnx"),
           "--out", str(DESIGN / "probe")]
    rc = run_stream(cmd, str(DESIGN / "logs/probe.log"), env=e)
    vol.commit()
    return J({"stage": "probe", "returncode": rc})


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def all_stages(steps: int = 1200, configs: str = "", workers: int = 8) -> str:
    out = {"corpus": json.loads(corpus.local()), "sweep": json.loads(sweep.local(configs=configs, steps=steps)),
           "eval": json.loads(eval_design.local(workers=workers)), "probe": json.loads(probe.local())}
    return J(out)


@app.local_entrypoint()
def main(stage: str = "corpus", configs: str = "", steps: int = 1200, select_tag: str = "",
         workers: int = 8, limit_voices: int = 0, sentences: int = 20, secondary: int = 5,
         skip_audio: bool = False, tag: str = ""):
    if stage == "corpus":
        print(corpus.remote())
    elif stage == "sweep":
        print(sweep.remote(configs=configs, steps=steps, select_tag=select_tag))
    elif stage == "eval":
        print(eval_design.remote(workers=workers, limit_voices=limit_voices, sentences=sentences,
                                 secondary=secondary, skip_audio=skip_audio, tag=tag))
    elif stage == "probe":
        print(probe.remote())
    elif stage == "all":
        print(all_stages.remote(steps=steps, configs=configs, workers=workers))
    else:
        raise SystemExit(f"unknown stage {stage!r}")
