#!/usr/bin/env python3
"""Paradee Voice — Modal jobs (research / baseline / experiments).

All state lives on the `paradee-voice` volume mounted at /data:
  /data/hf-cache                      Hugging Face cache
  /data/corpus/kokoro28/...           matched multi-speaker teacher corpus (pilot)
  /data/runs/...                      checkpoints, reports, samples

Run from the project root (`paradee_voice/`):
  modal run modal_app.py --stage smoke
  modal run modal_app.py --stage probe_style
  modal run modal_app.py --stage eval_baseline
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "paradee-voice"
VOLUME_NAME = "paradee-voice"
DATA = Path("/data")
HF_CACHE = DATA / "hf-cache"
ROOT = Path(__file__).resolve().parent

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
    .add_local_dir(str(ROOT / "tests"), remote_path="/app/tests")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

ENV = {"HF_HOME": str(HF_CACHE), "PYTHONUNBUFFERED": "1",
       "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def J(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)



def run_stream(cmd, log_path: str = "") -> int:
    """Run a subprocess, echo its output live, and tee to `log_path` on the volume."""
    import subprocess
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "w") if log_path else None
    p = subprocess.Popen([str(c) for c in cmd], cwd="/app", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        if lf:
            lf.write(line); lf.flush()
    rc = p.wait()
    if lf:
        lf.close()
    return rc


@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=600)
def smoke() -> str:
    import platform
    import numpy as np
    import torch
    import transformers
    import kokoro
    import onnxruntime as ort

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": transformers.__version__,
        "kokoro": getattr(kokoro, "__version__", "unknown"),
        "onnxruntime": ort.__version__,
        "hf_cache": str(HF_CACHE),
        "cpu_count": os.cpu_count(),
    }
    return J(info)


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def probe_style() -> str:
    import subprocess
    cmd = [sys.executable, "/app/scripts/probe_style.py", "--device", "cuda", "--out", "/data/runs/probe_style"]
    r = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    print(r.stdout[-20000:], flush=True)
    print(r.stderr[-8000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"probe_style failed rc={r.returncode}")
    vol.commit()
    return J({"returncode": r.returncode, "report": "/data/runs/probe_style/report.json"})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=10800, memory=32768)
def probe_oracle(steps_text: int = 150, steps_dec: int = 250, n_target: int = 6, skip_opt: bool = False, force_opt: bool = False, voices: str = "", out: str = "/data/runs/probe_oracle", teacher_cache_dir: str = "", inits: str = "") -> str:
    import subprocess
    cmd = [sys.executable, "/app/scripts/probe_oracle.py", "--device", "cuda", "--teacher-device", "cpu",
           "--out", out, "--steps-text", str(steps_text), "--steps-dec", str(steps_dec),
           "--n-target", str(n_target)]
    if skip_opt:
        cmd.append("--skip-opt")
    if force_opt:
        cmd.append("--force-opt")
    if voices:
        cmd += ["--voices", voices]
    if teacher_cache_dir:
        cmd += ["--teacher-cache-dir", teacher_cache_dir]
    if inits:
        cmd += ["--inits", inits]
    r = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    print(r.stdout[-30000:], flush=True)
    print(r.stderr[-8000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"probe_oracle failed rc={r.returncode} stderr={r.stderr[-6000:]}")
    vol.commit()
    return J({"returncode": r.returncode, "report": "/data/runs/probe_oracle/report.json"})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=21600, memory=32768)
def gen_corpus(voices: str = "", train_per_voice: int = 120, force: bool = False) -> str:
    import subprocess
    cmd = [sys.executable, "/app/scripts/gen_corpus.py", "--out", "/data/corpus/kokoro28",
           "--train-per-voice", str(train_per_voice)]
    if voices:
        cmd += ["--voices", voices]
    if force:
        cmd.append("--force")
    r = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    print(r.stdout[-20000:], flush=True)
    print(r.stderr[-8000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"gen_corpus failed rc={r.returncode} stderr={r.stderr[-6000:]}")
    vol.commit()
    return J({"returncode": r.returncode, "stage": "gen_corpus"})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def precompute_refs(corpus: str = "/data/corpus/kokoro28") -> str:
    cmd = [sys.executable, "/app/scripts/precompute_features.py", "--corpus", corpus,
           "--out", f"{corpus}/ref_features.pt"]
    rc = run_stream(cmd, "/data/corpus/kokoro28/precompute_refs.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"precompute_refs failed rc={rc}")
    return J({"returncode": rc, "path": "/data/corpus/kokoro28/ref_features.pt"})


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="A10G", timeout=21600, memory=32768)
def train_text(steps: int = 6000, bs: int = 32, freeze_core: int = 0, out: str = "/data/runs/continuous_ecapa",
               init_text: str = "", init_adapter: str = "", tag: str = "", extra_corpus: str = "", feature_kind: str = "ecapa_stats",
               multistyle: bool = False, init_adapters: str = "", f0_ref_weight: float = 0.0, init_from: str = "",
               reset_feature_stats: bool = False, corpus: str = "/data/corpus/kokoro28", eval_only: bool = False,
               style_dropout: float = 0.05, feature_noise: float = 0.01, core_lr: float = 1e-4,
               adapter_lr: float = 5e-4) -> str:
    cmd = [sys.executable, "/app/scripts/train_continuous_text.py",
           "--corpus", corpus, "--assets", "/data/assets/paradee_v13",
           "--out", out, "--steps", str(steps), "--bs", str(bs), "--freeze-core", str(freeze_core),
           "--feature-kind", feature_kind]
    if extra_corpus:
        cmd += ["--extra-corpus", extra_corpus]
    if multistyle:
        cmd.append("--multistyle")
    if init_adapters:
        cmd += ["--init-adapters", init_adapters]
    if f0_ref_weight > 0:
        cmd += ["--f0-ref-weight", str(f0_ref_weight)]
    if init_from:
        cmd += ["--init-from", init_from]
    if reset_feature_stats:
        cmd.append("--reset-feature-stats")
    if eval_only:
        cmd.append("--eval-only")
    cmd += ["--style-dropout", str(style_dropout), "--feature-noise", str(feature_noise),
            "--lr", str(core_lr), "--adapter-lr", str(adapter_lr)]
    rc = run_stream(cmd, f"{out}/train_text.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"train_text failed rc={rc}")
    return J({"returncode": rc, "out": out})


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="A10G", timeout=43200, memory=32768)
def train_vhead(steps: int = 8000, bs: int = 16, freeze_core: int = 0, out: str = "/data/runs/continuous_ecapa",
                init_from: str = "", harm_weight: float = 2.0, mod_weight: float = 5.0, fine_stft: bool = True,
                tag: str = "", extra_corpus: str = "", feature_kind: str = "ecapa_stats",
                multistyle: bool = False, init_adapters: str = "", spk_weight: float = 0.0,
                spk_every: int = 4, spk_warmup: int = 1000, reset_feature_stats: bool = False,
                corpus: str = "/data/corpus/kokoro28", eval_only: bool = False,
                style_dropout: float = 0.05, feature_noise: float = 0.01, core_lr: float = 1e-4,
                adapter_lr: float = 5e-4) -> str:
    cmd = [sys.executable, "/app/scripts/train_continuous_vhead.py",
           "--corpus", corpus, "--assets", "/data/assets/paradee_v13",
           "--out", out, "--steps", str(steps), "--bs", str(bs), "--freeze-core", str(freeze_core),
           "--harm-weight", str(harm_weight), "--mod-weight", str(mod_weight), "--feature-kind", feature_kind]
    if extra_corpus:
        cmd += ["--extra-corpus", extra_corpus]
    if multistyle:
        cmd.append("--multistyle")
    if init_adapters:
        cmd += ["--init-adapters", init_adapters]
    if spk_weight > 0:
        cmd += ["--spk-weight", str(spk_weight), "--spk-every", str(spk_every), "--spk-warmup", str(spk_warmup)]
    if fine_stft:
        cmd.append("--fine-stft")
    if init_from:
        cmd += ["--init-from", init_from]
    if reset_feature_stats:
        cmd.append("--reset-feature-stats")
    if eval_only:
        cmd.append("--eval-only")
    cmd += ["--style-dropout", str(style_dropout), "--feature-noise", str(feature_noise),
            "--lr", str(core_lr), "--adapter-lr", str(adapter_lr)]
    rc = run_stream(cmd, f"{out}/train_vhead.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"train_vhead failed rc={rc}")
    return J({"returncode": rc, "out": out})


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="A10G", timeout=43200, memory=32768)
def train_vhead_gan(steps: int = 4000, bs: int = 8, freeze_core: int = 0, out: str = "/data/runs/continuous_ecapa",
                    init_from: str = "", harm_weight: float = 2.0, mod_weight: float = 5.0, fine_stft: bool = True,
                    mel_weight: float = 3.0, tag: str = "", extra_corpus: str = "", feature_kind: str = "ecapa_stats") -> str:
    cmd = [sys.executable, "/app/scripts/train_continuous_vhead.py",
           "--corpus", corpus, "--assets", "/data/assets/paradee_v13",
           "--out", out, "--steps", str(steps), "--bs", str(bs), "--freeze-core", str(freeze_core),
           "--gan", "--mel-weight", str(mel_weight),
           "--harm-weight", str(harm_weight), "--mod-weight", str(mod_weight), "--feature-kind", feature_kind]
    if extra_corpus:
        cmd += ["--extra-corpus", extra_corpus]
    if fine_stft:
        cmd.append("--fine-stft")
    if init_from:
        cmd += ["--init-from", init_from]
    rc = run_stream(cmd, f"{out}/train_vhead_gan.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"train_vhead_gan failed rc={rc}")
    return J({"returncode": rc, "out": out})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=900, memory=16384)
def inspect_models() -> str:
    import torch, json
    sys.path.insert(0, "/app/src")
    from paradee_voice.probe_utils import ensure_paradee_assets
    from paradee_voice.models import load_upstream_paradee, StyleAdapter, CompactSpeakerEncoder, TextStyleEncoder
    assets = ensure_paradee_assets()
    ts, vd, cfg = load_upstream_paradee(assets, device="cpu")
    info = {"text_params": sum(p.numel() for p in ts.parameters()),
            "decoder_params": sum(p.numel() for p in vd.parameters()),
            "text_style": list(ts.style.shape), "dec_style": list(vd.style.shape),
            "text_parts": {k: sum(p.numel() for p in getattr(ts, k).parameters()) for k in ("bert", "bert_encoder", "predictor", "text_encoder", "asr_proj")},
            "decoder_parts": {k: sum(p.numel() for p in getattr(vd, k).parameters()) for k in ("encode", "decode", "F0_conv", "N_conv", "asr_res", "head")},
            "text_state_shapes": {k: list(v.shape) for k, v in ts.state_dict().items() if k.startswith("style")},
            "dec_state_shapes": {k: list(v.shape) for k, v in vd.state_dict().items() if k.startswith("style")},
            "adapter_196": StyleAdapter(196, 32, 0).param_count(),
            "adapter_196_dec": StyleAdapter(196, 0, 16).param_count(),
            "compact_encoder": CompactSpeakerEncoder().param_count(),
            "text_style_encoder": TextStyleEncoder(128).param_count()}
    return J(info)



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=7200, memory=32768)
def prepare_encoder_data() -> str:
    cmd = [sys.executable, "/app/scripts/prepare_encoder_data.py", "--corpus", "/data/corpus/kokoro28"]
    rc = run_stream(cmd, "/data/corpus/kokoro28/prepare_encoder_data.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"prepare_encoder_data failed rc={rc}")
    return J({"returncode": rc})


@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=14400, memory=32768)
def train_encoder(steps: int = 3000, bs: int = 32) -> str:
    cmd = [sys.executable, "/app/scripts/train_compact_encoder.py", "--corpus", "/data/corpus/kokoro28",
           "--out", "/data/runs/encoder", "--steps", str(steps), "--bs", str(bs)]
    rc = run_stream(cmd, "/data/runs/encoder/train_encoder.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"train_encoder failed rc={rc}")
    return J({"returncode": rc, "out": "/data/runs/encoder"})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=21600, memory=32768)
def gen_blends() -> str:
    cmd = [sys.executable, "/app/scripts/gen_blends.py", "--out", "/data/corpus/kokoro28_blends_v2"]
    rc = run_stream(cmd, "/data/corpus/kokoro28_blends_v2/gen_blends.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"gen_blends failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=1800, memory=16384)
def compute_descriptors(corpus: str = "/data/corpus/kokoro28") -> str:
    cmd = [sys.executable, "/app/scripts/compute_descriptors.py", "--corpus", corpus]
    rc = run_stream(cmd, f"{corpus}/compute_descriptors.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"compute_descriptors failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=7200, memory=32768)
def eval_continuous(text_ckpt: str, vhead_ckpt: str, out: str = "/data/runs/pilot_eval",
                    split: str = "test", extra_corpus: str = "", n_refs: int = 5,
                    max_per_voice: int = 0, feature_kind: str = "ecapa_stats") -> str:
    cmd = [sys.executable, "/app/scripts/eval_continuous.py",
           "--corpus", "/data/corpus/kokoro28", "--assets", "/data/assets/paradee_v13",
           "--text-ckpt", text_ckpt, "--vhead-ckpt", vhead_ckpt, "--out", out,
           "--split", split, "--n-refs", str(n_refs), "--max-per-voice", str(max_per_voice),
           "--feature-kind", feature_kind]
    if extra_corpus:
        cmd += ["--extra-corpus", extra_corpus]
    rc = run_stream(cmd, f"{out}/eval_continuous.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"eval_continuous failed rc={rc}")
    return J({"returncode": rc, "out": out})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=1800, memory=16384)
def analyze_oracle(oracle_dir: str = "/data/runs/probe_oracle", out: str = "/data/runs/oracle_adapter_analysis.json") -> str:
    cmd = [sys.executable, "/app/scripts/analyze_oracle_adapter.py", "--oracle-dir", oracle_dir,
           "--corpus", "/data/corpus/kokoro28", "--out", out]
    rc = run_stream(cmd, str(Path(out).with_suffix(".log")))
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"analyze_oracle failed rc={rc}")
    return J({"returncode": rc, "out": out})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=7200, memory=32768)
def eval_style_mapping(text_ckpt: str, vhead_ckpt: str, split: str = "dev",
                       feature_kind: str = "ecapa_stats", out: str = "/data/runs/style_mapping_dev") -> str:
    cmd = [sys.executable, "/app/scripts/eval_style_mapping.py", "--corpus", "/data/corpus/kokoro28",
           "--assets", "/data/assets/paradee_v13", "--text-ckpt", text_ckpt, "--vhead-ckpt", vhead_ckpt,
           "--split", split, "--feature-kind", feature_kind, "--out", out]
    rc = run_stream(cmd, f"{out}/eval_style_mapping.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"eval_style_mapping failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=600)
def inspect_oracle_styles(path: str = "/data/runs/probe_oracle/oracle_styles.pt") -> str:
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    info = {}
    for k, v in d.items():
        info[k] = {"text_norm": round(float(v["text"].norm()), 3), "dec_norm": round(float(v["dec"].norm()), 3),
                   "text_loss": round(float(v.get("text_loss", 0)), 3), "dec_loss": round(float(v.get("dec_loss", 0)), 3),
                   "mel": round(float(v.get("mel", 0)), 3)}
    return J({"n": len(d), "info": info})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def revise_split() -> str:
    cmd = [sys.executable, "/app/scripts/revise_split.py", "--corpus", "/data/corpus/kokoro28"]
    rc = run_stream(cmd, "/data/corpus/kokoro28/revise_split.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"revise_split failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=600, memory=16384)
def run_tests() -> str:
    cmd = ["env", "PYTHONPATH=/app/src", sys.executable, "-m", "pytest", "-q", "/app/tests"]
    # tests are under /app/src tests? we add local tests dir separately if present in image
    rc = run_stream(cmd, "/data/runs/pytest.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"pytest failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=3600, memory=32768)
def export_continuous(text_ckpt: str, vhead_ckpt: str, out: str = "/data/models/continuous_pilot",
                      feature_dim: int = 290) -> str:
    cmd = [sys.executable, "/app/scripts/export_continuous.py", "--corpus", "/data/corpus/kokoro28",
           "--assets", "/data/assets/paradee_v13", "--text-ckpt", text_ckpt, "--vhead-ckpt", vhead_ckpt,
           "--feature-dim", str(feature_dim), "--out", out]
    rc = run_stream(cmd, f"{out}/export.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"export_continuous failed rc={rc}")
    return J({"returncode": rc, "out": out})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=1800, memory=16384)
def export_encoder() -> str:
    cmd = [sys.executable, "/app/scripts/export_encoder.py", "--ckpt", "/data/runs/encoder/encoder.pt",
           "--out", "/data/models/encoder"]
    rc = run_stream(cmd, "/data/models/encoder/export.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"export_encoder failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def fix_eval_voices() -> str:
    cmd = [sys.executable, "/app/scripts/fix_eval_voices.py", "--corpus", "/data/corpus/kokoro28"]
    rc = run_stream(cmd, "/data/corpus/kokoro28/fix_eval_voices.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"fix_eval_voices failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=600, memory=16384)
def check_mel() -> str:
    import numpy as np, torch, torchaudio, soundfile as sf, sys
    sys.path.insert(0, "/app/src")
    from paradee_voice.mel import logmel16k
    x, sr = sf.read("/data/corpus/kokoro28/refs/af_bella/ref_0.wav", dtype="float32")
    x16 = torchaudio.functional.resample(torch.from_numpy(x)[None], 24000, 16000)[0].numpy()
    mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80, f_min=20, f_max=7600, power=2.0)
    t = torch.log(mel(torch.from_numpy(x16)[None]).clamp_min(1e-6))[0]
    t = (t - t.mean(-1, keepdim=True)) / t.std(-1, keepdim=True).clamp_min(1e-4)
    n = logmel16k(x16)
    a = t.numpy(); b = n
    return J({"shape_torch": list(a.shape), "shape_numpy": list(b.shape), "max_abs": float(np.abs(a - b[:, :a.shape[1]]).max()),
              "mean_abs": float(np.abs(a - b[:, :a.shape[1]]).mean()), "cos": float((a.ravel() @ b[:, :a.shape[1]].ravel()) / (np.linalg.norm(a) * np.linalg.norm(b[:, :a.shape[1]]))),
              "torchaudio_version": torchaudio.__version__})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def eval_generated(audio_dir: str, manifest: str, out: str) -> str:
    cmd = [sys.executable, "/app/scripts/eval_generated.py", "--corpus", "/data/corpus/kokoro28",
           "--audio-dir", audio_dir, "--manifest", manifest, "--out", out]
    rc = run_stream(cmd, f"{out}/eval_generated.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"eval_generated failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=600, memory=16384)
def debug_bank() -> str:
    rc = run_stream([sys.executable, "/app/scripts/debug_bank.py"], "/data/runs/debug_bank.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"debug_bank failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def eval_real_phase2() -> str:
    rc = run_stream([sys.executable, "/app/scripts/real_phase2_identity.py"], "/data/runs/real_speaker_probe_phase2/identity.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"eval_real_phase2 failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def real_feature_probe() -> str:
    rc = run_stream([sys.executable, "/app/scripts/real_feature_probe.py"], "/data/runs/real_feature_probe/run.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_feature_probe failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def private_voice_eval() -> str:
    rc = run_stream([sys.executable, "/app/scripts/private_voice_eval.py"], "/data/runs/private_voice/eval.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"private_voice_eval failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def real_oracle_probe(speakers: str = "siva", inits: str = "nearest", steps: int = 60) -> str:
    cmd = [sys.executable, "/app/scripts/real_oracle_probe.py", "--speakers", speakers,
           "--inits", inits, "--steps", str(steps),
           "--out", "/data/runs/real_oracle_probe"]
    rc = run_stream(cmd, "/data/runs/real_oracle_probe/run.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_oracle_probe failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=900, memory=16384)
def real_feature_ood() -> str:
    rc = run_stream([sys.executable, "/app/scripts/real_feature_ood.py"], "/data/runs/real_feature_ood.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_feature_ood failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def train_real_mapper(train_speakers: str = "3752,2803,2035,5895,1988", val_speakers: str = "2086,siva",
                      steps: int = 500, bs: int = 4, lr: float = 3e-4, out: str = "/data/runs/real_mapper") -> str:
    cmd = [sys.executable, "/app/scripts/train_real_mapper.py",
           "--out", out, "--train-speakers", train_speakers,
           "--val-speakers", val_speakers, "--steps", str(steps), "--bs", str(bs), "--lr", str(lr),
           "--reg-weight", "1e-2", "--delta-bound", "1.0"]
    rc = run_stream(cmd, f"{out}/run.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"train_real_mapper failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def real_retrieval_eval() -> str:
    rc = run_stream([sys.executable, "/app/scripts/real_retrieval_mapper_eval.py",
                     "--out", "/data/runs/real_retrieval_eval",
                     "--mapper-ckpt", "/data/runs/real_mapper2/mapper.pt"], "/data/runs/real_retrieval_eval/run.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_retrieval_eval failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=2400, memory=32768)
def real_feature_variants() -> str:
    rc = run_stream([sys.executable, "/app/scripts/real_feature_variants.py"], "/data/runs/real_feature_variants/run.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_feature_variants failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def real_prepare_probe() -> str:
    rc = run_stream([sys.executable, "/app/scripts/real_prepare_probe.py"], "/data/runs/real_prepare_probe.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_prepare_probe failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=300, memory=8192)
def real_target_stats() -> str:
    rc = run_stream([sys.executable, "/app/scripts/real_target_stats.py"], "/data/runs/real_target_stats.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_target_stats failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def prepare_real_corpus(speakers: str = "", max_targets: int = 0, out: str = "/data/corpus/real_pilot") -> str:
    cmd = [sys.executable, "/app/scripts/prepare_real_corpus.py", "--out", out,
           "--whisper-model", "large-v3", "--device", "cuda"]
    if speakers:
        cmd += ["--speakers", speakers]
    if max_targets:
        cmd += ["--max-targets-per-speaker", str(max_targets)]
    rc = run_stream(cmd, "/data/runs/prepare_real_corpus.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"prepare_real_corpus failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1200, memory=16384)
def whisper_probe2() -> str:
    rc = run_stream([sys.executable, "/app/scripts/whisper_probe2.py"], "/data/runs/whisper_probe2.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"whisper_probe2 failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def eval_real_trained(text_ckpt: str, vhead_ckpt: str, out: str, speakers: str = "3752,2803,2086,2035,5895,1988,251,6345,siva") -> str:
    cmd = [sys.executable, "/app/scripts/eval_real_trained.py", "--text-ckpt", text_ckpt,
           "--vhead-ckpt", vhead_ckpt, "--out", out, "--speakers", speakers, "--n-targets", "20"]
    rc = run_stream(cmd, f"{out}/eval.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"eval_real_trained failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, timeout=300, memory=8192)
def real_corpus_check() -> str:
    rc = run_stream([sys.executable, "/app/scripts/real_corpus_check.py"], "/data/runs/real_corpus_check.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"real_corpus_check failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=1800, memory=32768)
def build_real_cond(text_ckpt: str = "/data/runs/real_text/last.pt", corpus: str = "/data/corpus/real_pilot") -> str:
    cmd = [sys.executable, "/app/scripts/build_real_cond.py", "--text-ckpt", text_ckpt, "--corpus", corpus]
    rc = run_stream(cmd, "/data/runs/build_real_cond.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"build_real_cond failed rc={rc}")
    return J({"returncode": rc})



@app.function(image=image, volumes={"/data": vol}, env=ENV, gpu="L4", timeout=900, memory=16384)
def asr_probe() -> str:
    rc = run_stream([sys.executable, "/app/scripts/asr_probe.py"], "/data/runs/asr_probe.log")
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"asr_probe failed rc={rc}")
    return J({"returncode": rc})


@app.local_entrypoint()
def main(stage: str = "smoke", voices: str = "", steps_text: int = 0, steps_dec: int = 0, skip_opt: bool = False, force_opt: bool = False,
         bs: int = 0, freeze_core: int = 0, out: str = "", init_from: str = "", text_ckpt: str = "", vhead_ckpt: str = "",
         split: str = "test", extra_corpus: str = "", n_refs: int = 5, max_per_voice: int = 0,
         feature_kind: str = "ecapa_stats", teacher_cache_dir: str = "", inits: str = "",
         multistyle: bool = False, init_adapters: str = "", spk_weight: float = 0.0, spk_every: int = 4, spk_warmup: int = 1000,
         f0_ref_weight: float = 0.0, reset_feature_stats: bool = False, corpus: str = "", eval_only: bool = False,
         style_dropout: float = 0.0, feature_noise: float = 0.0, core_lr: float = 0.0, adapter_lr: float = 0.0):
    if stage == "smoke":
        print(smoke.remote())
    elif stage == "probe_style":
        print(probe_style.remote())
    elif stage == "probe_oracle":
        print(probe_oracle.remote(steps_text=steps_text or 150, steps_dec=steps_dec or 250,
                                  skip_opt=skip_opt, force_opt=force_opt, voices=voices, out=out or "/data/runs/probe_oracle",
                                  teacher_cache_dir=teacher_cache_dir, inits=inits))
    elif stage == "gen_corpus":
        print(gen_corpus.remote(voices=voices, force=force_opt))
    elif stage == "gen_blends":
        print(gen_blends.remote())
    elif stage == "revise_split":
        print(revise_split.remote())
    elif stage == "fix_eval_voices":
        print(fix_eval_voices.remote())
    elif stage == "compute_descriptors":
        print(compute_descriptors.remote(corpus=out or "/data/corpus/kokoro28"))
    elif stage == "inspect_oracle_styles":
        print(inspect_oracle_styles.remote(path=out or "/data/runs/probe_oracle/oracle_styles.pt"))
    elif stage == "analyze_oracle":
        print(analyze_oracle.remote(oracle_dir=out or "/data/runs/probe_oracle"))
    elif stage == "inspect":
        print(inspect_models.remote())
    elif stage == "run_tests":
        print(run_tests.remote())
    elif stage == "check_mel":
        print(check_mel.remote())
    elif stage == "build_real_cond":
        print(build_real_cond.remote(text_ckpt=text_ckpt or "/data/runs/real_text/last.pt", corpus=corpus or "/data/corpus/real_pilot"))
    elif stage == "asr_probe":
        print(asr_probe.remote())
    elif stage == "real_corpus_check":
        print(real_corpus_check.remote())
    elif stage == "whisper_probe2":
        print(whisper_probe2.remote())
    elif stage == "eval_real_trained":
        print(eval_real_trained.remote(text_ckpt=text_ckpt or "/data/runs/real_text/last.pt",
                                       vhead_ckpt=vhead_ckpt or "/data/runs/real_vhead/last.pt",
                                       out=out or "/data/runs/eval_real_trained",
                                       speakers=voices or "3752,2803,2086,2035,5895,1988,251,6345,siva"))
    elif stage == "prepare_real_corpus":
        print(prepare_real_corpus.remote(speakers=voices or "", max_targets=max_per_voice or 0, out=out or "/data/corpus/real_pilot"))
    elif stage == "real_target_stats":
        print(real_target_stats.remote())
    elif stage == "real_prepare_probe":
        print(real_prepare_probe.remote())
    elif stage == "real_feature_variants":
        print(real_feature_variants.remote())
    elif stage == "real_retrieval_eval":
        print(real_retrieval_eval.remote())
    elif stage == "train_real_mapper":
        print(train_real_mapper.remote(train_speakers=voices or "3752,2803,2035,5895,1988",
                                       val_speakers=init_from or "2086,siva",
                                       steps=steps_text or 500, bs=bs or 4, lr=3e-4,
                                       out=out or "/data/runs/real_mapper"))
    elif stage == "real_feature_ood":
        print(real_feature_ood.remote())
    elif stage == "real_oracle_probe":
        print(real_oracle_probe.remote(speakers=init_from or "siva", inits=inits or "nearest", steps=steps_text or 60))
    elif stage == "private_voice_eval":
        print(private_voice_eval.remote())
    elif stage == "real_feature_probe":
        print(real_feature_probe.remote())
    elif stage == "eval_real_phase2":
        print(eval_real_phase2.remote())
    elif stage == "debug_bank":
        print(debug_bank.remote())
    elif stage == "eval_generated":
        print(eval_generated.remote(audio_dir=out or "/data/runs/onnx_pilot/audio", manifest=init_from or "/data/runs/onnx_pilot/manifest.jsonl", out=(out or "/data/runs/onnx_pilot").rstrip("/") + "_eval"))
    elif stage == "precompute_refs":
        print(precompute_refs.remote(corpus=out or "/data/corpus/kokoro28"))
    elif stage == "prepare_encoder_data":
        print(prepare_encoder_data.remote())
    elif stage == "train_encoder":
        print(train_encoder.remote(steps=steps_text or 3000, bs=bs or 32))
    elif stage == "train_text":
        print(train_text.remote(steps=steps_text or 6000, bs=bs or 32, freeze_core=freeze_core,
                                 out=out or "/data/runs/continuous_ecapa", extra_corpus=extra_corpus,
                                 feature_kind=feature_kind, multistyle=multistyle, init_adapters=init_adapters,
                                 f0_ref_weight=f0_ref_weight, init_from=init_from,
                                 reset_feature_stats=reset_feature_stats, corpus=corpus or "/data/corpus/kokoro28",
                                 eval_only=eval_only, style_dropout=style_dropout or 0.05,
                                 feature_noise=feature_noise or 0.01, core_lr=core_lr or 1e-4,
                                 adapter_lr=adapter_lr or 5e-4))
    elif stage == "train_vhead":
        print(train_vhead.remote(steps=steps_text or 8000, bs=bs or 16, freeze_core=freeze_core,
                                 out=out or "/data/runs/continuous_ecapa", init_from=init_from,
                                 extra_corpus=extra_corpus, feature_kind=feature_kind,
                                 multistyle=multistyle, init_adapters=init_adapters,
                                 spk_weight=spk_weight, spk_every=spk_every, spk_warmup=spk_warmup,
                                 reset_feature_stats=reset_feature_stats, corpus=corpus or "/data/corpus/kokoro28",
                                 eval_only=eval_only, style_dropout=style_dropout or 0.05,
                                 feature_noise=feature_noise or 0.01, core_lr=core_lr or 1e-4,
                                 adapter_lr=adapter_lr or 5e-4))
    elif stage == "eval_style_mapping":
        print(eval_style_mapping.remote(text_ckpt=text_ckpt, vhead_ckpt=vhead_ckpt, split=split,
                                        feature_kind=feature_kind, out=out or "/data/runs/style_mapping_dev"))
    elif stage == "export_encoder":
        print(export_encoder.remote())
    elif stage == "export_continuous":
        print(export_continuous.remote(text_ckpt=text_ckpt, vhead_ckpt=vhead_ckpt, out=out or "/data/models/continuous_pilot"))
    elif stage == "eval_continuous":
        print(eval_continuous.remote(text_ckpt=text_ckpt, vhead_ckpt=vhead_ckpt, out=out or "/data/runs/pilot_eval",
                                     split=split, extra_corpus=extra_corpus, n_refs=n_refs, max_per_voice=max_per_voice,
                                     feature_kind=feature_kind))
    elif stage == "train_vhead_gan":
        print(train_vhead_gan.remote(steps=steps_text or 4000, bs=bs or 8, freeze_core=freeze_core,
                                     out=out or "/data/runs/continuous_ecapa", init_from=init_from,
                                     extra_corpus=extra_corpus, feature_kind=feature_kind))
    else:
        raise SystemExit(f"unknown stage {stage!r}")
