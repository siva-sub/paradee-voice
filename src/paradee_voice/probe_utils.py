"""Shared utilities for the Paradee Voice analysis probes.

These helpers are deliberately small and explicit so that a future developer can
verify what tensors are being fed where. They target upstream Kokoro-82M and
Paradee-8M v1.3 checkpoints only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _upstream_training() -> Path:
    candidates = [Path("/app/vendor/paradee/training"), _repo_root() / "vendor/paradee/training"]
    for c in candidates:
        if (c / "scripts/student.py").exists():
            return c
    raise FileNotFoundError("could not find upstream Paradee training code")


def load_heldout_phonemes(n: int | None = None):
    p = _upstream_training() / "data/heldout_200.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    return rows[:n] if n else rows


def ensure_paradee_assets(dest: str | Path = "/data/assets/paradee_v13") -> Path:
    """Download the released Paradee 1.3 PyTorch files and config to `dest`."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "pytorch/text_side.pt").exists() and (dest / "pytorch/decoder.pt").exists() and (dest / "config.json").exists():
        return dest
    from huggingface_hub import snapshot_download
    snapshot_download(
        "sahilmahendrakar/Paradee-8M-v1.3",
        revision="v1.3",
        local_dir=str(dest),
        allow_patterns=["config.json", "pytorch/*", "onnx/*"],
    )
    return dest


def load_paradee(assets_dir: str | Path, device="cuda", n_voices: int = 8):
    """Load upstream TextStudent and VDecoder from the released Paradee 1.3 weights."""
    training = _upstream_training()
    if str(training / "scripts") not in sys.path:
        sys.path.insert(0, str(training / "scripts"))
    from student import TextStudent
    from vhead import VDecoder

    assets_dir = Path(assets_dir)
    cfg = json.load(open(assets_dir / "config.json", encoding="utf-8"))
    ts = TextStudent("s+mlp", n_voices=n_voices).to(device)
    sd_t = torch.load(assets_dir / "pytorch/text_side.pt", map_location="cpu", weights_only=True)
    if "model" in sd_t:
        sd_t = sd_t["model"]
    missing, unexpected = ts.load_state_dict(sd_t, strict=False)
    if [k for k in missing if "style" not in k] or unexpected:
        raise RuntimeError(f"text_side load mismatch missing={missing} unexpected={unexpected}")
    ts.eval()
    vd = VDecoder(head="v2", n_voices=n_voices).to(device)
    sd_d = torch.load(assets_dir / "pytorch/decoder.pt", map_location="cpu", weights_only=True)
    if "model" in sd_d:
        sd_d = sd_d["model"]
    missing, unexpected = vd.load_state_dict(sd_d, strict=False)
    if [k for k in missing if not k.startswith(("head.out_b", "head.out_mod"))] or unexpected:
        raise RuntimeError(f"decoder load mismatch missing={missing} unexpected={unexpected}")
    vd.eval()
    return ts, vd, cfg


@torch.no_grad()
def synth_with_styles(ts, vd, ids, s_text, s_dec, speed: float = 1.0):
    """Run Paradee's two halves with explicit text-side and decoder-side style vectors.

    ids: LongTensor [T] (already including BOS/EOS pad zeros).
    s_text: [32] or [1,32]; s_dec: [16] or [1,16].
    Returns float32 numpy waveform at 24 kHz.
    """
    dev = ids.device
    ids = ids[None].long()
    T = ids.shape[1]
    L = torch.tensor([T], device=dev)
    mask = (torch.arange(T, device=dev)[None] >= L[:, None])
    s_text = torch.as_tensor(s_text, device=dev, dtype=torch.float32).reshape(1, -1)
    s_dec = torch.as_tensor(s_dec, device=dev, dtype=torch.float32).reshape(1, -1)

    # text side (student.py TextStudent.forward, explicit style)
    bert = ts.bert(ids, attention_mask=(~mask).int())
    d_en = ts.bert_encoder(bert).transpose(-1, -2)
    d = ts.predictor.text_encoder(d_en, s_text, L, mask)
    x, _ = ts.predictor.lstm(d)
    dur = torch.sigmoid(ts.predictor.duration_proj(x)).sum(-1)
    t_en = ts.text_encoder(ids, L, mask)
    asr_tok = ts.asr_proj(t_en.transpose(-1, -2)).transpose(-1, -2)

    pred_dur = torch.round(dur / speed).clamp(min=1).long()[0]
    idx = torch.repeat_interleave(torch.arange(T, device=dev), pred_dur)
    F = len(idx)
    aln = torch.zeros(T, F, device=dev)
    aln[idx, torch.arange(F, device=dev)] = 1
    aln = aln[None]
    en = d.transpose(-1, -2) @ aln
    F0, N = ts.predictor.F0Ntrain(en, s_text)
    asr = asr_tok @ aln

    # decoder (VDecoder.forward, explicit style)
    F0c = vd.F0_conv(F0.unsqueeze(1))
    Nn = vd.N_conv(N.unsqueeze(1))
    z = vd.encode(torch.cat([asr, F0c, Nn], 1), s_dec)
    asr_res = vd.asr_res(asr)
    res = True
    for block in vd.decode:
        if res:
            z = torch.cat([z, asr_res, F0c, Nn], 1)
        z = block(z, s_dec)
        if block.upsample_type != "none":
            res = False
    y = vd.head(z, F0, noise=None, c0=None)
    return y[0].detach().float().cpu().numpy()


@torch.no_grad()
def synth_paradee(ts, vd, ids, text_voice=0, dec_voice=0, speed=1.0):
    return synth_with_styles(ts, vd, ids, ts.style[text_voice], vd.style[dec_voice], speed=speed)


@torch.no_grad()
def synth_paradee_swapped(ts, vd, ids, s_text, s_dec):
    return synth_with_styles(ts, vd, ids, s_text, s_dec)


@torch.no_grad()
def kokoro_run(km, ps: str, pack, device="cuda", speed: float = 1.0, seed: int = 0):
    """Run Kokoro-82M on a phoneme string with a given voicepack and return all intermediates.

    Mirrors upstream `gen_teacher.py` exactly, including the voicepack row index
    `T - 3 == len(ps) - 1` and the timbre/prosody split.
    """
    vocab = km.vocab
    ids = torch.LongTensor([[0, *[vocab[c] for c in ps if c in vocab], 0]]).to(device)
    T = ids.shape[1]
    r = pack[T - 3].to(device)
    if r.dim() == 1:
        r = r[None]
    L = torch.full((1,), T, device=device)
    mask = torch.zeros(1, T, dtype=torch.bool, device=device)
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
    return {
        "ids": ids[0].cpu(),
        "dur": dur.squeeze(0).cpu(),
        "pred_dur": pred_dur.cpu(),
        "d": d.squeeze(0).cpu(),
        "t_en": t_en.squeeze(0).cpu(),
        "F0": F0.squeeze(0).cpu(),
        "N": Nn.squeeze(0).cpu(),
        "asr": asr.squeeze(0).cpu(),
        "audio": audio.detach().float().cpu().numpy(),
        "ref_s": r.squeeze(0).cpu(),
    }


def f0_stats(wav, sr: int = 24000):
    import librosa
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(-1)
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr, frame_length=2048, hop_length=240)
    v = f0[voiced & np.isfinite(f0)]
    if v.size == 0:
        return {"mean": 0.0, "std": 0.0, "voiced_frames": 0}
    return {"mean": float(v.mean()), "std": float(v.std()), "voiced_frames": int(v.size)}
