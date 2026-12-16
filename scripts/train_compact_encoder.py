#!/usr/bin/env python3
"""Distil the ECAPA speaker-encoder geometry into a 0.58M log-mel encoder (E4).

Data: `encoder_clips.pt` + 16 kHz WAVs from `prepare_encoder_data.py`.
Train speakers only; dev for model selection; test held out for final report.
Output: /data/runs/encoder/encoder.pt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/app/src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--out", default="/data/runs/encoder")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--crop_s", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    from paradee_voice.models import CompactSpeakerEncoder
    import torchaudio
    import soundfile as sf
    from paradee_voice.eval_metrics import roc_auc, eer

    data = torch.load(Path(args.corpus) / "encoder_clips.pt", map_location="cpu", weights_only=False)
    clips = data["clips"]
    train_clips = [c for c in clips if c["split"] == "train"]
    dev_clips = [c for c in clips if c["split"] == "dev"]
    test_clips = [c for c in clips if c["split"] == "test"]
    train_voices = sorted({c["voice"] for c in train_clips})
    print(f"clips: train {len(train_clips)} ({len(train_voices)} voices), dev {len(dev_clips)}, test {len(test_clips)}", flush=True)

    # Build 16k waveform cache from the corpus voice files (28 files) + 140 ref WAVs,
    # avoiding thousands of small FUSE reads.
    import soundfile as sf
    import torchaudio
    tload = time.time()
    cache = {}
    for vp in sorted((Path(args.corpus) / "voices").glob("*.pt")):
        row = torch.load(vp, map_location="cpu", weights_only=False)
        v = row["voice"]
        for j in range(len(row["refs"])):
            x, sr = sf.read(row["refs"][j]["audio"] if "audio" in row["refs"][j] else str(Path(args.corpus) / "refs" / v / f"ref_{j}.wav"), dtype="float32") if False else sf.read(str(Path(args.corpus) / "refs" / v / f"ref_{j}.wav"), dtype="float32")
            assert sr == 24000
            cache[f"{v}_ref{j}"] = torchaudio.functional.resample(torch.from_numpy(x)[None], 24000, 16000)[0].numpy()
        for r in row["targets"]:
            x = r["audio"].float() / 32767.0
            cache[r["target_id"]] = torchaudio.functional.resample(x[None], 24000, 16000)[0].numpy()
    missing = [c["clip_id"] for c in clips if c["clip_id"] not in cache]
    assert not missing, missing[:5]
    print(f"loaded {len(cache)} 16k waveforms in {time.time() - tload:.1f}s", flush=True)
    mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80,
                                               f_min=20, f_max=7600, power=2.0).to(dev)
    crop_n = int(args.crop_s * 16000)

    def prep(x, rng, augment):
        if len(x) < crop_n:
            x = np.pad(x, (0, crop_n - len(x)))
        if augment:
            a = rng.randrange(0, len(x) - crop_n + 1)
            x = x[a:a + crop_n].copy()
            x = x * (0.7 + 0.6 * rng.random())
            if rng.random() < 0.7:
                snr = 15 + 20 * rng.random()
                rms = np.sqrt(np.mean(x ** 2) + 1e-9)
                n = np.random.default_rng(int(rng.random() * 1_000_000_000)).standard_normal(len(x)).astype(np.float32) * rms * 10 ** (-snr / 20)
                x = x + n
        else:
            x = x[:crop_n]
            if len(x) < crop_n:
                x = np.pad(x, (0, crop_n - len(x)))
        return x

    def to_mel(xb):
        x = torch.from_numpy(np.stack(xb)).to(dev)
        m = torch.log(mel(x).clamp_min(1e-6))
        # per-utterance mean/var normalisation over time (not over batch)
        m = (m - m.mean(-1, keepdim=True)) / (m.std(-1, keepdim=True).clamp_min(1e-4))
        return m

    model = CompactSpeakerEncoder().to(dev)
    cls = nn.Linear(192, len(train_voices)).to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(cls.parameters()), lr=args.lr, weight_decay=1e-4)
    sched = lambda s: 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    rng = random.Random(args.seed)

    def target_batch(batch):
        return torch.stack([c["ecapa"] for c in batch]).to(dev).float()

    def encode_batch(clips_, augment):
        return to_mel([prep(cache[c["clip_id"]], rng, augment) for c in clips_])

    @torch.no_grad()
    def evaluate(clips_, n=120):
        model.eval()
        idx = np.linspace(0, len(clips_) - 1, num=min(n, len(clips_)), dtype=int)
        sel = [clips_[i] for i in idx]
        m = to_mel([prep(cache[c["clip_id"]], rng, False) for c in sel])
        e = model(m)
        t = target_batch(sel)
        cos = (e * t).sum(-1).mean().item()
        mse = F.mse_loss(e, t).item()
        E = e.cpu().numpy(); T = t.cpu().numpy()
        voices = [c["voice"] for c in sel]
        same, diff = [], []
        for i in range(len(sel)):
            for j in range(i + 1, len(sel)):
                s = float(E[i] @ E[j]); ts = float(T[i] @ T[j])
                (same if voices[i] == voices[j] else diff).append((s, ts))
        auc = roc_auc([x[0] for x in same], [x[0] for x in diff]) if same and diff else float("nan")
        eer_c = eer([x[0] for x in same], [x[0] for x in diff])["eer"] if same and diff else float("nan")
        eer_t = eer([x[1] for x in same], [x[1] for x in diff])["eer"] if same and diff else float("nan")
        model.train()
        return {"compact_ecapa_cos": round(cos, 4), "mse": round(mse, 4),
                "auc_compact": round(float(auc), 4), "eer_compact": round(float(eer_c), 4),
                "eer_ecapa": round(float(eer_t), 4), "n": len(sel)}

    log = open(out / "log.jsonl", "a")
    print(f"encoder params: {model.param_count()/1e3:.1f}k; train voices: {len(train_voices)}", flush=True)
    t0 = time.time(); best = -1
    for step in range(1, args.steps + 1):
        batch = [train_clips[rng.randrange(len(train_clips))] for _ in range(args.bs)]
        m = encode_batch(batch, augment=True)
        e = model(m)
        t = target_batch(batch)
        loss_cos = (1 - (e * t).sum(-1)).mean()
        loss_mse = F.mse_loss(e, t)
        logits = cls(e) * 16.0
        labels = torch.tensor([train_voices.index(c["voice"]) for c in batch], device=dev)
        loss_ce = F.cross_entropy(logits, labels)
        loss = loss_cos + 0.1 * loss_mse + 0.05 * loss_ce
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        for g in opt.param_groups: g["lr"] = args.lr * sched(step)
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} cos {loss_cos.item():.4f} ce {loss_ce.item():.3f} "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = {"step": step, **evaluate(dev_clips)}
            print("EVAL", json.dumps(ev), flush=True); log.write(json.dumps(ev) + "\n"); log.flush()
            if ev["compact_ecapa_cos"] > best:
                best = ev["compact_ecapa_cos"]
                torch.save({"model": model.state_dict(), "config": {"n_mels": 80, "f_min": 20, "f_max": 7600,
                            "n_fft": 400, "hop": 160, "crop_s": args.crop_s, "out_dim": 192},
                            "train_voices": train_voices, "step": step, "dev": ev}, out / "encoder.pt")
    final_test = evaluate(test_clips, n=200)
    report = {"train": {"n_clips": len(train_clips), "n_voices": len(train_voices)},
              "dev_clips": len(dev_clips), "test_clips": len(test_clips), "best_dev_cos": best,
              "final_test": final_test, "config": vars(args)}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("TEST", json.dumps(final_test), flush=True)
    print(f"saved {out / 'encoder.pt'}", flush=True)


if __name__ == "__main__":
    main()
