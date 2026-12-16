#!/usr/bin/env python3
"""Probe 2: Oracle native-style capacity and reference->style adapter (Experiment 2 boundary).

Question: with Paradee-8M v1.3's backbone FROZEN, can its native style space
(32-d text-side style, 16-d decoder-side style) represent speakers it has never
seen, and can a small adapter map a speaker embedding to those styles?

Design
  - 28 English Kokoro voices; split into 20 train / 4 dev / 4 test speakers.
  - For every voice, render 3 reference utterances and 6 target utterances with
    Kokoro on CPU (device-canonical, same domain Paradee 1.3 was trained on).
  - Optimise ONLY two new style vectors (s_text, s_dec) per voice against the
    teacher targets (durations/F0/N/text features and waveform). Everything else
    in Paradee is frozen. This gives the "oracle style" upper bound for a voice.
  - Evaluate full-pipeline synthesis from those styles vs reference clips with
    ECAPA (speaker similarity), plus F0/duration and teacher anchors.
  - Fit small adapters (ridge / MLP) from reference ECAPA + prosody stats to the
    oracle style vectors on the 20 train voices; evaluate on dev/test (unseen
    speakers) and compare against oracle styles, nearest-train-voice style, and
    fixed 1.3 voices.

This is intentionally a small-sample diagnostic; it does not train the student
backbone and is not a production cloning system.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("results/probe_oracle")

ALL_VOICES = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]
TRAIN_VOICES = [
    "af_heart", "af_alloy", "af_aoede", "af_jessica", "af_kore", "af_nova", "af_river",
    "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_liam", "am_onyx",
    "am_santa", "am_puck", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable",
]
DEV_VOICES = ["af_nicole", "am_michael", "bf_alice", "bm_lewis"]
TEST_VOICES = ["af_bella", "am_fenrir", "bf_emma", "bm_george"]


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--teacher-device", default="cpu")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--steps-text", type=int, default=150)
    ap.add_argument("--steps-dec", type=int, default=250)
    ap.add_argument("--n-ref", type=int, default=3)
    ap.add_argument("--n-target", type=int, default=6)
    ap.add_argument("--voices", default="")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--skip-opt", action="store_true", help="reuse cached oracle styles")
    ap.add_argument("--force-opt", action="store_true", help="re-optimise even if cached styles exist")
    ap.add_argument("--teacher-cache-dir", default="", help="reuse teacher cache from another run")
    ap.add_argument("--inits", default="", help="comma list of init modes: nearest,mean,af_heart,bf_isabella,am_puck,bm_fable")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "samples").mkdir(exist_ok=True)

    import torch
    import torch.nn.functional as F
    import torchaudio
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from kokoro import KPipeline
    from speechbrain.inference.speaker import EncoderClassifier
    sys.path.insert(0, "/app/src")
    from paradee_voice.probe_utils import (
        load_heldout_phonemes, load_paradee, synth_with_styles, kokoro_run,
        f0_stats, ensure_paradee_assets,
    )

    dev = torch.device(args.device)
    tdev = torch.device(args.teacher_device)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)

    # validate split
    all_used = TRAIN_VOICES + DEV_VOICES + TEST_VOICES
    assert len(all_used) == len(set(all_used)) == 28, (len(all_used), len(set(all_used)))
    assert set(all_used) == set(ALL_VOICES), (set(ALL_VOICES) - set(all_used), set(all_used) - set(ALL_VOICES))
    voices = args.voices.split(",") if args.voices else all_used
    split = {}
    for v in TRAIN_VOICES: split[v] = "train"
    for v in DEV_VOICES: split[v] = "dev"
    for v in TEST_VOICES: split[v] = "test"

    held = load_heldout_phonemes()
    ref_ps = [r["phonemes"] for r in held[: args.n_ref]]
    tgt_ps = [r["phonemes"] for r in held[30:30 + args.n_target]]
    ref_texts = [r["text"] for r in held[: args.n_ref]]
    tgt_texts = [r["text"] for r in held[30:30 + args.n_target]]

    # ------------------------------------------------------------ teacher cache
    cache_dir = Path(args.teacher_cache_dir) if args.teacher_cache_dir else OUT / "teacher_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[teacher] {len(voices)} voices on {tdev}: {args.n_ref} refs + {args.n_target} targets", flush=True)
    pipe = KPipeline(lang_code="a", device=str(tdev), repo_id="hexgrad/Kokoro-82M")
    km = pipe.model.eval()
    packs = {}
    for v in voices:
        p = hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt")
        packs[v] = torch.load(p, map_location="cpu", weights_only=True).float()
    t0 = time.time()
    for vi, v in enumerate(voices):
        cache = cache_dir / f"{v}.pt"
        if cache.exists():
            continue
        ref_audio = [kokoro_run(km, ps, packs[v], device=tdev)["audio"] for ps in ref_ps]
        targets = [kokoro_run(km, ps, packs[v], device=tdev) for ps in tgt_ps]
        torch.save({"ref_audio": ref_audio, "targets": targets}, cache)
        print(f"  [{vi + 1}/{len(voices)}] {v}  ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------ ECAPA
    print("[ecapa] loading ...", flush=True)
    spk = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(OUT / "ecapa"),
        run_opts={"device": str(dev)},
    )
    spk.eval()

    @torch.no_grad()
    def embed(wav):
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None]
        x = torchaudio.functional.resample(x, 24000, 16000).to(dev)
        e = spk.encode_batch(x).squeeze().detach().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-12)

    def cosine(a, b):
        a = np.asarray(a, dtype=np.float64).reshape(-1); b = np.asarray(b, dtype=np.float64).reshape(-1)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def prosody_stats(wav):
        f = f0_stats(wav)
        y = np.asarray(wav, dtype=np.float32)
        rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
        return {"f0_mean": f["mean"], "f0_std": f["std"], "rms": rms, "dur_s": len(y) / 24000.0}

    # reference embeddings and features
    ref_meta = {}
    for v in voices:
        d = torch.load(cache_dir / f"{v}.pt", weights_only=False)
        es = [embed(a) for a in d["ref_audio"]]
        e = np.mean(es, 0); e /= np.linalg.norm(e) + 1e-12
        st = [prosody_stats(a) for a in d["ref_audio"]]
        feat = np.concatenate([e, [np.mean([s["f0_mean"] for s in st]), np.mean([s["f0_std"] for s in st]),
                                    np.mean([s["rms"] for s in st]), np.mean([s["dur_s"] for s in st])]])
        ref_meta[v] = {"ecapa": e, "features": feat.astype(np.float32), "prosody": st,
                       "target_embeddings": [embed(t["audio"]) for t in d["targets"]]}

    # ------------------------------------------------------------ Paradee
    print("[paradee] loading ...", flush=True)
    assets = ensure_paradee_assets()
    ts, vd, cfg = load_paradee(str(assets), dev)
    vocab = cfg["vocab"]
    for p in ts.parameters(): p.requires_grad_(False)
    for p in vd.parameters(): p.requires_grad_(False)
    base_text = ts.style[:4].detach().mean(0)
    base_dec = vd.style[:4].detach().mean(0)
    base_names = ["af_heart", "bf_isabella", "am_puck", "bm_fable"]
    import torch as _t
    _rf = _t.load("/data/corpus/kokoro28/ref_features.pt", map_location="cpu", weights_only=False)["voices"]
    base_e = {}
    for _bn in base_names:
        _e = _t.stack([r["ecapa"] for r in _rf[_bn]]).mean(0)
        base_e[_bn] = _e / _e.norm().clamp_min(1e-8)
    # Optimising through an LSTM needs training mode; disable dropout so the objective is deterministic.
    import torch.nn as nn
    for m in ts.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    ts.train()
    vd.eval()
    print(f"base text norm {base_text.norm():.3f}, dec norm {base_dec.norm():.3f}", flush=True)

    mel = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=256, n_mels=80).to(dev)

    def spec_losses(y, t):
        # y,t [S] on device, same length
        lm = F.l1_loss(torch.log(mel(y[None]).clamp_min(1e-5)), torch.log(mel(t[None]).clamp_min(1e-5)))
        ls = 0.0
        for n in (512, 1024, 2048):
            w = torch.hann_window(n, device=dev)
            Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
            T = torch.stft(t, n, n // 4, window=w, return_complex=True).abs()
            ls = ls + (T - Y).norm() / T.norm().clamp_min(1e-5) + F.l1_loss(torch.log(Y.clamp_min(1e-5)), torch.log(T.clamp_min(1e-5)))
        return lm, ls / 3

    @torch.no_grad()
    def quick_synth(ids_t, s_text, s_dec, speed=1.0):
        return synth_with_styles(ts, vd, ids_t, s_text, s_dec, speed=speed)

    def text_losses(rows, s_text):
        """rows: list of teacher target dicts. Optimise style on teacher-forced alignment."""
        # batch by padding tokens/frames
        B = len(rows)
        T = max(len(r["ids"]) for r in rows)
        Fmax = max(int(torch.as_tensor(r["pred_dur"]).sum()) for r in rows)
        ids = torch.zeros(B, T, dtype=torch.long, device=dev)
        L = torch.tensor([len(r["ids"]) for r in rows], device=dev)
        dur_t = torch.zeros(B, T, device=dev)
        aln = torch.zeros(B, T, Fmax, device=dev)
        F0_t = torch.zeros(B, 2 * Fmax, device=dev)
        N_t = torch.zeros(B, 2 * Fmax, device=dev)
        t_en = torch.zeros(B, 512, T, device=dev)
        tm = torch.zeros(B, T, dtype=torch.bool, device=dev)
        fm = torch.zeros(B, 2 * Fmax, dtype=torch.bool, device=dev)
        for i, r in enumerate(rows):
            t = len(r["ids"]); f = len(r["F0"])
            ids[i, :t] = torch.as_tensor(r["ids"], dtype=torch.long, device=dev)
            dur_t[i, :t] = torch.as_tensor(r["dur"], dtype=torch.float32, device=dev)
            t_en[i, :, :t] = torch.as_tensor(r["t_en"], dtype=torch.float32, device=dev)
            # alignment from teacher pred_dur
            pd_ = torch.as_tensor(r["pred_dur"], dtype=torch.long)
            idx = torch.repeat_interleave(torch.arange(len(pd_)), pd_)
            nfr = len(idx)
            a = torch.zeros(len(pd_), nfr)
            a[idx, torch.arange(nfr)] = 1
            aln[i, :t, :nfr] = a.to(dev)
            F0_t[i, :f] = torch.as_tensor(r["F0"], dtype=torch.float32, device=dev)
            N_t[i, :f] = torch.as_tensor(r["N"], dtype=torch.float32, device=dev)
            tm[i, :t] = True; fm[i, :f] = True
        mask = torch.arange(T, device=dev)[None] >= L[:, None]
        bert = ts.bert(ids, attention_mask=(~mask).int())
        d_en = ts.bert_encoder(bert).transpose(-1, -2)
        s = s_text.reshape(1, -1).expand(B, -1)
        d = ts.predictor.text_encoder(d_en, s, L, mask)
        x, _ = ts.predictor.lstm(d)
        pdur = torch.sigmoid(ts.predictor.duration_proj(x)).sum(-1)
        t_en_p = ts.text_encoder(ids, L, mask)
        asr_p = ts.asr_proj(t_en_p.transpose(-1, -2)).transpose(-1, -2)
        en = d.transpose(-1, -2) @ aln
        pF0, pN = ts.predictor.F0Ntrain(en, s)
        l_dur = (F.l1_loss(torch.log(pdur.clamp_min(1e-3)), torch.log(dur_t.clamp_min(1e-3)), reduction="none") * tm).sum() / tm.sum()
        l_f0 = (F.l1_loss(pF0, F0_t, reduction="none") * fm).sum() / fm.sum() / 100
        l_n = (F.l1_loss(pN, N_t, reduction="none") * fm).sum() / fm.sum()
        l_asr = (F.l1_loss(asr_p, t_en, reduction="none") * tm[:, None]).sum() / tm.sum() / 512
        return l_dur + l_f0 + l_n + l_asr, {"dur": float(l_dur.detach()), "f0": float(l_f0.detach()), "n": float(l_n.detach()), "asr": float(l_asr.detach())}

    def dec_loss(rows, s_dec, teacher_feat=True):
        """Teacher-forced decoder style optimisation, batched. Returns (mel+STFT loss, mel)."""
        B = len(rows)
        lens_f = [int(torch.as_tensor(r["pred_dur"]).sum()) for r in rows]
        Fmax = max(lens_f)
        asr = torch.zeros(B, 512, Fmax, device=dev)
        F0 = torch.zeros(B, 2 * Fmax, device=dev)
        N = torch.zeros(B, 2 * Fmax, device=dev)
        au = torch.zeros(B, 600 * Fmax, device=dev)
        lens = []
        for i, r in enumerate(rows):
            f = lens_f[i]; lens.append(f)
            asr[i, :, :f] = torch.as_tensor(r["asr"], dtype=torch.float32, device=dev)
            F0[i, :2 * f] = torch.as_tensor(r["F0"], dtype=torch.float32, device=dev)
            N[i, :2 * f] = torch.as_tensor(r["N"], dtype=torch.float32, device=dev)
            au[i, :600 * f] = torch.as_tensor(r["audio"], dtype=torch.float32, device=dev)
        s = s_dec.reshape(1, -1)
        F0c = vd.F0_conv(F0.unsqueeze(1)); Nn = vd.N_conv(N.unsqueeze(1))
        z = vd.encode(torch.cat([asr, F0c, Nn], 1), s)
        asr_res = vd.asr_res(asr); res = True
        for block in vd.decode:
            if res: z = torch.cat([z, asr_res, F0c, Nn], 1)
            z = block(z, s)
            if block.upsample_type != "none": res = False
        gen = torch.Generator(device=dev).manual_seed(1234)
        noise = torch.randn(B, 600 * Fmax, generator=gen, device=dev)
        y = vd.head(z, F0, noise=noise)  # [B, 600*Fmax]
        tot = 0.0; lm_tot = 0.0
        for i, f in enumerate(lens):
            k = 600 * f
            lm, ls = spec_losses(y[i, :k], au[i, :k])
            tot = tot + lm + ls; lm_tot = lm_tot + lm.item()
        return tot / B, lm_tot / B

    # ------------------------------------------------------------ optimise oracle styles
    styles_path = OUT / "oracle_styles.pt"
    if args.force_opt and styles_path.exists():
        styles_path.unlink()
    oracle = torch.load(styles_path, map_location="cpu", weights_only=False) if styles_path.exists() else {}
    if args.skip_opt:
        assert oracle, "no cached oracle styles"
    else:
        for vi, v in enumerate(voices):
            if v in oracle:
                continue
            d = torch.load(cache_dir / f"{v}.pt", weights_only=False)
            rows = d["targets"]
            # initialise from the nearest released 1.3 English voice (ECAPA geometry of reference clips)
            sims = [(cosine(ref_meta[v]["ecapa"], base_e[bn].numpy()), i) for i, bn in enumerate(base_names)]
            sims.sort(reverse=True)
            bi = sims[0][1]
            init_names = [x.strip() for x in args.inits.split(",") if x.strip()] if args.inits else ["nearest"]
            mean_t = ts.style[:4].detach().mean(0); mean_d = vd.style[:4].detach().mean(0)
            best = None
            t0 = time.time()
            for init_name in init_names:
                if init_name == "nearest":
                    it, idc = ts.style[bi].detach().clone(), vd.style[bi].detach().clone()
                    label = f"nearest:{base_names[bi]}"
                elif init_name == "mean":
                    it, idc = mean_t.clone(), mean_d.clone(); label = "mean"
                elif init_name in base_names:
                    k = base_names.index(init_name); it, idc = ts.style[k].detach().clone(), vd.style[k].detach().clone(); label = init_name
                else:
                    raise ValueError(f"unknown init {init_name}")
                s_text = it.requires_grad_(True); s_dec = idc.requires_grad_(True)
                opt_t = torch.optim.Adam([s_text], lr=args.lr)
                for step in range(args.steps_text):
                    opt_t.zero_grad(); loss, _ = text_losses(rows, s_text); loss.backward(); opt_t.step()
                tl, td = text_losses(rows, s_text)
                opt_d = torch.optim.Adam([s_dec], lr=args.lr)
                for step in range(args.steps_dec):
                    opt_d.zero_grad(); loss, lm = dec_loss(rows, s_dec, teacher_feat=True); loss.backward(); opt_d.step()
                dl, lmv = dec_loss(rows, s_dec, teacher_feat=True)
                score = float(tl.detach()) + float(dl.detach())
                print(f"    init {label}: text {float(tl.detach()):.3f} dec {float(dl.detach()):.3f} mel {lmv:.3f}", flush=True)
                if best is None or score < best[0]:
                    best = (score, {"text": s_text.detach().cpu(), "dec": s_dec.detach().cpu(),
                                    "text_loss": float(tl.detach()), "dec_loss": float(dl.detach()), "mel": float(lmv),
                                    "init": label})
            oracle[v] = best[1]
            print(f"  [{vi + 1}/{len(voices)}] {v:12s} best {oracle[v]['init']} text {oracle[v]['text_loss']:.3f} dec {oracle[v]['dec_loss']:.3f} mel {oracle[v]['mel']:.3f}  {time.time() - t0:.0f}s", flush=True)
            torch.save(oracle, styles_path)

    # ------------------------------------------------------------ evaluate oracle full pipeline
    print("[eval] oracle full-pipeline synthesis ...", flush=True)
    eval_rows = []
    for v in voices:
        if v not in oracle:
            continue
        d = torch.load(cache_dir / f"{v}.pt", weights_only=False)
        ref_e = ref_meta[v]["ecapa"]
        outs = []
        for k, r in enumerate(d["targets"]):
            ids_t = torch.as_tensor(r["ids"], dtype=torch.long, device=dev)
            y = quick_synth(ids_t, oracle[v]["text"], oracle[v]["dec"])
            outs.append(y)
            if v in TEST_VOICES and k < 2:
                sf.write(OUT / "samples" / f"oracle_{v}_{k}.wav", y, 24000)
                sf.write(OUT / "samples" / f"teacher_{v}_{k}.wav", r["audio"], 24000)
        gen_e = [embed(y) for y in outs]
        m = np.mean(gen_e, 0); m /= np.linalg.norm(m) + 1e-12
        tgt_e = ref_meta[v]["target_embeddings"]
        tm = np.mean(tgt_e, 0); tm /= np.linalg.norm(tm) + 1e-12
        f0s = [f0_stats(y)["mean"] for y in outs]
        tf0s = [f0_stats(r["audio"])["mean"] for r in d["targets"]]
        eval_rows.append({
            "voice": v, "split": split[v],
            "ecapa_targets_vs_ref": round(cosine(m, ref_e), 4),
            "teacher_targets_vs_ref": round(cosine(tm, ref_e), 4),
            "oracle_vs_teacher_targets": round(cosine(m, tm), 4),
            "f0_generated_mean": round(float(np.mean(f0s)), 1),
            "f0_teacher_mean": round(float(np.mean(tf0s)), 1),
            "dur_generated_mean": round(float(np.mean([len(y) / 24000 for y in outs])), 2),
            "dur_teacher_mean": round(float(np.mean([len(r["audio"]) / 24000 for r in d["targets"]])), 2),
            "ecapa_to_teacher_same": round(float(np.mean([cosine(e, tm) for e in gen_e])), 4),
        })
        print(f"  {v:12s} {split[v]:5s} gen-ref {eval_rows[-1]['ecapa_targets_vs_ref']:.3f}  teacher-ref {eval_rows[-1]['teacher_targets_vs_ref']:.3f}  oracle-teacher {eval_rows[-1]['oracle_vs_teacher_targets']:.3f}  f0 {eval_rows[-1]['f0_generated_mean']}/{eval_rows[-1]['f0_teacher_mean']}", flush=True)

    # ------------------------------------------------------------ adapter
    print("[adapter] fitting reference -> style adapters ...", flush=True)
    # features: ECAPA + prosody stats; target: 32-d text style + 16-d dec style
    def feature(v): return ref_meta[v]["features"].astype(np.float64)
    def target(v): return np.concatenate([oracle[v]["text"].numpy(), oracle[v]["dec"].numpy()]).astype(np.float64)
    train_v = [v for v in voices if split[v] == "train" and v in oracle]
    dev_v = [v for v in voices if split[v] == "dev" and v in oracle]
    test_v = [v for v in voices if split[v] == "test" and v in oracle]
    if not train_v or not dev_v or not test_v:
        print(f"[adapter] skipped (train={len(train_v)} dev={len(dev_v)} test={len(test_v)})", flush=True)
        (OUT / "report.json").write_text(json.dumps({"config": vars(args), "oracle": eval_rows, "adapter": "skipped"}, indent=2))
        return
    Xtr = np.stack([feature(v) for v in train_v]); Ytr = np.stack([target(v) for v in train_v])
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    Xtr_n = (Xtr - mu) / sd
    C = Xtr_n.T @ Xtr_n
    def ridge_predict(X, alpha):
        Xn = (X - mu) / sd
        W = np.linalg.solve(C + alpha * np.eye(X.shape[1]), Xtr_n.T @ Ytr)
        b = Ytr.mean(0) - Xtr_n.mean(0) @ W
        return Xn @ W + b
    def eval_pred(vs, preds):
        rows = []
        for v, p in zip(vs, preds):
            st = torch.tensor(p[:32], dtype=torch.float32)
            sdc = torch.tensor(p[32:], dtype=torch.float32)
            d = torch.load(cache_dir / f"{v}.pt", weights_only=False)
            outs = [quick_synth(torch.as_tensor(r["ids"], dtype=torch.long, device=dev), st, sdc) for r in d["targets"]]
            m = np.mean([embed(y) for y in outs], 0); m /= np.linalg.norm(m) + 1e-12
            rows.append({"voice": v, "ecapa_ref": round(cosine(m, ref_meta[v]["ecapa"]), 4)})
            if v in TEST_VOICES:
                sf.write(OUT / "samples" / f"adapter_{v}.wav", outs[0], 24000)
        return rows
    # choose ridge alpha on dev
    best = None
    for alpha in [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        preds = ridge_predict(np.stack([feature(v) for v in dev_v]), alpha)
        rows = eval_pred(dev_v, preds)
        m = float(np.mean([r["ecapa_ref"] for r in rows]))
        print(f"  ridge alpha={alpha:g} dev mean ecapa_ref={m:.4f}", flush=True)
        if best is None or m > best[0]: best = (m, alpha, rows)
    alpha = best[1]
    dev_rows = best[2]
    test_preds = ridge_predict(np.stack([feature(v) for v in test_v]), alpha)
    test_rows = eval_pred(test_v, test_preds)

    # nearest training voice baseline
    nn_dev, nn_test = [], []
    for v, bucket in ((dev_v, nn_dev), (test_v, nn_test)):
        for t in v:
            sims = [(cosine(ref_meta[t]["ecapa"], ref_meta[tr]["ecapa"]), tr) for tr in train_v]
            sims.sort(reverse=True)
            nearest = sims[0][1]
            p = target(nearest)
            st = torch.tensor(p[:32], dtype=torch.float32); sdc = torch.tensor(p[32:], dtype=torch.float32)
            d = torch.load(cache_dir / f"{t}.pt", weights_only=False)
            outs = [quick_synth(torch.as_tensor(r["ids"], dtype=torch.long, device=dev), st, sdc) for r in d["targets"]]
            m = np.mean([embed(y) for y in outs], 0); m /= np.linalg.norm(m) + 1e-12
            bucket.append({"voice": t, "nearest": nearest, "nearest_sim": round(sims[0][0], 3),
                           "ecapa_ref": round(cosine(m, ref_meta[t]["ecapa"]), 4)})

    report = {
        "config": vars(args),
        "split": {"train": TRAIN_VOICES, "dev": DEV_VOICES, "test": TEST_VOICES},
        "teacher_anchors": {
            "same_voice_cross_sentence_mean_ecapa": round(float(np.mean([cosine(ref_meta[v]["ecapa"], np.mean(ref_meta[v]["target_embeddings"], 0)) for v in voices])), 4),
            "cross_voice_mean_ecapa": round(float(np.mean([cosine(ref_meta[voices[i]]["ecapa"], ref_meta[voices[j]]["ecapa"]) for i in range(len(voices)) for j in range(i + 1, len(voices))])), 4),
        },
        "oracle": eval_rows,
        "oracle_summary": {
            "all_gen_ref": round(float(np.mean([r["ecapa_targets_vs_ref"] for r in eval_rows])), 4),
            "all_teacher_ref": round(float(np.mean([r["teacher_targets_vs_ref"] for r in eval_rows])), 4),
            "all_oracle_teacher": round(float(np.mean([r["oracle_vs_teacher_targets"] for r in eval_rows])), 4),
            "test_gen_ref": round(float(np.mean([r["ecapa_targets_vs_ref"] for r in eval_rows if r["split"] == "test"])), 4),
            "test_teacher_ref": round(float(np.mean([r["teacher_targets_vs_ref"] for r in eval_rows if r["split"] == "test"])), 4),
        },
        "adapter": {
            "alpha": alpha, "dev": dev_rows,
            "dev_mean": round(float(np.mean([r["ecapa_ref"] for r in dev_rows])), 4),
            "test": test_rows,
            "test_mean": round(float(np.mean([r["ecapa_ref"] for r in test_rows])), 4),
            "nearest_dev": nn_dev, "nearest_test": nn_test,
            "nearest_test_mean": round(float(np.mean([r["ecapa_ref"] for r in nn_test])), 4),
            "oracle_test_mean": round(float(np.mean([r["ecapa_targets_vs_ref"] for r in eval_rows if r["split"] == "test"])), 4),
        },
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("teacher_anchors", "oracle_summary", "adapter")}, indent=2)[:8000], flush=True)
    print(f"wrote {OUT / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
