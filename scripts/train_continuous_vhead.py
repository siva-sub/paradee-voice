#!/usr/bin/env python3
"""Train continuous reference conditioning for Paradee's decoder/source-filter head.

Initialises the decoder from upstream Paradee-8M v1.3 and conditions it on a
speaker feature vector through a small StyleAdapter. Supports:
  - clean fine-tuning with log-mel + multi-resolution STFT + fine-STFT +
    harmonicity/modulation statistic losses (upstream v1.1 recipe), and
  - adversarial fine-tuning with MPD/MRD discriminators (upstream stage 2).

Stage 1:
  python scripts/train_continuous_vhead.py --steps 8000 --fine-stft --harm-weight 2 --mod-weight 5
Stage 2:
  python scripts/train_continuous_vhead.py --gan --mel-weight 3 --bs 8 --steps 4000 --init-from .../last.pt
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
import torch
import torch.nn.functional as F

sys.path.insert(0, "/app/src")
sys.path.insert(0, "/app/vendor/paradee/training/scripts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--extra-corpus", default="", help="optional extra train-only corpus, e.g. /data/corpus/kokoro28_blends")
    ap.add_argument("--feature-kind", default="ecapa_stats", choices=["ecapa_stats", "rich"])
    ap.add_argument("--assets", default="/data/assets/paradee_v13")
    ap.add_argument("--out", default="/data/runs/continuous_ecapa")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--adapter-lr", type=float, default=5e-4)
    ap.add_argument("--freeze-core", type=int, default=0)
    ap.add_argument("--gan", action="store_true")
    ap.add_argument("--mel-weight", type=float, default=1.0)
    ap.add_argument("--gan-weight", type=float, default=1.0)
    ap.add_argument("--fm-weight", type=float, default=2.0)
    ap.add_argument("--fine-stft", action="store_true")
    ap.add_argument("--harm-weight", type=float, default=0.0)
    ap.add_argument("--mod-weight", type=float, default=0.0)
    ap.add_argument("--style-dropout", type=float, default=0.05)
    ap.add_argument("--feature-noise", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tag", default="")
    ap.add_argument("--multistyle", action="store_true", help="per-block style bank (Phase-2 multi-vector conditioning)")
    ap.add_argument("--init-adapters", default="", help="Phase-1 checkpoint whose decoder adapter initialises the multi-style adapter")
    ap.add_argument("--spk-weight", type=float, default=0.0, help="weight on ECAPA speaker-consistency loss (1 - cosine)")
    ap.add_argument("--spk-every", type=int, default=4, help="apply speaker loss every N steps")
    ap.add_argument("--spk-warmup", type=int, default=1000, help="start speaker loss after this many steps")
    ap.add_argument("--reset-feature-stats", action="store_true", help="after init-from, re-standardise features with the current corpus stats (for real-domain fine-tuning)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    from paradee_voice.data import PilotCorpus, decoder_batch, _align_matrix
    from paradee_voice.models import (load_upstream_paradee, decode_with_style, StyleAdapter, DEC_STYLE_DIM,
                                      MultiStyleAdapter, DEC_BANK_SLOTS, decode_with_bank)
    from paradee_voice.probe_utils import ensure_paradee_assets
    from discriminators import Discriminators, d_loss, g_loss
    import torchaudio

    assets = ensure_paradee_assets(args.assets) if not Path(args.assets).exists() else Path(args.assets)
    corpus = PilotCorpus(args.corpus, extra_dirs=[x for x in args.extra_corpus.split(",") if x] or None, feature_kind=args.feature_kind)
    ts, vd, cfg = load_upstream_paradee(assets, device="cpu")
    vd = vd.to(dev)
    base_dec = vd.style[:4].detach().mean(0)
    if args.multistyle:
        adapter = MultiStyleAdapter(corpus.feature_dim, DEC_BANK_SLOTS, DEC_STYLE_DIM, hidden=256, base=base_dec).to(dev)
        adapter.set_feature_stats(corpus.feature_mean, corpus.feature_std)
        if args.init_adapters:
            _ck = torch.load(args.init_adapters, map_location="cpu", weights_only=False)
            adapter.init_from_style_adapter(_ck["adapter"], slice(0, DEC_STYLE_DIM))
            adapter.to(dev)
            print(f"initialised multi-style decoder adapter from {args.init_adapters}", flush=True)
    else:
        adapter = StyleAdapter(corpus.feature_dim, text_dim=0, dec_dim=DEC_STYLE_DIM, hidden=256,
                               base_dec=base_dec).to(dev)
        adapter.set_feature_stats(corpus.feature_mean, corpus.feature_std)
    if args.freeze_core:
        for p in vd.parameters(): p.requires_grad_(False)
    train_params = [p for p in vd.parameters() if p.requires_grad] + list(adapter.parameters())
    opt = torch.optim.AdamW([
        {"params": [p for p in vd.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.01},
        {"params": list(adapter.parameters()), "lr": args.adapter_lr, "weight_decay": 0.01},
    ], betas=(0.8, 0.99))
    sched = lambda s: min(1.0, s / 300.0) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    step = 0
    last = out / ("last_gan.pt" if args.gan else "last.pt")
    D = None; optD = None
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        vd.load_state_dict(ck["model"]); adapter.load_state_dict(ck["adapter"])
        if "opt" in ck: opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if args.gan and "D" in ck:
            D = Discriminators().to(dev); optD = torch.optim.AdamW(D.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
            D.load_state_dict(ck["D"]); optD.load_state_dict(ck["optD"])
        print(f"resumed step {step}", flush=True)
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=dev, weights_only=False)
        vd.load_state_dict(ck["model"]); adapter.load_state_dict(ck["adapter"])
        print(f"initialised from {args.init_from}", flush=True)
        if args.reset_feature_stats:
            adapter.set_feature_stats(corpus.feature_mean, corpus.feature_std)
            print("reset feature stats to current corpus mean/std", flush=True)
    else:
        print("initialised decoder from upstream Paradee 1.3", flush=True)
    if args.gan and D is None:
        D = Discriminators().to(dev)
        optD = torch.optim.AdamW(D.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)

    mel = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=256, n_mels=80).to(dev)

    def spec_losses(y, t):
        lm = F.l1_loss(torch.log(mel(y).clamp_min(1e-5)), torch.log(mel(t).clamp_min(1e-5)))
        SZ = (64, 128, 512, 1024, 2048) if args.fine_stft else (512, 1024, 2048)
        ls = 0
        for n in SZ:
            w = torch.hann_window(n, device=dev)
            Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
            T = torch.stft(t, n, n // 4, window=w, return_complex=True).abs()
            ls = ls + (T - Y).norm() / T.norm().clamp_min(1e-5) + F.l1_loss(torch.log(Y.clamp_min(1e-5)), torch.log(T.clamp_min(1e-5)))
        return lm, ls / len(SZ)

    def harm_loss(y, t, f0, n=2048, hop=512):
        w = torch.hann_window(n, device=dev); nfr = y.shape[-1] // hop + 1
        idx = (torch.arange(nfr, device=dev) * hop // 300).clamp(max=f0.shape[1] - 1)
        lo = (idx - 2).clamp(min=0); hi = (idx + 2).clamp(max=f0.shape[1] - 1)
        f = f0[:, idx]; v = (torch.minimum(torch.minimum(f0[:, lo], f), f0[:, hi]) > 100).float()
        fr = torch.arange(n // 2 + 1, device=dev) * 24000 / n
        ratio = fr[None, :, None] / f.clamp_min(60)[:, None]; frac = (ratio - ratio.round()).abs()
        mh, mi = (frac < 0.15).float(), ((frac - 0.5).abs() < 0.15).float()
        bands = torch.stack([((fr >= 1000 * b) & (fr < 1000 * (b + 1))).float() for b in range(1, 9)])
        o = []
        for x in (y, t):
            P = torch.stft(x, n, hop, window=w, return_complex=True).abs().pow(2)
            o.append(torch.log((torch.einsum("bft,kf->bkt", P * mh, bands) + 1e-8) / (torch.einsum("bft,kf->bkt", P * mi, bands) + 1e-8)))
        return ((o[0] - o[1]).abs() * v[:, None]).sum() / (v.sum() * 8).clamp_min(1)

    MODB = [(4, 8), (8, 12), (12, 16), (16, 21), (21, 29)]

    def mod_loss(y, t, cyc, uv, n=64, hop=16, win=75):
        w = torch.hann_window(n, device=dev); k = y.shape[-1] // hop + 1
        ph = 2 * torch.pi * F.pad(cyc, (0, hop))[:, ::hop][:, :k]
        v = F.pad(uv, (0, hop))[:, ::hop][:, :k]
        carr = torch.stack([fn(m * ph) for m in (1, 2) for fn in (torch.cos, torch.sin)], 1)
        Dd = []
        for x in (y, t):
            X = torch.stft(x, n, hop, window=w, return_complex=True).abs()
            e = torch.stack([X[:, a:b].sum(1) for a, b in MODB], 1)
            num = F.avg_pool1d((e[:, :, None] * carr[:, None]).flatten(1, 2), win, win // 2)
            den = F.avg_pool1d(e, win, win // 2).clamp_min(1e-5)
            Dd.append(2 * num.view(e.shape[0], 5, 4, -1) / den[:, :, None])
        vm = (F.avg_pool1d(v[:, None], win, win // 2) > 0.99).float()[:, :, None]
        return ((Dd[0] - Dd[1]).abs() * vm).sum() / (vm.sum() * 20).clamp_min(1)

    ts.eval()
    vd.train(); adapter.train()
    mean_feat = corpus.feature_mean.to(dev)
    spk_model = None
    if args.spk_weight > 0:
        from speechbrain.inference.speaker import EncoderClassifier
        import torchaudio
        spk_model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="/data/corpus/kokoro28/ecapa", run_opts={"device": str(dev)})
        for p_ in spk_model.parameters(): p_.requires_grad_(False)
        spk_model.eval()
        print(f"speaker-consistency loss enabled: weight {args.spk_weight}, every {args.spk_every}, warmup {args.spk_warmup}", flush=True)

    def features_for(rows, rng, eval_mode=False):
        if eval_mode:
            return torch.stack([corpus.mean_feature(r["voice"]) for r in rows]).to(dev).float()
        fs = [r["cond_feat"].float() if "cond_feat" in r else corpus.sample_feature(r["voice"], rng=rng) for r in rows]
        f = torch.stack(fs).to(dev).float()
        if args.feature_noise > 0:
            f = f + torch.randn_like(f) * args.feature_noise * corpus.feature_std.to(dev)
        return f

    def forward_batch(batch, feats):
        asr = batch["asr"].to(dev); F0 = batch["F0"].to(dev); N = batch["N"].to(dev)
        c0 = batch["c0"].to(dev); au = batch["audio"].to(dev)
        if args.style_dropout > 0:
            drop = torch.rand(feats.shape[0], device=dev) < args.style_dropout
            if drop.any():
                feats = feats.clone(); feats[drop] = mean_feat
        if args.multistyle:
            bank = adapter(feats)
            y = decode_with_bank(vd, asr, F0, N, bank, noise=None, c0=c0)
        else:
            _, s_dec = adapter(feats)
            y = decode_with_style(vd, asr, F0, N, s_dec, noise=None, c0=c0)
        return y, au, F0

    @torch.no_grad()
    def evaluate(n_samples=8):
        vd.eval(); adapter.eval()
        # 1) fixed segment losses
        rows = corpus.dev_rows
        feats = features_for(rows, None, eval_mode=True)
        batch = decoder_batch(corpus, rows, seg=64, features=feats.detach().cpu(), train=False)
        y, au, F0 = forward_batch(batch, feats)
        lm, ls = spec_losses(y, au)
        lh = harm_loss(y, au, F0) if args.harm_weight > 0 else torch.tensor(0.0)
        lmod = mod_loss(y, au, vd.head.last["cyc"], vd.head.last["uv"]) if args.mod_weight > 0 else torch.tensor(0.0)
        # 2) full dev synthesis with teacher features, first N samples
        import soundfile as sf
        d = out / "samples"; d.mkdir(exist_ok=True)
        mels = []
        for i, r in enumerate(rows[:n_samples]):
            f_total = int(r["pred_dur"].sum())
            aln = _align_matrix(r["pred_dur"], f_total)
            if "cond_asr" in r:
                asr = r["cond_asr"].float()[None].to(dev)
                F0f = r["cond_F0"][:2 * f_total].float()[None].to(dev)
                Nf = r["cond_N"][:2 * f_total].float()[None].to(dev)
            else:
                asr = (r["t_en"].float() @ aln)[None].to(dev)
                F0f = r["F0"][:2 * f_total].float()[None].to(dev)
                Nf = r["N"][:2 * f_total].float()[None].to(dev)
            z1 = corpus.mean_feature(r["voice"])[None].to(dev).float()
            if args.multistyle:
                bank = adapter(z1)
                yy = decode_with_bank(vd, asr, F0f, Nf, bank)[0]
            else:
                _, s_dec = adapter(z1)
                yy = decode_with_style(vd, asr, F0f, Nf, s_dec)[0]
            tgt = r["audio"].float().to(dev) / 32767.0
            k = min(len(yy), len(tgt))
            mels.append(float(F.l1_loss(torch.log(mel(yy[:k])[0].clamp_min(1e-5)), torch.log(mel(tgt[:k])[0].clamp_min(1e-5)))))
            if i < 4:
                sf.write(d / f"dev_{i}_{r['voice']}.wav", yy[:k].cpu().numpy(), 24000)
                sf.write(d / f"dev_{i}_{r['voice']}_teacher.wav", tgt[:k].cpu().numpy(), 24000)
        vd.train(); adapter.train()
        return {"step": step, "mel": round(float(lm), 4), "stft": round(float(ls), 4),
                "harm": round(float(lh), 4), "mod": round(float(lmod), 4),
                "full_mel": round(float(np.mean(mels)), 4)}

    log = open(out / "log_vhead.jsonl", "a")
    if args.eval_only:
        print(json.dumps(evaluate(), indent=1)); return
    print(f"vhead continuous{' multi-style' if args.multistyle else ''}: core {sum(p.numel() for p in vd.parameters())/1e6:.2f}M + adapter {adapter.param_count()/1e3:.1f}k "
          f"| trainable core {sum(p.numel() for p in vd.parameters() if p.requires_grad)/1e6:.2f}M | freeze_core={bool(args.freeze_core)} gan={args.gan}", flush=True)
    rng = random.Random(args.seed)
    t0 = time.time(); s0 = step
    while step < args.steps:
        rows = [corpus.train_rows[rng.randrange(len(corpus.train_rows))] for _ in range(args.bs)]
        feats = features_for(rows, rng)
        batch = decoder_batch(corpus, rows, seg=args.seg, features=feats.detach().cpu(), rng=rng, train=True)
        y, au, F0 = forward_batch(batch, feats)
        if not torch.isfinite(y).all() or y.abs().max() > 10:
            print(f"skip non-finite/explosive batch at step {step + 1} (max {float(y.abs().max()):.2f})", flush=True)
            continue
        lm, ls = spec_losses(y, au)
        if args.gan:
            ld = d_loss(D, au, y); optD.zero_grad(); ld.backward(); optD.step()
            adv, fm = g_loss(D, au, y)
            loss = args.mel_weight * (lm + ls) + args.gan_weight * adv + args.fm_weight * fm
        else:
            loss = lm + ls
        if args.harm_weight > 0:
            lh = harm_loss(y, au, F0); loss = loss + args.harm_weight * lh
        if args.mod_weight > 0:
            lmod = mod_loss(y, au, vd.head.last["cyc"], vd.head.last["uv"]); loss = loss + args.mod_weight * lmod
        l_spk = None
        if args.spk_weight > 0 and spk_model is not None and (step + 1) >= args.spk_warmup and (step + 1) % args.spk_every == 0:
            import torchaudio
            y16 = torchaudio.functional.resample(y[:8], 24000, 16000)
            e_gen = spk_model.encode_batch(y16).reshape(y16.shape[0], -1)
            e_gen = torch.nn.functional.normalize(e_gen, dim=-1)
            tgt = torch.stack([corpus.mean_feature(v)[:192] for v in batch["voices"][:8]]).to(dev).float()
            tgt = torch.nn.functional.normalize(tgt, dim=-1)
            l_spk = (1.0 - (e_gen * tgt).sum(-1)).mean()
            loss = loss + args.spk_weight * l_spk
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 5.0); opt.step(); step += 1
        for g in opt.param_groups:
            g["lr"] = (args.lr if g is opt.param_groups[0] else args.adapter_lr) * sched(step)
        if step % 50 == 0:
            extra = f" adv {adv.item():.3f} fm {fm.item():.3f} d {ld.item():.3f}" if args.gan else ""
            if l_spk is not None: extra += f" spk {l_spk.item():.4f}"
            print(f"step {step} loss {loss.item():.4f} mel {lm.item():.4f} stft {ls.item():.4f}{extra} "
                  f"{(time.time()-t0)/(step-s0):.2f}s/step", flush=True)
        if step % 500 == 0 or step == args.steps:
            ck = {"model": vd.state_dict(), "adapter": adapter.state_dict(), "opt": opt.state_dict(),
                  "step": step, "config": vars(args)}
            if args.gan and D is not None:
                ck["D"] = D.state_dict(); ck["optD"] = optD.state_dict()
            torch.save(ck, last)
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(); print("EVAL", json.dumps(ev), flush=True); log.write(json.dumps(ev) + "\n"); log.flush()
            torch.save({"model": vd.state_dict(), "adapter": adapter.state_dict(), "step": step}, out / f"vhead_step{step}.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
