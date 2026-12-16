#!/usr/bin/env python3
"""Real-reference conditioning mapper: residual styles on top of the frozen
Phase-2 adapter, trained with ECAPA speaker-consistency loss on real LibriTTS-R
speakers.  Core and adapters are frozen; only a ~150k mapper is trained.
Evaluation: held-out real speaker + the user's own voice (never in training).
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, soundfile as sf
sys.path.insert(0, "/app/src")

class ResidualStyleMapper(nn.Module):
    def __init__(self, in_dim=290, hidden=256, dropout=0.1):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 48),
        )
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias); self.delta_bound = 1.0
    def forward(self, f):
        return self.delta_bound * torch.tanh(self.net((f - self.feat_mean) / self.feat_std))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/runs/real_mapper")
    ap.add_argument("--train-speakers", default="3752,2803,2035,5895,1988")
    ap.add_argument("--val-speakers", default="2086,siva")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--f0-weight", type=float, default=0.3)
    ap.add_argument("--reg-weight", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--extra-dir", default="/data/runs/real_extra")
    ap.add_argument("--delta-bound", type=float, default=1.0)
    ap.add_argument("--feat-noise", type=float, default=0.02)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    from paradee_voice import eval_metrics as em
    from paradee_voice.models import (load_upstream_paradee, StyleAdapter, build_alignment,
                                      decode_with_style, text_forward_with_style)
    from paradee_voice.probe_utils import ensure_paradee_assets
    from paradee_voice.speaker_features import extract_descriptors, combine_features
    from paradee_voice.mel import logmel16k
    from paradee_voice.data import PilotCorpus
    from speechbrain.inference.speaker import EncoderClassifier
    import onnxruntime as ort, torchaudio, librosa
    dev = torch.device(args.device)
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    assets = ensure_paradee_assets()
    ts, vd, _ = load_upstream_paradee(assets, device="cpu"); ts = ts.to(dev); vd = vd.to(dev)
    for p in list(ts.parameters()) + list(vd.parameters()): p.requires_grad_(False)
    ck = torch.load("/data/runs/continuous_rich_corrected/last.pt", map_location=dev, weights_only=False); ts.load_state_dict(ck["model"])
    ta = StyleAdapter(290, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"]); ta.eval()
    for p in ta.parameters(): p.requires_grad_(False)
    ck2 = torch.load("/data/runs/continuous_spk_vhead/last.pt", map_location=dev, weights_only=False); vd.load_state_dict(ck2["model"])
    da = StyleAdapter(290, text_dim=0, dec_dim=16, hidden=256).to(dev); da.load_state_dict(ck2["adapter"]); da.eval()
    for p in da.parameters(): p.requires_grad_(False)
    spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir="/data/runs/baseline_eval/cache/ecapa", run_opts={"device": str(dev)})
    for p in spk.parameters(): p.requires_grad_(False)
    spk.eval()
    wavlm = em.WavlmXVectorEncoder(device="cuda")
    corpus = PilotCorpus("/data/corpus/kokoro28", feature_kind="rich")
    vocab = json.load(open(Path(assets) / "config.json"))["vocab"]
    held = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")]
    for r in held: r["ids"] = [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]
    eval_s = held[0:4]
    # training sentences from synthetic train corpus (short, clean)
    train_rows = sorted(corpus.train_rows, key=lambda r: len(r["ids"]))
    train_sent = [torch.tensor(r["ids"], dtype=torch.long) for r in train_rows[:8]]
    enc_sess = ort.InferenceSession("/data/models/encoder/encoder_int8.onnx", providers=["CPUExecutionProvider"])
    ecapa_eval = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")
    def features_for(path):
        x, sr = sf.read(path, dtype="float32")
        x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
        mel = logmel16k(x16.astype(np.float32))
        e = enc_sess.run(None, {"mel": mel[None].astype(np.float32)})[0][0]
        d = extract_descriptors(x, sr)
        return combine_features(e, d).astype(np.float32), d
    # collect clips for train and val speakers
    all_refs = {}
    for s in ["3752", "2803", "2086", "2035", "5895", "1988"]:
        ps = sorted((Path("/data/runs/real_speaker_probe/data/refs") / s).glob("ref_*.wav"))
        ps += sorted((Path("/data/runs/real_speaker_probe/data/real_anchor") / s).glob("ua_*.wav"))
        all_refs[s] = [str(p) for p in ps]
    all_refs["siva"] = ["/data/runs/private_voice/ref_main.wav", "/data/runs/private_voice/ref_alt.wav"] + [str(p) for p in sorted(Path("/data/runs/private_voice/anchors").glob("seg_*.wav"))]
    clean_ref = {s: (Path("/data/runs/private_voice/ref_main.wav") if s == "siva" else Path("/data/runs/real_speaker_probe/data/refs") / s / "ref_main.wav") for s in all_refs}
    # extra real speakers (shards 2/3): 12 clips each + ref_main
    extra_dir = Path(args.extra_dir)
    extra_manifest = json.load(open(extra_dir / "manifest.json")) if (extra_dir / "manifest.json").exists() else {}
    for spk_id, info in extra_manifest.items():
        all_refs[spk_id] = [str(extra_dir / spk_id / f["file"]) for f in info["clips"]]
        clean_ref[spk_id] = extra_dir / spk_id / "ref_main.wav"
    if extra_manifest:
        print(f"extra speakers: {sorted(extra_manifest)}", flush=True)
    cache = out / "features.pt"
    if cache.exists():
        data = torch.load(cache, map_location="cpu", weights_only=False)
        feats, meta = data["feats"], data["meta"]
        print(f"loaded cached features {len(feats)} clips", flush=True)
    else:
        feats, meta = {}, {}
        t0 = time.time()
        for s, paths in all_refs.items():
            # target ECAPA + F0 stats from clean ref
            e0 = ecapa_eval.embed_files([str(clean_ref[s])])[0]
            e0 = np.asarray(e0, np.float32); e0 = e0 / (np.linalg.norm(e0) + 1e-9)
            d0 = extract_descriptors(*sf.read(clean_ref[s], dtype="float32"))
            meta[s] = {"ecapa": e0, "f0_mean": float(d0[0]), "f0_std": float(d0[1]), "clean_ref": str(clean_ref[s])}
            for p in paths:
                try:
                    f, d = features_for(p)
                    feats.setdefault(s, []).append({"path": p, "feat": f, "f0_mean": float(d[0]), "f0_std": float(d[1])})
                except Exception as ex:
                    print("skip", p, ex, flush=True)
            print(f"{s}: {len(feats.get(s, []))} clips ({time.time()-t0:.0f}s)", flush=True)
        torch.save({"feats": feats, "meta": meta}, cache)
    train_speakers = args.train_speakers.split(",")
    val_speakers = args.val_speakers.split(",")
    # clean reference feature per speaker (for evaluation); training excludes it
    clean_feat = {}
    for s in feats:
        match = [c for c in feats[s] if c["path"] == meta[s]["clean_ref"]]
        clean_feat[s] = match[0]["feat"] if match else feats[s][0]["feat"]
    mapper = ResidualStyleMapper(290, dropout=0.2).to(dev); mapper.delta_bound = args.delta_bound
    mapper.feat_mean.copy_(corpus.feature_mean); mapper.feat_std.copy_(corpus.feature_std)
    opt = torch.optim.AdamW(mapper.parameters(), lr=args.lr, weight_decay=0.01)
    def gen(ids, feats_t):
        B = feats_t.shape[0]
        ids = torch.as_tensor(ids, dtype=torch.long, device=dev)
        ids_b = ids[None].expand(B, -1)
        L = torch.full((B,), ids_b.shape[1], device=dev, dtype=torch.long)
        with torch.no_grad():
            base_t, _ = ta(feats_t); _, base_d = da(feats_t)
        delta = mapper(feats_t)
        st = base_t + delta[:, :32]; sd = base_d + delta[:, 32:]
        dur, _, _, asr_tok, d = text_forward_with_style(ts, ids_b, L, st)
        pred_dur = torch.round(dur).clamp(min=1).long()
        Fmax = int(pred_dur.sum(1).max().item())
        aln = torch.zeros(B, ids_b.shape[1], Fmax, device=dev)
        for b in range(B): aln[b] = build_alignment(pred_dur[b], F=Fmax)
        en = d.transpose(-1, -2) @ aln
        F0, N = ts.predictor.F0Ntrain(en, st)
        asr = asr_tok @ aln
        y = decode_with_style(vd, asr, F0, N, sd)
        return y, F0, delta
    def spk_emb(y):
        y16 = torchaudio.functional.resample(y, 24000, 16000)
        e = spk.encode_batch(y16).reshape(y16.shape[0], -1)
        return torch.nn.functional.normalize(e, dim=-1)
    def eval_speaker(s, n=4):
        mapper.eval(); ts.eval(); vd.eval()
        ref = meta[s]
        with torch.no_grad():
            ys = []
            f = torch.tensor([clean_feat[s]], device=dev)
            for r in eval_s[:n]:
                y, _, _ = gen(r["ids"], f)
                ys.append(y[0].detach().float().cpu().numpy())
        mapper.train(); ts.train(); vd.train()
        # ECAPA + WavLM against clean ref
        tmp = out / "_tmp"; tmp.mkdir(exist_ok=True)
        paths = []
        for i, y in enumerate(ys):
            p = tmp / f"{s}_{i}.wav"; sf.write(p, y, 24000); paths.append(str(p))
        e = ecapa_eval.embed_files(paths)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        ec = [float(x @ ref["ecapa"]) for x in e]
        w = wavlm.embed_files(paths); w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-9)
        w0 = wavlm.embed_files([ref["clean_ref"]])[0]; w0 = w0 / (np.linalg.norm(w0) + 1e-9)
        wl = [float(x @ w0) for x in w]
        return float(np.mean(ec)), float(np.mean(wl)), ys
    # baseline (delta=0)
    base_val = {}
    for s in val_speakers:
        base_val[s] = eval_speaker(s)[:2]
    print("base val", base_val, flush=True)
    best = {"score": -9}; hist = []
    for step in range(1, args.steps + 1):
        mapper.train(); ts.train(); vd.train()
        B = args.bs
        sps = [random.choice(train_speakers) for _ in range(B)]
        f = torch.stack([torch.tensor(random.choice([c for c in feats[s] if c["path"] != meta[s]["clean_ref"]] or feats[s])["feat"], device=dev) for s in sps])
        if args.feat_noise > 0:
            f = f + torch.randn_like(f) * args.feat_noise * mapper.feat_std
        tgt = torch.stack([torch.tensor(meta[s]["ecapa"], device=dev) for s in sps])
        f0m = torch.tensor([meta[s]["f0_mean"] for s in sps], device=dev); f0s = torch.tensor([meta[s]["f0_std"] for s in sps], device=dev)
        ids = random.choice(train_sent)
        y, F0, delta = gen(ids, f)
        e = spk_emb(y)
        l_spk = (1.0 - (e * tgt).sum(-1)).mean()
        fm = F0 > 30
        if fm.any():
            cnt = fm.sum(1).clamp(min=1).float()
            pm = (F0 * fm).sum(1) / cnt; pstd = torch.sqrt((((F0 - pm[:, None]) ** 2) * fm).sum(1) / cnt + 1e-6)
            l_f0 = ((pm - f0m).abs() / 50 + (pstd - f0s).abs() / 30).mean()
        else:
            l_f0 = torch.zeros((), device=dev)
        loss = l_spk + args.f0_weight * l_f0 + args.reg_weight * (delta ** 2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mapper.parameters(), 5.0); opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            vals = {}
            for s in val_speakers:
                ec, wl, _ = eval_speaker(s); vals[s] = {"ecapa": ec, "wavlm": wl}
            score = np.mean([vals[s]["ecapa"] for s in val_speakers])
            hist.append({"step": step, "loss": round(float(loss.detach()), 4), "l_spk": round(float(l_spk.detach()), 4), "l_f0": round(float(l_f0.detach()), 4), "val": vals, "val_ecapa": round(float(score), 4)})
            print(f"step {step} loss {float(loss):.4f} spk {float(l_spk):.4f} f0 {float(l_f0):.4f} " + " ".join(f"{s}:{vals[s]['ecapa']:.3f}" for s in val_speakers), flush=True)
            if score > best["score"]:
                best = {"score": score, "step": step, "state": {k: v.detach().cpu() for k, v in mapper.state_dict().items()}}
                torch.save({"mapper": best["state"], "step": step, "base_feat_mean": corpus.feature_mean, "base_feat_std": corpus.feature_std}, out / "mapper.pt")
    # final eval on all val + train speakers, save samples
    report = {"args": vars(args), "base_val": base_val, "history": hist, "best_step": best.get("step"), "eval": {}}
    if (out / "mapper.pt").exists():
        mapper.load_state_dict(torch.load(out / "mapper.pt", map_location=dev, weights_only=False)["mapper"])
    for s in val_speakers + train_speakers:
        ec, wl, ys = eval_speaker(s)
        report["eval"][s] = {"ecapa": ec, "wavlm": wl}
        d = out / s; d.mkdir(exist_ok=True)
        for i, y in enumerate(ys): sf.write(d / f"held_{i:03d}.wav", y, 24000)
        print(f"final {s}: ecapa {ec:.4f} wavlm {wl:.4f}", flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("done", flush=True)

if __name__ == "__main__":
    main()
