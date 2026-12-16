#!/usr/bin/env python3
"""Zero-shot retrieval baseline + trained mapper evaluation on real speakers and the user's voice."""
from __future__ import annotations
import json, sys, argparse
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/runs/real_retrieval_eval")
    ap.add_argument("--mapper-ckpt", default="/data/runs/real_mapper2/mapper.pt")
    args = ap.parse_args()
    from paradee_voice import eval_metrics as em
    from paradee_voice.models import (load_upstream_paradee, StyleAdapter, build_alignment,
                                      decode_with_style, text_forward_with_style)
    from paradee_voice.probe_utils import ensure_paradee_assets
    from paradee_voice.data import PilotCorpus
    from paradee_voice.speaker_features import extract_descriptors, combine_features
    from paradee_voice.mel import logmel16k
    import onnxruntime as ort, librosa
    from train_real_mapper import ResidualStyleMapper
    dev = torch.device("cuda")
    OUT = Path(args.out)
    assets = ensure_paradee_assets()
    ts, vd, _ = load_upstream_paradee(assets, device="cpu"); ts = ts.to(dev).eval(); vd = vd.to(dev).eval()
    ck = torch.load("/data/runs/continuous_rich_corrected/last.pt", map_location=dev, weights_only=False); ts.load_state_dict(ck["model"])
    ta = StyleAdapter(290, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"]); ta.eval()
    ck2 = torch.load("/data/runs/continuous_spk_vhead/last.pt", map_location=dev, weights_only=False); vd.load_state_dict(ck2["model"])
    da = StyleAdapter(290, text_dim=0, dec_dim=16, hidden=256).to(dev); da.load_state_dict(ck2["adapter"]); da.eval()
    corpus = PilotCorpus("/data/corpus/kokoro28", feature_kind="rich")
    vocab = json.load(open(Path(assets) / "config.json"))["vocab"]
    held = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")]
    for r in held: r["ids"] = [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]
    eval_s = held[0:4]
    enc_sess = ort.InferenceSession("/data/models/encoder/encoder_int8.onnx", providers=["CPUExecutionProvider"])
    def feat_for(path):
        x, sr = sf.read(path, dtype="float32")
        x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
        mel = logmel16k(x16.astype(np.float32))
        e = enc_sess.run(None, {"mel": mel[None].astype(np.float32)})[0][0]
        d = extract_descriptors(x, sr)
        return combine_features(e, d).astype(np.float32)
    # Synthetic train bank: mean compact feature per train voice
    cache = Path("/data/runs/real_retrieval_eval/bank.npz")
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        z = np.load(cache, allow_pickle=True); bank_feats = z["feats"]; bank_voices = list(z["voices"])
    else:
        bank_voices = train_voices = corpus.splits["train"]
        bank_feats = []
        for v in train_voices:
            fs = [feat_for(str(corpus.ref_wav(v, j))) for j in range(len(corpus.ref_feats["voices"][v]))]
            bank_feats.append(np.mean(fs, axis=0))
            print("bank", v, flush=True)
        bank_feats = np.stack(bank_feats)
        np.savez(cache, feats=bank_feats, voices=np.array(bank_voices))
    # real refs
    refs = {}
    for s in ["3752", "2803", "2086", "2035", "5895", "1988"]:
        refs[s] = f"/data/runs/real_speaker_probe/data/refs/{s}/ref_main.wav"
    refs["siva"] = "/data/runs/private_voice/ref_main.wav"
    real_feats = {s: feat_for(p) for s, p in refs.items()}
    # normalization (synthetic train stats from corpus)
    mu = corpus.feature_mean.numpy(); sd = corpus.feature_std.numpy()
    def sim(a, b, metric):
        if metric == "ecapa": return float((a[:192] / (np.linalg.norm(a[:192]) + 1e-9)) @ (b[:192] / (np.linalg.norm(b[:192]) + 1e-9)))
        if metric == "full": 
            aa = (a - mu) / sd; bb = (b - mu) / sd
            return float((aa @ bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-9))
        if metric == "desc":
            aa = (a[192:] - mu[192:]) / sd[192:]; bb = (b[192:] - mu[192:]) / sd[192:]
            return float((aa @ bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-9))
        raise ValueError(metric)
    mapper = ResidualStyleMapper(290, dropout=0.2).to(dev); mapper.delta_bound = 1.0
    if Path(args.mapper_ckpt).exists():
        mapper.load_state_dict(torch.load(args.mapper_ckpt, map_location=dev, weights_only=False)["mapper"])
        print("loaded mapper", args.mapper_ckpt, flush=True)
    mapper.eval()
    def gen_styles(ids, st, sd):
        ids_b = torch.as_tensor(ids, dtype=torch.long, device=dev)[None]; L = torch.tensor([ids_b.shape[1]], device=dev)
        with torch.no_grad():
            dur, _, _, asr_tok, d = text_forward_with_style(ts, ids_b, L, st)
            pred_dur = torch.round(dur).clamp(min=1).long()[0]
            aln = build_alignment(pred_dur)[None]
            en = d.transpose(-1, -2) @ aln
            F0, N = ts.predictor.F0Ntrain(en, st)
            asr = asr_tok @ aln
            return decode_with_style(vd, asr, F0, N, sd)[0].cpu().numpy()
    ecapa = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")
    wavlm = em.WavlmXVectorEncoder(device="cuda")
    ref_emb = {}
    for s, p in refs.items():
        e = ecapa.embed_files([p])[0]; ref_emb[s] = e / (np.linalg.norm(e) + 1e-9)
    report = {"refs": refs, "retrieval": {}, "mapper": {}, "base": {}}
    for s in refs:
        f = torch.tensor(real_feats[s][None], device=dev, dtype=torch.float32)
        with torch.no_grad():
            bt, _ = ta(f); _, bd = da(f)
            # base
            ys = [gen_styles(r["ids"], bt, bd) for r in eval_s]
            # mapper
            delta = mapper(f); mt = bt + delta[:, :32]; md = bd + delta[:, 32:]
            ys_m = [gen_styles(r["ids"], mt, md) for r in eval_s]
        d = OUT / s; d.mkdir(parents=True, exist_ok=True)
        for i, y in enumerate(ys): sf.write(d / f"base_{i}.wav", y, 24000)
        for i, y in enumerate(ys_m): sf.write(d / f"mapper_{i}.wav", y, 24000)
        def ev(ys):
            ps = []
            for i, y in enumerate(ys):
                p = d / f"_tmp_{i}.wav"; sf.write(p, y, 24000); ps.append(str(p))
            e = ecapa.embed_files(ps); e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
            ec = float(np.mean([x @ ref_emb[s] for x in e]))
            w = wavlm.embed_files(ps); w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-9)
            w0 = wavlm.embed_files([refs[s]])[0]; w0 = w0 / (np.linalg.norm(w0) + 1e-9)
            wl = float(np.mean([x @ w0 for x in w]))
            return ec, wl
        report["base"][s] = dict(zip(("ecapa", "wavlm"), ev(ys)))
        report["mapper"][s] = dict(zip(("ecapa", "wavlm"), ev(ys_m)))
        for metric in ["ecapa", "full", "desc"]:
            sims = np.array([sim(real_feats[s], b, metric) for b in bank_feats])
            order = np.argsort(-sims)
            for k in [1, 3, 5]:
                idx = order[:k]; wts = np.exp(sims[idx] / 0.1); wts /= wts.sum()
                rf = np.sum(bank_feats[idx] * wts[:, None], axis=0)
                ft = torch.tensor(rf[None], device=dev, dtype=torch.float32)
                with torch.no_grad():
                    st, _ = ta(ft); _, sd_ = da(ft)
                    ys_r = [gen_styles(r["ids"], st, sd_) for r in eval_s]
                ec, wl = ev(ys_r)
                report["retrieval"][f"{s}|{metric}|k{k}"] = {"ecapa": ec, "wavlm": wl, "voices": [bank_voices[i] for i in idx]}
        print(s, "base", report["base"][s], "mapper", report["mapper"][s], flush=True)
        (OUT / "report.json").write_text(json.dumps(report, indent=2))
    # summaries
    for key in ["base", "mapper"]:
        print(key, "macro ecapa", float(np.mean([report[key][s]["ecapa"] for s in refs])), "wavlm", float(np.mean([report[key][s]["wavlm"] for s in refs])), flush=True)
    for metric in ["ecapa", "full", "desc"]:
        for k in [1, 3, 5]:
            vals = [report["retrieval"][f"{s}|{metric}|k{k}"]["ecapa"] for s in refs]
            print("retrieval", metric, k, "macro ecapa", float(np.mean(vals)), "user", round(vals[-1], 3), flush=True)

if __name__ == "__main__":
    main()
