#!/usr/bin/env python3
"""Test simple reference-domain corrections (RMS normalisation, descriptor clipping) on real speakers."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")
def main():
    from paradee_voice import eval_metrics as em
    from paradee_voice.models import (load_upstream_paradee, StyleAdapter, build_alignment,
                                      decode_with_style, text_forward_with_style)
    from paradee_voice.probe_utils import ensure_paradee_assets
    from paradee_voice.speaker_features import extract_descriptors, combine_features
    from paradee_voice.mel import logmel16k
    from paradee_voice.data import PilotCorpus
    import onnxruntime as ort, librosa
    dev = torch.device("cuda")
    assets = ensure_paradee_assets(); corpus = PilotCorpus("/data/corpus/kokoro28", feature_kind="rich")
    ts, vd, _ = load_upstream_paradee(assets, device="cpu"); ts = ts.to(dev).eval(); vd = vd.to(dev).eval()
    ck = torch.load("/data/runs/continuous_rich_corrected/last.pt", map_location=dev, weights_only=False); ts.load_state_dict(ck["model"])
    ta = StyleAdapter(290, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"]); ta.eval()
    ck2 = torch.load("/data/runs/continuous_spk_vhead/last.pt", map_location=dev, weights_only=False); vd.load_state_dict(ck2["model"])
    da = StyleAdapter(290, text_dim=0, dec_dim=16, hidden=256).to(dev); da.load_state_dict(ck2["adapter"]); da.eval()
    vocab = json.load(open(Path(assets) / "config.json"))["vocab"]
    held = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")]
    for r in held: r["ids"] = [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]
    eval_s = held[0:4]
    enc = ort.InferenceSession("/data/models/encoder/encoder_int8.onnx", providers=["CPUExecutionProvider"])
    mu = corpus.feature_mean.numpy(); sd = corpus.feature_std.numpy()
    def feat_for(x, sr, normalize=False, clip=None):
        y = x.astype(np.float32).copy()
        if normalize:
            rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9); y *= (0.06 / rms)
            p = float(np.max(np.abs(y)));  y *= min(1.0, 0.98 / max(p, 1e-9))
        x16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        mel = logmel16k(x16.astype(np.float32)); e = enc.run(None, {"mel": mel[None].astype(np.float32)})[0][0]
        d = extract_descriptors(y, sr)
        if clip is not None:
            z = (d - mu[192:]) / sd[192:]; z = np.clip(z, -clip, clip); d = z * sd[192:] + mu[192:]
        return combine_features(e, d)
    refs = {s: f"/data/runs/real_speaker_probe/data/refs/{s}/ref_main.wav" for s in ["3752", "2803", "2086", "2035", "5895", "1988"]}
    refs["siva"] = "/data/runs/private_voice/ref_main.wav"
    raw = {}
    for s, p in refs.items():
        x, sr = sf.read(p, dtype="float32"); raw[s] = (x, sr)
    variants = {
        "raw": lambda x, sr: feat_for(x, sr, False, None),
        "norm": lambda x, sr: feat_for(x, sr, True, None),
        "clip2": lambda x, sr: feat_for(x, sr, False, 2.0),
        "norm_clip": lambda x, sr: feat_for(x, sr, True, 2.0),
        "clip3": lambda x, sr: feat_for(x, sr, False, 3.0),
    }
    ecapa = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")
    wavlm = em.WavlmXVectorEncoder(device="cuda")
    ref_emb = {}
    for s, p in refs.items():
        e = ecapa.embed_files([p])[0]; ref_emb[s] = e / (np.linalg.norm(e) + 1e-9)
    def gen(ids, st, sd_):
        ids_b = torch.as_tensor(ids, dtype=torch.long, device=dev)[None]; L = torch.tensor([ids_b.shape[1]], device=dev)
        with torch.no_grad():
            dur, _, _, asr_tok, d = text_forward_with_style(ts, ids_b, L, st)
            pred_dur = torch.round(dur).clamp(min=1).long()[0]; aln = build_alignment(pred_dur)[None]
            en = d.transpose(-1, -2) @ aln; F0, N = ts.predictor.F0Ntrain(en, st); asr = asr_tok @ aln
            return decode_with_style(vd, asr, F0, N, sd_)[0].cpu().numpy()
    out = Path("/data/runs/real_feature_variants"); out.mkdir(parents=True, exist_ok=True)
    report = {}
    for vname, fn in variants.items():
        report[vname] = {}
        for s, (x, sr) in raw.items():
            f = torch.tensor(fn(x, sr)[None], device=dev, dtype=torch.float32)
            with torch.no_grad():
                st, _ = ta(f); _, sd_ = da(f)
                ys = [gen(r["ids"], st, sd_) for r in eval_s]
            d = out / vname / s; d.mkdir(parents=True, exist_ok=True)
            ps = []
            for i, y in enumerate(ys): p = d / f"held_{i:03d}.wav"; sf.write(p, y, 24000); ps.append(str(p))
            e = ecapa.embed_files(ps); e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
            ec = float(np.mean([a @ ref_emb[s] for a in e]))
            w = wavlm.embed_files(ps); w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-9)
            w0 = wavlm.embed_files([refs[s]])[0]; w0 = w0 / (np.linalg.norm(w0) + 1e-9)
            wl = float(np.mean([a @ w0 for a in w]))
            report[vname][s] = {"ecapa": ec, "wavlm": wl}
        macro = float(np.mean([report[vname][s]["ecapa"] for s in refs]))
        user = report[vname]["siva"]["ecapa"]
        print(vname, "macro", round(macro, 4), "user", round(user, 4), {s: round(report[vname][s]["ecapa"], 3) for s in refs}, flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
if __name__ == "__main__":
    main()
