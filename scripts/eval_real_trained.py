#!/usr/bin/env python3
"""Evaluate real-trained continuous checkpoints on real speakers + the user's voice (compact features)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-ckpt", required=True)
    ap.add_argument("--vhead-ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speakers", default="3752,2803,2086,2035,5895,1988,251,6345,siva")
    ap.add_argument("--n-targets", type=int, default=20)
    ap.add_argument("--tag", default="real")
    args = ap.parse_args()
    from paradee_voice import eval_metrics as em
    from paradee_voice.models import load_upstream_paradee, StyleAdapter, synth_with_styles
    from paradee_voice.probe_utils import ensure_paradee_assets
    from paradee_voice.speaker_features import extract_descriptors, combine_features
    from paradee_voice.mel import logmel16k
    import onnxruntime as ort, librosa
    dev = torch.device("cuda")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    assets = ensure_paradee_assets()
    ts, vd, _ = load_upstream_paradee(assets, device="cpu"); ts = ts.to(dev).eval(); vd = vd.to(dev).eval()
    ck = torch.load(args.text_ckpt, map_location=dev, weights_only=False); ts.load_state_dict(ck["model"])
    ta = StyleAdapter(290, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"]); ta.eval()
    ck2 = torch.load(args.vhead_ckpt, map_location=dev, weights_only=False); vd.load_state_dict(ck2["model"])
    da = StyleAdapter(290, text_dim=0, dec_dim=16, hidden=256).to(dev); da.load_state_dict(ck2["adapter"]); da.eval()
    vocab = json.load(open(Path(assets) / "config.json"))["vocab"]
    held = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")][: args.n_targets]
    for r in held: r["ids"] = [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]
    enc = ort.InferenceSession("/data/models/encoder/encoder_int8.onnx", providers=["CPUExecutionProvider"])
    def feat(path):
        x, sr = sf.read(path, dtype="float32")
        x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
        mel = logmel16k(x16.astype(np.float32)); e = enc.run(None, {"mel": mel[None].astype(np.float32)})[0][0]
        d = extract_descriptors(x, sr)
        return combine_features(e, d).astype(np.float32)
    def paths_for(s):
        if s == "siva":
            refs = ["/data/runs/private_voice/ref_main.wav", "/data/runs/private_voice/ref_alt.wav"]
            ref = refs[0]
            anchors = sorted(Path("/data/runs/private_voice/anchors").glob("seg_*.wav"))
        elif s in ("251", "6345"):
            refs = [f"/data/runs/real_extra/{s}/ref_main.wav", f"/data/runs/real_extra/{s}/ref_short.wav"]
            ref = refs[0]
            anchors = sorted(Path(f"/data/runs/real_extra/{s}").glob("clip_*.wav"))
        else:
            refs = [f"/data/runs/real_speaker_probe/data/refs/{s}/ref_main.wav"]
            if Path(f"/data/runs/real_speaker_probe/data/refs/{s}/ref_short.wav").exists():
                refs.append(f"/data/runs/real_speaker_probe/data/refs/{s}/ref_short.wav")
            ref = refs[0]
            anchors = sorted(Path(f"/data/runs/real_speaker_probe/data/real_anchor/{s}").glob("ua_*.wav"))
        return ref, refs, anchors
    speakers = args.speakers.split(",")
    ecapa = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")
    wavlm = em.WavlmXVectorEncoder(device="cuda")
    ref_emb = {}; anchor_emb = {}; anchor_same = {}
    for s in speakers:
        ref, refs_list, anchors = paths_for(s)
        e = ecapa.embed_files([ref])[0]; ref_emb[(s, "ecapa")] = e / (np.linalg.norm(e) + 1e-9)
        w = wavlm.embed_files([ref])[0]; ref_emb[(s, "wavlm")] = w / (np.linalg.norm(w) + 1e-9)
        ea = ecapa.embed_files([str(p) for p in anchors]); ea = ea / (np.linalg.norm(ea, axis=1, keepdims=True) + 1e-9)
        wa = wavlm.embed_files([str(p) for p in anchors]); wa = wa / (np.linalg.norm(wa, axis=1, keepdims=True) + 1e-9)
        anchor_emb[s] = {"ecapa": ea, "wavlm": wa}
        anchor_same[s] = {"ecapa": float(np.mean([a @ ref_emb[(s, "ecapa")] for a in ea])),
                          "wavlm": float(np.mean([a @ ref_emb[(s, "wavlm")] for a in wa]))}
    report = {"args": vars(args), "speakers": speakers, "anchor_same": anchor_same, "per_speaker": {}}
    for s in speakers:
        ref, refs_list, _ = paths_for(s)
        fs = [feat(p) for p in refs_list]
        E = np.stack([x[:192] for x in fs]).mean(0); E = E / (np.linalg.norm(E) + 1e-9)
        D = np.stack([x[192:] for x in fs]).mean(0)
        f = torch.tensor(np.concatenate([E, D])[None], device=dev, dtype=torch.float32)
        with torch.no_grad():
            st, _ = ta(f); _, sd_ = da(f)
            d = out / s; d.mkdir(exist_ok=True)
            ps = []
            for i, r in enumerate(held):
                torch.manual_seed(1234 + i)
                y = synth_with_styles(ts, vd, r["ids"], st, sd_)
                p = d / f"held_{i:03d}.wav"; sf.write(p, y, 24000); ps.append(str(p))
        row = {"n": len(ps)}
        for ename, encoder in [("ecapa", ecapa), ("wavlm", wavlm)]:
            e = encoder.embed_files(ps); e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
            same = [float(a @ ref_emb[(s, ename)]) for a in e]
            diff = [float(a @ ref_emb[(o, ename)]) for a in e for o in speakers if o != s]
            real_diff = float(np.mean([anchor_emb[o][ename][k] @ ref_emb[(s, ename)] for o in speakers if o != s for k in range(len(anchor_emb[o][ename]))]))
            norm = (float(np.mean(same)) - real_diff) / max(1e-9, anchor_same[s][ename] - real_diff)
            row[ename] = {"gen_same_per_clip": float(np.mean(same)), "gen_diff_floor": float(np.mean(diff)), "real_diff_floor": real_diff,
                          "anchor_same": anchor_same[s][ename], "normalized": float(norm)}
        report["per_speaker"][s] = row
        print(s, {k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)} for k, v in row.items() if isinstance(v, dict)}, flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2))
    for ename in ["ecapa", "wavlm"]:
        vals = [report["per_speaker"][s][ename]["gen_same_per_clip"] for s in speakers]
        norms = [report["per_speaker"][s][ename]["normalized"] for s in speakers]
        print(ename, "macro gen_same", round(float(np.mean(vals)), 4), "normalized", round(float(np.mean(norms)), 4), flush=True)
    report["macro"] = {ename: {"gen_same": float(np.mean([report["per_speaker"][s][ename]["gen_same_per_clip"] for s in speakers])),
                               "normalized": float(np.mean([report["per_speaker"][s][ename]["normalized"] for s in speakers]))} for ename in ["ecapa", "wavlm"]}
    (out / "report.json").write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
