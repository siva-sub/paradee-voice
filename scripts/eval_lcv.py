#!/usr/bin/env python3
"""Benchmark continuous checkpoints on reader-disjoint LibriVox Character Voices.

Uses the prepared LCV corpus refs/anchors when available, else splits raw clips
(first 6 s reference; remaining ~8 s anchor). Generated audio uses the 20
held-out real-speaker probe sentences. Reports per-voice and macro ECAPA/WavLM
identity with real within-recording anchors, cross-voice floors, and subgroup
summaries (gender, delivery, age).
"""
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
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--selection", default="/data/runs/lcv/selection.json")
    ap.add_argument("--corpus", default="/data/corpus/lcv_real")
    ap.add_argument("--audio-dir", default="/data/runs/lcv/audio")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-targets", type=int, default=5)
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
    sel = json.load(open(args.selection)); key = {"val": "val", "test": "test", "train": "train"}[args.split]
    rows = sel["rows"][key]
    if args.limit: rows = rows[: args.limit]
    # materialise ref + anchor paths
    items = []
    corpus = Path(args.corpus)
    for r in rows:
        cid = r["id"]
        refp = corpus / "refs" / cid / "ref_0.wav"
        ancp = corpus / "refs" / cid / "anchor.wav"
        rawp = Path(args.audio_dir) / f"{cid}.wav"
        if not refp.exists() or not ancp.exists():
            if not rawp.exists(): continue
            x, sr = sf.read(rawp, dtype="float32")
            if sr != 24000: x = librosa.resample(x, orig_sr=sr, target_sr=24000)
            d = out / "_refs" / cid; d.mkdir(parents=True, exist_ok=True)
            refp = d / "ref_0.wav"; ancp = d / "anchor.wav"
            sf.write(refp, x[: int(6.0 * 24000)], 24000, subtype="PCM_16")
            a0 = int(6.0 * 24000); a1 = min(len(x), a0 + int(8.0 * 24000))
            sf.write(ancp, x[a0:a1], 24000, subtype="PCM_16")
        items.append((cid, r, str(refp), str(ancp)))
    print("voices", len(items), "targets", len(held), flush=True)
    ecapa = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")
    wavlm = em.WavlmXVectorEncoder(device="cuda")
    ref_emb = {"ecapa": [], "wavlm": []}; anc_emb = {"ecapa": [], "wavlm": []}
    ref_paths = [it[2] for it in items]; anc_paths = [it[3] for it in items]
    for ename, encoder in [("ecapa", ecapa), ("wavlm", wavlm)]:
        e = encoder.embed_files(ref_paths); ref_emb[ename] = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        a = encoder.embed_files(anc_paths); anc_emb[ename] = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    report = {"args": vars(args), "voices": [it[0] for it in items], "per_voice": {}, "groups": {}}
    for idx, (cid, r, refp, ancp) in enumerate(items):
        f = feat(refp)[None]
        with torch.no_grad():
            ft = torch.tensor(f, device=dev, dtype=torch.float32)
            st, _ = ta(ft); _, sd_ = da(ft)
            d = out / cid; d.mkdir(exist_ok=True)
            ps = []
            for i, t in enumerate(held):
                torch.manual_seed(1234 + i)
                y = synth_with_styles(ts, vd, t["ids"], st, sd_)
                p = d / f"held_{i:03d}.wav"; sf.write(p, y, 24000); ps.append(str(p))
        row = {"reader": r.get("reader"), "gender": r.get("gender"), "age": r.get("age"), "delivery": r.get("delivery"),
               "pitch_hz": r.get("pitch_hz"), "character": r.get("character")}
        for ename, encoder in [("ecapa", ecapa), ("wavlm", wavlm)]:
            g = encoder.embed_files(ps); g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)
            same = g @ ref_emb[ename][idx]
            others = np.delete(np.arange(len(items)), idx)
            gen_diff = float(np.mean(g @ ref_emb[ename][others].T))
            anc_same = float(anc_emb[ename][idx] @ ref_emb[ename][idx])
            real_diff = float(np.mean(anc_emb[ename][others] @ ref_emb[ename][idx]))
            norm = (float(np.mean(same)) - real_diff) / max(1e-9, anc_same - real_diff)
            row[ename] = {"gen_same": float(np.mean(same)), "gen_diff": gen_diff, "anchor_same": anc_same,
                          "real_diff": real_diff, "normalized": float(norm)}
        report["per_voice"][cid] = row
        print(f"{cid} {r.get('gender')}/{r.get('delivery')} ECAPA same={row['ecapa']['gen_same']:.3f} anchor={row['ecapa']['anchor_same']:.3f} norm={row['ecapa']['normalized']:.3f} WavLM norm={row['wavlm']['normalized']:.3f}", flush=True)
        if (idx + 1) % 10 == 0:
            (out / "report.json").write_text(json.dumps(report, indent=2))
    # macro + subgroups
    def agg(ids, ename, key):
        return float(np.mean([report["per_voice"][i][ename][key] for i in ids])) if ids else float("nan")
    ids = [it[0] for it in items]
    report["macro"] = {}
    for ename in ["ecapa", "wavlm"]:
        report["macro"][ename] = {k: agg(ids, ename, k) for k in ["gen_same", "gen_diff", "anchor_same", "real_diff", "normalized"]}
    for field in ["gender", "delivery", "age"]:
        vals = {}
        for v in sorted({str(report["per_voice"][i][field]) for i in ids}):
            sub = [i for i in ids if str(report["per_voice"][i][field]) == v]
            vals[v] = {"n": len(sub), **{ename: {k: agg(sub, ename, k) for k in ["gen_same", "normalized", "anchor_same"]} for ename in ["ecapa", "wavlm"]}}
        report["groups"][field] = vals
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("MACRO", json.dumps(report["macro"], indent=1), flush=True)
    print("GROUPS", json.dumps(report["groups"], indent=1), flush=True)

if __name__ == "__main__":
    main()
