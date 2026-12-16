#!/usr/bin/env python3
"""Diagnostic: real speakers through the *teacher ECAPA+descriptor* conditioning path.

The runtime uses the compact log-mel encoder + descriptors. This probe replaces
the compact encoder with the actual SpeechBrain ECAPA embedding (the encoder
used to build synthetic training features) and runs the PyTorch continuous
model. If identity on real speakers improves, the domain gap is mostly in the
compact encoder; if it stays near the cross-voice floor, the conditioning/core
domain gap dominates.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, "/app/src")

def main():
    root = Path("/data/runs/real_speaker_probe")
    out = Path("/data/runs/real_feature_probe"); out.mkdir(parents=True, exist_ok=True)
    from paradee_voice import eval_metrics as em
    from paradee_voice.speaker_features import extract_descriptors, combine_features
    from paradee_voice.models import load_upstream_paradee, StyleAdapter, synth_with_styles
    from paradee_voice.probe_utils import ensure_paradee_assets
    dev = torch.device("cuda")
    speakers = ["3752", "2803", "2086", "2035", "5895", "1988"]
    held = [json.loads(l) for l in open(root / "data/heldout_targets.jsonl")]
    assets = ensure_paradee_assets()
    vocab = json.load(open(Path(assets) / "config.json"))["vocab"]
    for r in held:
        r["ids"] = [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]
    ts, vd, _ = load_upstream_paradee(assets, device="cpu"); ts = ts.to(dev).eval(); vd = vd.to(dev).eval()
    ck = torch.load("/data/runs/continuous_rich_corrected/last.pt", map_location=dev, weights_only=False)
    ts.load_state_dict(ck["model"])
    ta = StyleAdapter(290, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"]); ta.eval()
    ck2 = torch.load("/data/runs/continuous_spk_vhead/last.pt", map_location=dev, weights_only=False)
    vd.load_state_dict(ck2["model"])
    da = StyleAdapter(290, text_dim=0, dec_dim=16, hidden=256).to(dev); da.load_state_dict(ck2["adapter"]); da.eval()
    # ECAPA + descriptors for each real reference
    ecapa = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")
    features = {}; ref_embs = {}
    for s in speakers:
        refp = root / "data/refs" / s / "ref_main.wav"
        x, sr = sf.read(refp, dtype="float32")
        e = ecapa.embed_files([str(refp)])[0]
        e = (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)
        d = extract_descriptors(x, sr)
        features[s] = torch.from_numpy(combine_features(e, d)).float()
        ref_embs[s] = e
        print(f"{s}: desc {d.shape} ecapa_norm {np.linalg.norm(e):.2f} f0 {d[0]:.1f}", flush=True)
    # synthesize 20 heldout sentences per speaker
    wavs = {}
    for s in speakers:
        sdir = out / "audio" / s; sdir.mkdir(parents=True, exist_ok=True)
        f = features[s][None].to(dev)
        with torch.no_grad():
            s_text, _ = ta(f); _, s_dec = da(f)
            wavs[s] = []
            for r in held:
                torch.manual_seed(1234)
                y = synth_with_styles(ts, vd, r["ids"], s_text, s_dec)
                sf.write(sdir / f"{r['target_id']}.wav", y, 24000)
                wavs[s].append((sdir / f"{r['target_id']}.wav", y))
        print(f"{s}: synthesized {len(wavs[s])}", flush=True)
    # evaluate with ECAPA + WavLM (same trial protocol as real probe)
    encs = {"ecapa": ecapa, "wavlm": em.WavlmXVectorEncoder(device="cuda")}
    report = {"protocol": "real speaker reference -> teacher ECAPA+98 descriptors (290-d) -> Phase-2 continuous PyTorch model; 20 heldout sentences; single ref", "speakers": speakers}
    for name, enc in encs.items():
        Eref = {}
        for s in speakers:
            e = enc.embed_files([str(root / "data/refs" / s / "ref_main.wav")])[0]
            Eref[s] = e / (np.linalg.norm(e) + 1e-9)
        same = []; diff = []
        per = {}
        for s in speakers:
            ps = [p for p, _ in wavs[s]]
            Es = enc.embed_files([str(p) for p in ps]); Es = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-9)
            ss = [em.cosine(e, Eref[s]) for e in Es]
            ds = [em.cosine(e, Eref[w]) for e in Es for w in speakers if w != s]
            same += ss; diff += ds; per[s] = round(float(np.mean(ss)), 4)
        same = np.array(same); diff = np.array(diff)
        report[name] = {"gen_same_per_clip": round(float(same.mean()), 4), "gen_diff_per_clip": round(float(diff.mean()), 4),
                        "per_speaker": per, "auc": round(float(em.roc_auc(same, diff)), 4), "eer": round(float(em.eer(same, diff)["eer"]), 4)}
        print(name, json.dumps(report[name]), flush=True)
    # anchors from real probe report for normalized comparison if available
    (out / "report.json").write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
