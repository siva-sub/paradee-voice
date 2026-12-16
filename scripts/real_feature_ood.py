#!/usr/bin/env python3
"""Feature-domain shift: real reference features vs the synthetic Kokoro training distribution."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "/app/src")
def main():
    from paradee_voice import eval_metrics as em
    from paradee_voice.speaker_features import extract_descriptors, combine_features, DESCRIPTOR_NAMES
    from paradee_voice.data import PilotCorpus
    corpus = PilotCorpus("/data/corpus/kokoro28", feature_kind="rich")
    # synthetic train features (all refs of train speakers)
    S = [torch_cat for torch_cat in []]
    import torch
    syn = []
    for v in corpus.splits["train"]:
        for r in corpus.ref_feats["voices"][v]:
            syn.append(corpus.descriptors[v][r["ref_idx"]]["rich"])
    syn = torch.stack(syn).numpy()
    mu = syn.mean(0); sd = syn.std(0) + 1e-6
    # synthetic ECAPA voice centroids
    cent = {}
    for v in corpus.splits["train"]:
        refs = corpus.ref_feats["voices"][v]
        e = np.stack([r["ecapa"] for r in refs]).mean(0); cent[v] = e / (np.linalg.norm(e) + 1e-9)
    ecapa = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")
    out = {"synthetic": {"n_refs": int(len(syn)), "feature_norm_mean": float(np.linalg.norm(syn, axis=1).mean()),
                         "descriptor_std_mean": float(sd[192:].mean())}, "real": {}}
    refs = [("3752", "/data/runs/real_speaker_probe/data/refs/3752/ref_main.wav"),
            ("2803", "/data/runs/real_speaker_probe/data/refs/2803/ref_main.wav"),
            ("2086", "/data/runs/real_speaker_probe/data/refs/2086/ref_main.wav"),
            ("2035", "/data/runs/real_speaker_probe/data/refs/2035/ref_main.wav"),
            ("5895", "/data/runs/real_speaker_probe/data/refs/5895/ref_main.wav"),
            ("1988", "/data/runs/real_speaker_probe/data/refs/1988/ref_main.wav"),
            ("siva", "/data/runs/private_voice/ref_main.wav")]
    for s, p in refs:
        x, sr = sf.read(p, dtype="float32")
        e = ecapa.embed_files([p])[0]; e = np.asarray(e, np.float32); e = e / (np.linalg.norm(e) + 1e-9)
        desc = extract_descriptors(x, sr)
        f = combine_features(e, desc)
        z = (f - mu) / sd
        nearest = max(cent, key=lambda v: float(cent[v] @ e))
        out["real"][s] = {
            "nearest_synth_voice": nearest, "nearest_synth_cos": round(float(cent[nearest] @ e), 4),
            "ecapa_z_norm": round(float(np.linalg.norm(z[:192])), 2),
            "descriptor_z_abs_mean": round(float(np.abs(z[192:]).mean()), 2),
            "descriptor_z_abs_max": round(float(np.abs(z[192:]).max()), 2),
            "descriptor_z_range": [round(float(z[192:].min()), 2), round(float(z[192:].max()), 2)],
            "top_ood_dims": [{"name": DESCRIPTOR_NAMES[i], "z": round(float(z[192+i]), 2)} for i in np.argsort(-np.abs(z[192:]))[:8]],
            "f0_mean": round(float(desc[0]), 1),
        }
    Path("/data/runs/real_feature_ood.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:4000])
if __name__ == "__main__":
    main()
