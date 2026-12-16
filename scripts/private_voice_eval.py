#!/usr/bin/env python3
"""Evaluate current bundles on the user's own consented voice recording."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/app/src")

def main():
    from paradee_voice import eval_metrics as em
    root = Path("/data/runs/private_voice")
    real = Path("/data/runs/real_speaker_probe/data/refs")
    speakers = ["3752", "2803", "2086", "2035", "5895", "1988"]
    anchor_paths = sorted((root / "anchors").glob("*.wav"))
    refs = {r: root / f"{r}.wav" for r in ["ref_main", "ref_alt"]}
    libri_refs = [real / s / "ref_main.wav" for s in speakers]
    report = {"note": "user's own voice; source private own-voice recording (path withheld, not included); 7.45 s reference (22.55-30.00 s) and 7.5 s alt (52.84-60.34 s); 15 same-speaker anchor segments; 6 LibriTTS-R refs for cross-voice floor", "encoders": {}}
    for name, enc in [("ecapa", em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")), ("wavlm", em.WavlmXVectorEncoder(device="cuda"))]:
        def norm(E):
            E = np.asarray(E, dtype=np.float32); return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        Eref = {k: norm(enc.embed_files([str(p)]))[0] for k, p in refs.items()}
        Eanch = norm(enc.embed_files([str(p) for p in anchor_paths]))
        Elib = norm(enc.embed_files([str(p) for p in libri_refs]))
        anchor_same = {}
        for k, er in Eref.items():
            anchor_same[k] = float(np.mean([em.cosine(e, er) for e in Eanch]))
            lib = float(np.mean([em.cosine(e, er) for e in Elib]))
            anchor_same[k + "_libri_cross"] = lib
        cond = {}
        for tag in ["p1", "p2"]:
            for r in ["ref_main", "ref_alt"]:
                d = root / f"audio_{tag}_{r}"
                ps = sorted(d.glob("held_*.wav"))
                E = norm(enc.embed_files([str(p) for p in ps]))
                same = [em.cosine(e, Eref[r]) for e in E]
                cross = [em.cosine(e, Eref[o]) for e in E for o in ["ref_alt" if r == "ref_main" else "ref_main"]]
                lib = [em.cosine(e, el) for e in E for el in Elib]
                cond[f"{tag}_{r}"] = {
                    "n": len(ps), "gen_vs_ref_per_clip": round(float(np.mean(same)), 4),
                    "gen_vs_ref_std": round(float(np.std(same)), 4),
                    "gen_vs_alt_ref": round(float(np.mean(cross)), 4),
                    "gen_vs_libri_cross": round(float(np.mean(lib)), 4),
                    "normalized_anchor": round(float((np.mean(same) - anchor_same[r + "_libri_cross"]) / max(1e-9, anchor_same[r] - anchor_same[r + "_libri_cross"])), 4),
                    "per_sentence": [round(float(s), 4) for s in same],
                }
        report["encoders"][name] = {"anchor_same": {k: round(v, 4) for k, v in anchor_same.items()}, "conditions": cond}
        print(name, json.dumps({k: v["anchor_same"] for k, v in report["encoders"].items() if k == name}), flush=True)
        for k, v in cond.items():
            print(name, k, {kk: v[kk] for kk in ["gen_vs_ref_per_clip", "gen_vs_alt_ref", "gen_vs_libri_cross", "normalized_anchor"]}, flush=True)
    Path("/data/runs/private_voice/report.json").write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
