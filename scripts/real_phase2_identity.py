import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/app/src")
from paradee_voice import eval_metrics as em
root = Path("/data/runs/real_speaker_probe")
gen_root = Path("/data/runs/real_speaker_probe_phase2/audio/real")
speakers = ["3752", "2803", "2086", "2035", "5895", "1988"]
out = {}
for enc_name in ["ecapa", "wavlm"]:
    enc = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa") if enc_name == "ecapa" else em.WavlmXVectorEncoder(device="cuda")
    refs = [root / "data/refs" / s / "ref_main.wav" for s in speakers]
    anchors = [sorted((root / "data/real_anchor" / s).glob("ua_*.wav"))[:20] for s in speakers]
    gen = [sorted((gen_root / s).glob("held_*.wav"))[:20] for s in speakers]
    Eref = enc.embed_files([str(p) for p in refs])
    Eanch = [enc.embed_files([str(p) for p in a]) for a in anchors]
    Egen = [enc.embed_files([str(p) for p in g]) for g in gen]
    def stats(E, Erefs):
        same, diff = [], []
        for i, emb in enumerate(E):
            same += [em.cosine(e, Erefs[i]) for e in emb]
            for j in range(len(speakers)):
                if j != i:
                    diff += [em.cosine(e, Erefs[j]) for e in emb]
        return np.array(same), np.array(diff)
    sa, da = stats(Eanch, Eref)
    sg, dg = stats(Egen, Eref)
    norm = (sg.mean() - dg.mean()) / max(1e-9, (sa.mean() - da.mean()))
    out[enc_name] = {
        "gen_same_per_clip": float(sg.mean()), "gen_diff_per_clip": float(dg.mean()),
        "anchor_same_per_clip": float(sa.mean()), "anchor_diff_per_clip": float(da.mean()),
        "normalized": float(norm),
        "gen_auc": float(em.roc_auc(sg, dg)), "gen_eer": float(em.eer(sg, dg)["eer"]),
        "gen_per_speaker_same": {s: float(np.mean(Egen[i] @ Eref[i])) for i, s in enumerate(speakers)},
        "n_gen": int(sg.size), "n_diff": int(dg.size),
    }
    print(enc_name, json.dumps({k:v for k,v in out[enc_name].items() if k != 'gen_per_speaker_same'}), flush=True)
Path("/data/runs/real_speaker_probe_phase2/identity_report.json").write_text(json.dumps(out, indent=2))
