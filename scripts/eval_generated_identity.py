#!/usr/bin/env python3
"""Identity evaluation for externally generated audio on the LCV and real-probe harnesses.

Works on any generator that writes:
  <lcv-dir>/<voice>/held_XXX.wav   (first N LCV test voices, 5 heldout sentences)
  <real-dir>/<speaker>/held_XXX.wav (9 probe speakers, 20 heldout sentences)
Uses the same ECAPA/WavLM anchors and normalization as eval_lcv.py / eval_real_trained.py.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcv-dir", default="")
    ap.add_argument("--real-dir", default="")
    ap.add_argument("--real-speakers", default="3752,2803,2086,2035,5895,1988,251,6345,siva")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lcv-limit", type=int, default=60)
    ap.add_argument("--n-targets", type=int, default=5)
    ap.add_argument("--real-targets", type=int, default=20)
    ap.add_argument("--selection", default="/data/runs/lcv/selection.json")
    ap.add_argument("--corpus", default="/data/corpus/lcv_real")
    args = ap.parse_args()
    from paradee_voice import eval_metrics as em
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ecapa = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa")
    wavlm = em.WavlmXVectorEncoder(device="cuda")
    report = {"args": vars(args)}
    def cos_bank(paths, encoder):
        e = encoder.embed_files([str(p) for p in paths]); return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    # ---------- LCV ----------
    if args.lcv_dir:
        sel = json.load(open(args.selection)); rows = sel["rows"]["test"][: args.lcv_limit]
        corpus = Path(args.corpus); gd = Path(args.lcv_dir)
        items = []
        for r in rows:
            cid = r["id"]; refp = corpus / "refs" / cid / "ref_0.wav"; ancp = corpus / "refs" / cid / "anchor.wav"
            ps = [gd / cid / f"held_{i:03d}.wav" for i in range(args.n_targets)]
            if not refp.exists() or not ancp.exists() or not all(p.exists() for p in ps):
                print("skip lcv", cid, refp.exists(), ancp.exists(), [p.exists() for p in ps], flush=True); continue
            items.append((cid, r, str(refp), str(ancp), [str(p) for p in ps]))
        print("LCV voices", len(items), flush=True)
        refE = {}; ancE = {}; per = {}
        for ename, encoder in [("ecapa", ecapa), ("wavlm", wavlm)]:
            refE[ename] = cos_bank([it[2] for it in items], encoder); ancE[ename] = cos_bank([it[3] for it in items], encoder)
        for idx, (cid, r, refp, ancp, ps) in enumerate(items):
            row = {"reader": r.get("reader"), "gender": r.get("gender"), "age": r.get("age"), "delivery": r.get("delivery")}
            for ename, encoder in [("ecapa", ecapa), ("wavlm", wavlm)]:
                g = cos_bank(ps, encoder); same = g @ refE[ename][idx]
                others = np.delete(np.arange(len(items)), idx)
                anc_same = float(ancE[ename][idx] @ refE[ename][idx])
                real_diff = float(np.mean(ancE[ename][others] @ refE[ename][idx]))
                norm = (float(np.mean(same)) - real_diff) / max(1e-9, anc_same - real_diff)
                row[ename] = {"gen_same": float(np.mean(same)), "gen_diff": float(np.mean(g @ refE[ename][others].T)),
                              "anchor_same": anc_same, "real_diff": real_diff, "normalized": float(norm)}
            per[cid] = row
            print(f"LCV {cid} ECAPA {row['ecapa']['gen_same']:.3f}/{row['ecapa']['normalized']:.3f} WavLM {row['wavlm']['gen_same']:.3f}/{row['wavlm']['normalized']:.3f}", flush=True)
        ids = list(per)
        macro = {ename: {k: float(np.mean([per[i][ename][k] for i in ids])) for k in ["gen_same", "gen_diff", "anchor_same", "real_diff", "normalized"]} for ename in ["ecapa", "wavlm"]}
        groups = {}
        for field in ["gender", "delivery", "age"]:
            groups[field] = {str(v): {"n": len(sub), **{e: {k: float(np.mean([per[i][e][k] for i in sub])) for k in ["gen_same", "normalized", "anchor_same"]} for e in ["ecapa", "wavlm"]}}
                             for v in sorted({str(per[i][field]) for i in ids}) for sub in [[i for i in ids if str(per[i][field]) == v]]}
        report["lcv"] = {"per_voice": per, "macro": macro, "groups": groups}
        print("LCV MACRO", json.dumps(macro, indent=1), flush=True)
    # ---------- real speakers + private voice ----------
    if args.real_dir:
        gd = Path(args.real_dir); speakers = args.real_speakers.split(",")
        from paradee_voice.models import load_upstream_paradee
        def paths_for(s):
            if s == "siva":
                refs = ["/data/runs/private_voice/ref_main.wav", "/data/runs/private_voice/ref_alt.wav"]
                ref = refs[0]; anchors = sorted(Path("/data/runs/private_voice/anchors").glob("seg_*.wav"))
            elif s in ("251", "6345"):
                refs = [f"/data/runs/real_extra/{s}/ref_main.wav", f"/data/runs/real_extra/{s}/ref_short.wav"]
                ref = refs[0]; anchors = sorted(Path(f"/data/runs/real_extra/{s}").glob("clip_*.wav"))
            else:
                refs = [f"/data/runs/real_speaker_probe/data/refs/{s}/ref_main.wav"]
                if Path(f"/data/runs/real_speaker_probe/data/refs/{s}/ref_short.wav").exists(): refs.append(f"/data/runs/real_speaker_probe/data/refs/{s}/ref_short.wav")
                ref = refs[0]; anchors = sorted(Path(f"/data/runs/real_speaker_probe/data/real_anchor/{s}").glob("ua_*.wav"))
            return ref, anchors
        items = []
        for s in speakers:
            ps = [gd / s / f"held_{i:03d}.wav" for i in range(args.real_targets)]
            if not all(p.exists() for p in ps):
                print("skip real", s, [p.exists() for p in ps].count(True)); continue
            ref, anchors = paths_for(s)
            items.append((s, ref, [str(a) for a in anchors], [str(p) for p in ps]))
        print("real speakers", [it[0] for it in items], flush=True)
        refE = {}; anchorE = {}; anchor_same = {}
        for ename, encoder in [("ecapa", ecapa), ("wavlm", wavlm)]:
            refE[ename] = {s: cos_bank([ref], encoder)[0] for s, ref, _, _ in items}
            for s, ref, anchors, _ in items:
                ea = cos_bank(anchors, encoder); anchorE[(s, ename)] = ea
                anchor_same[(s, ename)] = float(np.mean(ea @ refE[ename][s]))
        per = {}
        for s, ref, anchors, ps in items:
            row = {"n": len(ps)}
            for ename, encoder in [("ecapa", ecapa), ("wavlm", wavlm)]:
                g = cos_bank(ps, encoder); same = g @ refE[ename][s]
                others = [o for o, *_ in items if o != s]
                gen_diff = float(np.mean([v for o in others for v in (g @ refE[ename][o]).tolist()]))
                real_diff = float(np.mean([float(a @ refE[ename][s]) for o in others for a in anchorE[(o, ename)]]))
                norm = (float(np.mean(same)) - real_diff) / max(1e-9, anchor_same[(s, ename)] - real_diff)
                row[ename] = {"gen_same": float(np.mean(same)), "gen_diff": gen_diff, "anchor_same": anchor_same[(s, ename)], "real_diff": real_diff, "normalized": float(norm)}
            per[s] = row
            print(f"REAL {s} ECAPA {row['ecapa']['gen_same']:.3f}/{row['ecapa']['normalized']:.3f} anchor {row['ecapa']['anchor_same']:.3f} WavLM {row['wavlm']['gen_same']:.3f}/{row['wavlm']['normalized']:.3f}", flush=True)
        macro = {ename: {k: float(np.mean([per[s][ename][k] for s in per])) for k in ["gen_same", "gen_diff", "anchor_same", "real_diff", "normalized"]} for ename in ["ecapa", "wavlm"]}
        report["real"] = {"per_speaker": per, "macro": macro}
        print("REAL MACRO", json.dumps(macro, indent=1), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
