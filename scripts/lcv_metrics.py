#!/usr/bin/env python3
"""UTMOS/WER/F0/HNR metrics on LCV generated audio (shared heldout sentences)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="/data/runs/eval_lcv_base60")
    ap.add_argument("--speakers", default="")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--n-targets", type=int, default=5)
    ap.add_argument("--out", default="/data/runs/lcv_audio_metrics.json")
    args = ap.parse_args()
    from paradee_voice import eval_metrics as em
    held = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")][: args.n_targets]
    refs = [r["text"] for r in held]
    report = {}
    u22 = em.UTMOS22StrongScorer(device="cuda")
    u2 = em.UTMOSv2Scorer(device="cuda", cache_dir="/data/runs/baseline_eval/cache/utmosv2")
    fw = em.FasterWhisperScorer(model_size="large-v3", device="cuda", compute_type="float16", download_root="/data/runs/baseline_eval/cache/whisper")
    for root in args.dirs.split(","):
        rootp = Path(root); report[root] = {}
        speakers = args.speakers.split(",") if args.speakers else sorted([p.name for p in rootp.iterdir() if p.is_dir() and not p.name.startswith("_")])[: args.limit]
        for s in speakers:
            ps = [str(rootp / s / f"held_{i:03d}.wav") for i in range(args.n_targets)]
            ps = [p for p in ps if Path(p).exists()]
            if not ps: continue
            u22s = u22.score_files(ps); u2s = u2.score_files(ps, num_repetitions=1, batch_size=4, num_workers=4, seed=0)
            hy = fw.transcribe_files(ps)
            row = {"n": len(ps), "utmos22": float(np.mean(u22s)), "utmosv2": float(np.mean(u2s)), "wer": em.wer_cer(refs[:len(ps)], hy)}
            f0s, hnrs, durs = [], [], []
            for p in ps:
                x, sr = em.read_audio(p); fc = em.estimate_f0_curve(x); f0s.append(em.summarize_f0(fc)["f0_mean_hz"]); hnrs.append(em.hnr_diagnostic(x, f0_curve=fc)["hnr_2_4khz_db"]); durs.append(len(x) / 24000)
            row.update({"f0_mean": float(np.mean(f0s)), "hnr": float(np.mean(hnrs)), "duration_s": float(np.mean(durs))})
            report[root][s] = row
            print(root, s, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items() if k != "wer"}, "wer", round(row["wer"]["wer"] * 100, 2), flush=True)
        vals = list(report[root].values())
        if vals:
            macro = {"n_voices": len(vals), "utmos22": float(np.mean([v["utmos22"] for v in vals])), "utmosv2": float(np.mean([v["utmosv2"] for v in vals])),
                     "wer": float(np.mean([v["wer"]["wer"] for v in vals])), "cer": float(np.mean([v["wer"]["cer"] for v in vals])),
                     "f0_mean": float(np.mean([v["f0_mean"] for v in vals])), "hnr": float(np.mean([v["hnr"] for v in vals]))}
            report[root]["_macro"] = macro
            print(root, "MACRO", {k: round(v, 4) if isinstance(v, float) else v for k, v in macro.items()}, flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
