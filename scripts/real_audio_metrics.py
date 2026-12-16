import argparse, json, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "/app/src")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="/data/runs/eval_real_base,/data/runs/eval_real_v1")
    ap.add_argument("--speakers", default="2086,251,6345,siva")
    ap.add_argument("--out", default="/data/runs/real_audio_metrics.json")
    ap.add_argument("--asr", action="store_true")
    args = ap.parse_args()
    from paradee_voice import eval_metrics as em
    held = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")]
    refs = [r["text"] for r in held]
    speakers = args.speakers.split(",")
    report = {}
    u22 = em.UTMOS22StrongScorer(device="cuda")
    u2 = em.UTMOSv2Scorer(device="cuda", cache_dir="/data/runs/baseline_eval/cache/utmosv2")
    fw = em.FasterWhisperScorer(model_size="large-v3", device="cuda", compute_type="float16", download_root="/data/runs/baseline_eval/cache/whisper") if args.asr else None
    for root in args.dirs.split(","):
        rootp = Path(root); report[root] = {}
        for s in speakers:
            ps = [str(rootp / s / f"held_{i:03d}.wav") for i in range(len(held))]
            ps = [p for p in ps if Path(p).exists()]
            if not ps: continue
            u22s = u22.score_files(ps); u2s = u2.score_files(ps, num_repetitions=1, batch_size=4, num_workers=4, seed=0)
            row = {"n": len(ps), "utmos22": float(np.mean(u22s)), "utmosv2": float(np.mean(u2s))}
            if fw is not None:
                hy = fw.transcribe_files(ps); row["wer"] = em.wer_cer(refs[:len(ps)], hy)
            # acoustic HNR/F0/duration
            f0s, hnrs, durs = [], [], []
            for p in ps:
                x, sr = em.read_audio(p); fc = em.estimate_f0_curve(x); f0s.append(em.summarize_f0(fc)["f0_mean_hz"]); hnrs.append(em.hnr_diagnostic(x, f0_curve=fc)["hnr_2_4khz_db"]); durs.append(len(x) / 24000)
            row.update({"f0_mean": float(np.mean(f0s)), "hnr": float(np.mean(hnrs)), "duration_s": float(np.mean(durs))})
            report[root][s] = row
            print(root, s, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items() if k != "wer"}, "wer", round(row.get("wer", {}).get("wer", 0) * 100, 2), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
if __name__ == "__main__":
    main()
