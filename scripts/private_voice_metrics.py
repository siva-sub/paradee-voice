import json, sys
from pathlib import Path
sys.path.insert(0, "/app/src")
from paradee_voice import eval_metrics as em
root = Path("/data/runs/private_voice/eval_p2")
rows = [json.loads(l) for l in open(root / "manifest.jsonl")]
paths = [str(root / "audio" / "siva" / f"{r['id']}.wav") for r in rows]
refs = [r["text"] for r in rows]
out = {}
u22 = em.UTMOS22StrongScorer(device="cuda")
out["utmos22"] = [float(x) for x in u22.score_files(paths)]
u2 = em.UTMOSv2Scorer(device="cuda", cache_dir="/data/runs/baseline_eval/cache/utmosv2")
out["utmosv2"] = [float(x) for x in u2.score_files(paths, num_repetitions=1, batch_size=4, num_workers=4, seed=0)]
fw = em.FasterWhisperScorer(model_size="large-v3", device="cuda", compute_type="float16", download_root="/data/runs/baseline_eval/cache/whisper")
hyps = fw.transcribe_files(paths)
out["wer"] = em.wer_cer(refs, hyps)
out["hypotheses"] = hyps
out["summary"] = {"n": len(paths), "utmos22": sum(out["utmos22"])/len(paths), "utmosv2": sum(out["utmosv2"])/len(paths), "wer": out["wer"]["wer"], "cer": out["wer"]["cer"]}
Path("/data/runs/private_voice/eval_p2/metrics.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["summary"], indent=2))
