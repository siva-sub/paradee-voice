#!/usr/bin/env python3
"""Evaluate an existing directory of generated WAVs+manifest against corpus refs/teacher targets."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    from paradee_voice.data import PilotCorpus
    from paradee_voice.eval_metrics import EcapaEncoder, read_audio, estimate_f0_curve, summarize_f0, hnr_diagnostic, cosine, mean_embedding
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    corpus = PilotCorpus(args.corpus, feature_kind="rich")
    rows = [json.loads(l) for l in open(args.manifest)]
    audio_dir = Path(args.audio_dir); ref_dir = out / "refs"; tdir = out / "teacher"
    speakers = sorted({r["speaker_id"] for r in rows})
    # write/copy refs + teacher targets to a common place for embedding
    import soundfile as sf
    for v in speakers:
        (ref_dir / v).mkdir(parents=True, exist_ok=True); (tdir / v).mkdir(parents=True, exist_ok=True)
        for j in range(len(corpus.voices[v]["refs"])):
            x, sr = sf.read(corpus.ref_wav(v, j), dtype="float32"); sf.write(ref_dir / v / f"ref_{j}.wav", x, sr)
        for r in corpus.voices[v]["targets"][:20]:
            sf.write(tdir / v / f"{r['target_id']}.wav", r["audio"].float().numpy() / 32767.0, 24000)
    enc = EcapaEncoder(device=args.device, savedir=str(Path(args.corpus) / "ecapa"))
    # map generated ids per speaker
    by = {v: [r["id"] for r in rows if r["speaker_id"] == v] for v in speakers}
    gen_emb = {}; gen_raw = {}; teach_emb = {}; ref_emb = {}; teach_raw = {}
    for v in speakers:
        gp = [audio_dir / v / f"{i}.wav" for i in by[v]]
        tp = sorted((tdir / v).glob("*.wav"))[:len(gp)]
        rp = [ref_dir / v / f"ref_{j}.wav" for j in range(len(corpus.voices[v]["refs"]))]
        ge = enc.embed_files(gp); te = enc.embed_files(tp); re = enc.embed_files(rp)
        gen_raw[v] = ge; teach_raw[v] = te
        gen_emb[v] = mean_embedding(ge); teach_emb[v] = mean_embedding(te); ref_emb[v] = mean_embedding(re)
    per = []
    for v in speakers:
        g_audio = [read_audio(audio_dir / v / f"{i}.wav")[0] for i in by[v]]
        t_audio = [read_audio(p)[0] for p in sorted((tdir / v).glob("*.wav"))[:len(g_audio)]]
        gf=[]; tf=[]; gh=[]; th=[]
        for x in g_audio:
            fc=estimate_f0_curve(x); gf.append(summarize_f0(fc)); gh.append(hnr_diagnostic(x,f0_curve=fc)["hnr_2_4khz_db"])
        for x in t_audio:
            fc=estimate_f0_curve(x); tf.append(summarize_f0(fc)); th.append(hnr_diagnostic(x,f0_curve=fc)["hnr_2_4khz_db"])
        per.append({"voice": v, "n": len(by[v]),
                    "gen_ref_centroid": round(float(cosine(gen_emb[v], ref_emb[v])), 4),
                    "teacher_ref_centroid": round(float(cosine(teach_emb[v], ref_emb[v])), 4),
                    "gen_ref_per_clip": round(float(np.mean([cosine(e, ref_emb[v]) for e in gen_raw[v]])), 4),
                    "teacher_ref_per_clip": round(float(np.mean([cosine(e, ref_emb[v]) for e in teach_raw[v]])), 4),
                    "gen_vs_other_refs": round(float(np.mean([cosine(gen_emb[v], ref_emb[w]) for w in speakers if w != v])), 4),
                    "gen_teacher_target": round(float(cosine(gen_emb[v], teach_emb[v])), 4),
                    "f0_gen": round(float(np.mean([f["f0_mean_hz"] for f in gf])), 1),
                    "f0_teacher": round(float(np.mean([f["f0_mean_hz"] for f in tf])), 1),
                    "hnr_gen": round(float(np.mean(gh)), 2), "hnr_teacher": round(float(np.mean(th)), 2),
                    "duration_ratio": round(float(np.mean([len(x) for x in g_audio]) / np.mean([len(x) for x in t_audio])), 3)})
    rep = {"per_voice": per, "summary": {k: round(float(np.mean([r[k] for r in per])), 4) for k in
           ["gen_ref_centroid","teacher_ref_centroid","gen_ref_per_clip","teacher_ref_per_clip","gen_vs_other_refs","gen_teacher_target","hnr_gen","hnr_teacher","duration_ratio"]}}
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
