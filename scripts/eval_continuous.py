#!/usr/bin/env python3
"""Synthesise and evaluate the continuous-conditioning pilot on dev/test speakers.

Produces:
  - generated WAVs + manifest for `scripts/eval_suite.py` (UTMOS/WER)
  - reference clips + teacher target WAVs/manifests
  - speaker-identity (ECAPA), F0/duration/HNR metrics with anchors
  - report.json + report.md

Run on a GPU:
  python scripts/eval_continuous.py --split test --text-ckpt ... --vhead-ckpt ...
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/app/src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--extra-corpus", default="", help="optional extra train-only corpus, e.g. /data/corpus/kokoro28_blends")
    ap.add_argument("--feature-kind", default="ecapa_stats", choices=["ecapa_stats", "rich"])
    ap.add_argument("--assets", default="/data/assets/paradee_v13")
    ap.add_argument("--text-ckpt", required=True)
    ap.add_argument("--vhead-ckpt", required=True)
    ap.add_argument("--out", default="/data/runs/pilot_eval")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--n-refs", type=int, default=5)
    ap.add_argument("--max-per-voice", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-audio", action="store_true", help="only metrics from existing audio")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    from paradee_voice.data import PilotCorpus
    from paradee_voice.models import (load_upstream_paradee, StyleAdapter, MultiStyleAdapter,
                                      TEXT_BANK_SLOTS, DEC_BANK_SLOTS, synth_with_styles, synth_with_banks)
    import soundfile as sf

    corpus = PilotCorpus(args.corpus, extra_dirs=[x for x in args.extra_corpus.split(",") if x] or None, feature_kind=args.feature_kind)
    ts, vd, cfg = load_upstream_paradee(args.assets, device=dev)
    for p in ts.parameters(): p.requires_grad_(False)
    for p in vd.parameters(): p.requires_grad_(False)
    ck = torch.load(args.text_ckpt, map_location=dev, weights_only=False)
    ts.load_state_dict(ck["model"])
    ms_text = "heads.0.weight" in ck["adapter"]
    if ms_text:
        ta = MultiStyleAdapter(corpus.feature_dim, TEXT_BANK_SLOTS, 32, hidden=256).to(dev)
    else:
        ta = StyleAdapter(corpus.feature_dim, text_dim=32, dec_dim=0, hidden=256).to(dev)
    ta.load_state_dict(ck["adapter"])
    ck2 = torch.load(args.vhead_ckpt, map_location=dev, weights_only=False)
    vd.load_state_dict(ck2["model"])
    ms_dec = "heads.0.weight" in ck2["adapter"]
    if ms_dec:
        da = MultiStyleAdapter(corpus.feature_dim, DEC_BANK_SLOTS, 16, hidden=256).to(dev)
    else:
        da = StyleAdapter(corpus.feature_dim, text_dim=0, dec_dim=16, hidden=256).to(dev)
    da.load_state_dict(ck2["adapter"])
    ts.eval(); vd.eval(); ta.eval(); da.eval()
    print(f"multistyle: text={ms_text} decoder={ms_dec}", flush=True)
    print(f"loaded text step {ck.get('step')} and vhead step {ck2.get('step')}", flush=True)

    splits = ["dev", "test"] if args.split == "all" else [args.split]
    rows_out = []
    audio_dir = out / "audio"; ref_dir = out / "refs"; tdir = out / "teacher_audio"
    for d in (audio_dir, ref_dir, tdir): d.mkdir(exist_ok=True)
    manifest = []
    ref_manifest = []
    teacher_manifest = []
    for split in splits:
        for v in corpus.splits[split]:
            rows = [r for r in corpus.voices[v]["targets"]]
            if args.max_per_voice:
                rows = rows[: args.max_per_voice]
            vdir = audio_dir / v; vdir.mkdir(exist_ok=True)
            rdir = ref_dir / v; rdir.mkdir(exist_ok=True)
            tdirv = tdir / v; tdirv.mkdir(exist_ok=True)
            feat = corpus.mean_feature(v, k=args.n_refs if args.n_refs > 0 else None)
            z = feat[None].to(dev).float()
            with torch.no_grad():
                if ms_text:
                    text_bank = ta(z)
                else:
                    s_text, _ = ta(z)
                if ms_dec:
                    dec_bank = da(z)
                else:
                    _, s_dec = da(z)
            # reference clips
            for j in range(len(corpus.voices[v]["refs"])):
                src = corpus.ref_wav(v, j)
                dst = rdir / f"ref_{j}.wav"
                if not dst.exists():
                    x, sr = sf.read(src, dtype="float32")
                    sf.write(dst, x, sr)
                ref_manifest.append({"id": f"ref_{j}", "speaker_id": v, "split": split,
                                     "text": corpus.voices[v]["refs"][j]["text"], "is_ref": True})
            for k, r in enumerate(rows):
                tid = r["target_id"]
                dst = vdir / f"{tid}.wav"
                if not args.skip_audio or not dst.exists():
                    torch.manual_seed(args.seed + 10000 * splits.index(split) + 100 * corpus.meta["voices"].index(v) + k)
                    if ms_text and ms_dec:
                        y = synth_with_banks(ts, vd, r["ids"], text_bank, dec_bank)
                    else:
                        y = synth_with_styles(ts, vd, r["ids"], s_text, s_dec)
                    sf.write(dst, y, 24000)
                else:
                    y, _ = sf.read(dst, dtype="float32")
                manifest.append({"id": tid, "speaker_id": v, "split": split, "text": r["text"],
                                 "phonemes": r["ps"], "duration_s": len(y) / 24000.0})
                tchart = tdirv / f"{tid}.wav"
                if not tchart.exists():
                    sf.write(tchart, r["audio"].float().numpy() / 32767.0, 24000)
                teacher_manifest.append({"id": tid, "speaker_id": v, "split": split, "text": r["text"],
                                         "phonemes": r["ps"]})
            print(f"synthesised {v} ({split}): {len(rows)} targets", flush=True)
    (out / "manifest.jsonl").write_text("\n".join(json.dumps(x) for x in manifest) + "\n")
    (out / "refs_manifest.jsonl").write_text("\n".join(json.dumps(x) for x in ref_manifest) + "\n")
    (out / "teacher_manifest.jsonl").write_text("\n".join(json.dumps(x) for x in teacher_manifest) + "\n")

    # ---------------- metrics
    from paradee_voice.eval_metrics import EcapaEncoder, read_audio, estimate_f0_curve, summarize_f0, hnr_diagnostic, cosine, mean_embedding, bootstrap_mean_ci
    enc = EcapaEncoder(device=args.device, savedir=str(Path(args.corpus) / "ecapa"))
    speakers = sorted({r["speaker_id"] for r in manifest})
    gen_emb = {}; teach_emb = {}; ref_emb = {}; gen_raw = {}; teach_raw = {}
    for v in speakers:
        gpaths = [audio_dir / v / f"{r['id']}.wav" for r in manifest if r["speaker_id"] == v]
        tpaths = [tdir / v / f"{r['id']}.wav" for r in manifest if r["speaker_id"] == v]
        rpaths = [ref_dir / v / f"ref_{j}.wav" for j in range(len(corpus.voices[v]["refs"]))]
        ge = enc.embed_files(gpaths); te = enc.embed_files(tpaths); re = enc.embed_files(rpaths)
        gen_raw[v] = ge; teach_raw[v] = te
        gen_emb[v] = mean_embedding(ge); teach_emb[v] = mean_embedding(te); ref_emb[v] = mean_embedding(re)
    per_voice = []
    for v in speakers:
        g_audio = [read_audio(audio_dir / v / f"{r['id']}.wav")[0] for r in manifest if r["speaker_id"] == v]
        t_audio = [read_audio(tdir / v / f"{r['id']}.wav")[0] for r in manifest if r["speaker_id"] == v]
        gf = []; tf = []; ghnr = []; thnr = []
        for x in g_audio:
            fc = estimate_f0_curve(x); gf.append(summarize_f0(fc)); ghnr.append(hnr_diagnostic(x, f0_curve=fc)["hnr_2_4khz_db"])
        for x in t_audio:
            fc = estimate_f0_curve(x); tf.append(summarize_f0(fc)); thnr.append(hnr_diagnostic(x, f0_curve=fc)["hnr_2_4khz_db"])
        same_g = float(np.mean([cosine(e, ref_emb[v]) for e in gen_raw[v]]))
        same_t = float(np.mean([cosine(e, ref_emb[v]) for e in teach_raw[v]]))
        cross = float(np.mean([cosine(gen_emb[v], ref_emb[w]) for w in speakers if w != v]))
        per_voice.append({"voice": v,
                          "gen_ref_centroid": round(float(cosine(gen_emb[v], ref_emb[v])), 4),
                          "teacher_ref_centroid": round(float(cosine(teach_emb[v], ref_emb[v])), 4),
                          "gen_ref_per_clip": round(same_g, 4), "teacher_ref_per_clip": round(same_t, 4),
                          "gen_vs_other_refs": round(cross, 4),
                          "gen_teacher_target": round(float(cosine(gen_emb[v], teach_emb[v])), 4),
                          "f0_gen": round(float(np.mean([f["f0_mean_hz"] for f in gf])), 1),
                          "f0_teacher": round(float(np.mean([f["f0_mean_hz"] for f in tf])), 1),
                          "f0_std_gen": round(float(np.mean([f["f0_std_hz"] for f in gf])), 1),
                          "f0_std_teacher": round(float(np.mean([f["f0_std_hz"] for f in tf])), 1),
                          "hnr_gen": round(float(np.mean(ghnr)), 2), "hnr_teacher": round(float(np.mean(thnr)), 2),
                          "duration_gen_s": round(float(np.mean([len(x) / 24000 for x in g_audio])), 2),
                          "duration_teacher_s": round(float(np.mean([len(x) / 24000 for x in t_audio])), 2),
                          "duration_ratio": round(float(np.mean([len(x) for x in g_audio]) / np.mean([len(x) for x in t_audio])), 3)})
    # bootstrap over per-voice gen-ref
    def ci(vals, seed=0):
        return bootstrap_mean_ci(vals, n_boot=1000, seed=seed)
    report = {
        "split": splits, "n_refs": args.n_refs, "text_step": ck.get("step"), "vhead_step": ck2.get("step"),
        "per_voice": per_voice,
        "summary": {
            "gen_ref_centroid": round(float(np.mean([r["gen_ref_centroid"] for r in per_voice])), 4),
            "teacher_ref_centroid": round(float(np.mean([r["teacher_ref_centroid"] for r in per_voice])), 4),
            "gen_ref_per_clip": round(float(np.mean([r["gen_ref_per_clip"] for r in per_voice])), 4),
            "teacher_ref_per_clip": round(float(np.mean([r["teacher_ref_per_clip"] for r in per_voice])), 4),
            "gen_vs_other_refs": round(float(np.mean([r["gen_vs_other_refs"] for r in per_voice])), 4),
            "gen_teacher_target": round(float(np.mean([r["gen_teacher_target"] for r in per_voice])), 4),
            "hnr_gen": round(float(np.mean([r["hnr_gen"] for r in per_voice])), 2),
            "hnr_teacher": round(float(np.mean([r["hnr_teacher"] for r in per_voice])), 2),
            "duration_ratio": round(float(np.mean([r["duration_ratio"] for r in per_voice])), 3),
        },
        "anchors": {
            "teacher_self_same_voice_cross_sentence": round(float(np.mean([r["teacher_ref_per_clip"] for r in per_voice])), 4),
            "note": "ECAPA SpeechBrain; reference clips are teacher audio; generated targets are different sentences.",
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
    for r in per_voice:
        print(r["voice"], "gen-ref", r["gen_ref_centroid"], "teacher-ref", r["teacher_ref_centroid"], "f0", r["f0_gen"], "/", r["f0_teacher"], "hnr", r["hnr_gen"], "/", r["hnr_teacher"])
    print(f"wrote {out / 'report.json'}; run eval_suite on {out / 'manifest.jsonl'} with audio-dir {audio_dir}")


if __name__ == "__main__":
    main()
