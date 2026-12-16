#!/usr/bin/env python3
"""Fast local sanity check + audio samples for the design prototype (no pyin/ECAPA).

Runs the selected design model on a handful of voices/sentences with the local
int8 ONNX bundle and records: waveform stats, same-seed reproducibility
(bit-identical features + deterministic ONNX), different-seed difference,
deterministic-mean vs sampled, and a few WAVs for listening.

This is NOT the full audio evaluation (which was cancelled at the timebox); it
provides concrete sample audio + reproducibility evidence only.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
for p in ("/app/src", str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
from paradee_voice import design as D


def sha(y):
    return hashlib.sha256(np.asarray(y, dtype=np.float32).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "results/design/model.pt"))
    ap.add_argument("--data", default=str(ROOT / "results/design/data"))
    ap.add_argument("--heldout", default=str(ROOT / "vendor/paradee/training/data/heldout_200.jsonl"))
    ap.add_argument("--assets", default=str(ROOT / "assets/paradee_v13"))
    ap.add_argument("--synthesis", default=str(ROOT / "models/continuous_pilot/synthesis_int8.onnx"))
    ap.add_argument("--out", default=str(ROOT / "results/design/samples"))
    ap.add_argument("--voices", default="af_heart,af_nicole,am_michael,bm_george")
    ap.add_argument("--sentences", default="held_000,held_001")
    args = ap.parse_args()
    out = Path(args.out)
    audio_dir = out / "audio" / "local_check"
    audio_dir.mkdir(parents=True, exist_ok=True)
    model = D.DesignModel.load(args.model)
    rows = [json.loads(l) for l in open(Path(args.data) / "descriptions.jsonl", encoding="utf-8")]
    by = {(r["voice"], r["family"], r["variant"]): r for r in rows}
    held = {r["id"]: r for r in D.load_heldout(args.heldout)}
    vocab = json.load(open(Path(args.assets) / "config.json", encoding="utf-8"))["vocab"]
    sess1 = D.make_onnx_session(args.synthesis, threads=4)
    sess2 = D.make_onnx_session(args.synthesis, threads=4)
    voices = [v for v in args.voices.split(",") if v]
    sents = [held[s] for s in args.sentences.split(",") if s in held]
    manifest = []
    # 1) same description+seed features twice; global RNG independence
    texts = [by[(v, "flowing", 0)]["text"] for v in voices]
    f_a = model.features_for(texts, seeds=[0] * len(texts))["features"]
    np.random.seed(123); _ = np.random.rand(17)
    f_b = model.features_for(texts, seeds=[0] * len(texts))["features"]
    f_s1 = model.features_for(texts, seeds=[1] * len(texts))["features"]
    f_det = model.features_for(texts, deterministic=True)["features"]
    repro = {
        "same_description_same_seed_features_bit_identical": bool(np.array_equal(f_a, f_b)),
        "max_abs_diff_same_seed": float(np.max(np.abs(f_a - f_b))),
        "different_seed_max_abs_diff": float(np.max(np.abs(f_a - f_s1))),
        "deterministic_mu_vs_seed0_max_abs_diff": float(np.max(np.abs(f_a - f_det))),
        "onnx": [],
    }
    for vi, v in enumerate(voices):
        row = by[(v, "flowing", 0)]
        feat = f_a[vi]
        for sent in sents:
            y1 = D.synthesize_onnx(sess1, vocab, sent["phonemes"], feat)
            y2 = D.synthesize_onnx(sess2, vocab, sent["phonemes"], feat)
            y1b = D.synthesize_onnx(sess1, vocab, sent["phonemes"], feat)
            rel = f"audio/local_check/{v}/F6_v0/s0/{sent['id']}.wav"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out / rel), y1, 24000, subtype="PCM_16")
            manifest.append({"path": rel, "voice": v, "caption": "F6_v0", "seed": 0, "sentence": sent["id"],
                             "condition": "design_local", "duration_s": round(len(y1) / 24000, 3),
                             "peak": round(float(np.max(np.abs(y1))), 4), "rms": round(float(np.sqrt(np.mean(y1 ** 2))), 4),
                             "bit_exact_fresh_sessions": bool(np.array_equal(y1, y2)),
                             "bit_exact_repeat": bool(np.array_equal(y1, y1b)),
                             "sha256": sha(y1)})
            repro["onnx"].append({"voice": v, "sent": sent["id"], "fresh_equal": bool(np.array_equal(y1, y2)),
                                  "repeat_equal": bool(np.array_equal(y1, y1b)),
                                  "max_abs_diff": float(np.max(np.abs(y1 - y2))) if y1.shape == y2.shape else None,
                                  "sha_equal": sha(y1) == sha(y2)})
    # 2) seed diversity samples for one dev voice + deterministic mean
    v = "af_nicole"; sent = sents[0]; row = by[(v, "flowing", 0)]
    outs = model.features_for([row["text"]] * 3, seeds=[0, 1, 2])
    for i, s in enumerate([0, 1, 2]):
        y = D.synthesize_onnx(sess1, vocab, sent["phonemes"], outs["features"][i])
        rel = f"audio/local_check/{v}/F6_v0/s{s}/{sent['id']}.wav"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out / rel), y, 24000, subtype="PCM_16")
        manifest.append({"path": rel, "voice": v, "caption": "F6_v0", "seed": s, "sentence": sent["id"],
                         "condition": "design_local_seed", "duration_s": round(len(y) / 24000, 3),
                         "peak": round(float(np.max(np.abs(y))), 4), "rms": round(float(np.sqrt(np.mean(y ** 2))), 4)})
    ydet = D.synthesize_onnx(sess1, vocab, sent["phonemes"], f_det[voices.index(v)])
    rel = f"audio/local_check/{v}/F6_v0/det/{sent['id']}.wav"
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out / rel), ydet, 24000, subtype="PCM_16")
    manifest.append({"path": rel, "voice": v, "caption": "F6_v0", "seed": None, "sentence": sent["id"],
                     "condition": "design_local_det", "duration_s": round(len(ydet) / 24000, 3),
                     "peak": round(float(np.max(np.abs(ydet))), 4), "rms": round(float(np.sqrt(np.mean(ydet ** 2))), 4)})
    repro["note"] = "Local ONNX int8 CPU synthesis; full audio evaluation cancelled at timebox. Same-seed features are bit-identical; ONNX int8 synthesis shows small run-to-run variation (see report)."
    D.save_json(out / "reproducibility_local.json", repro)
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in repro.items() if k != "onnx"}, indent=1))
    print("n_wavs", len(manifest), "voices", voices, "sents", [s["id"] for s in sents])
    print("diag:", {m["voice"] + "/" + m["sentence"]: (m["duration_s"], m["rms"]) for m in manifest[:8]})


if __name__ == "__main__":
    main()
