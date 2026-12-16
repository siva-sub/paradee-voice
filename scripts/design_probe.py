#!/usr/bin/env python3
"""Probe the existing continuous bundle and the descriptor measurements.

Answers three questions needed to interpret the design evaluation honestly:

1. Do explicit descriptors actually move the continuous synthesizer? We perturb
   one descriptor at a time (+/-1.5 train SD) at fixed ECAPA, swap the ECAPA
   block, swap the descriptor block, and interpolate ECAPA between two voices.
2. How faithfully does a *true* target feature vector reproduce the target
   voice's measured attributes (oracle synthesis)?
3. Are the caption attributes supported by the measurements? Between- vs
   within-voice variance, correlations (HNR vs F0, flatness vs HNR, syllable
   rate vs text-normalised phoneme rate) and ECAPA->descriptor predictability
   (leave-one-voice-out ridge) are reported so unsupported claims can be
   excluded from captions.

Usage (Modal):
  python scripts/design_probe.py --corpus /data/corpus/kokoro28 \
     --heldout /app/vendor/paradee/training/data/heldout_200.jsonl \
     --assets /data/assets/paradee_v13 \
     --synthesis /data/models/continuous_pilot/synthesis_int8.onnx --out /data/runs/design/probe
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ("/app/src", str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from paradee_voice import design as D  # noqa: E402
from paradee_voice import speaker_features as SF  # noqa: E402

KEYS = ["f0_mean", "f0_std", "syllable_rate", "rms", "tilt_mean", "centroid_mean", "hnr_2_4khz", "phoneme_rate", "duration_s"]
PERTURB = ["f0_mean", "f0_std", "syllable_rate", "rms", "tilt_mean", "flatness_mean", "hnr_2_4khz"]

_W = {}


def _init(synth_path, config_path, threads):
    _W["sess"] = D.make_onnx_session(synth_path, threads=threads)
    _W["vocab"] = json.load(open(config_path, encoding="utf-8"))["vocab"]


def _run(chunk):
    out = []
    for it in chunk:
        y = D.synthesize_onnx(_W["sess"], _W["vocab"], it["phonemes"], np.asarray(it["features"], dtype=np.float32))
        d = SF.extract_descriptors(y, 24000, fast_f0=False)
        names = SF.DESCRIPTOR_NAMES
        rec = {"tag": it["tag"], "sent": it["sent"]}
        for k in KEYS:
            if k == "phoneme_rate":
                rec[k] = len(it["phonemes"]) / (len(y) / 24000.0)
            elif k == "duration_s":
                rec[k] = len(y) / 24000.0
            else:
                rec[k] = float(d[names.index(k)])
        out.append(rec)
    return out


def _run_items(items, synth_path, config_path, workers=8):
    chunks = [items[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers, initializer=_init, initargs=(synth_path, config_path, 1)) as pool:
        res = []
        for part in pool.imap_unordered(_run, chunks, chunksize=4):
            res.extend(part)
    return res


def _agg(recs, tags):
    out = {}
    for tag in tags:
        rs = [r for r in recs if r["tag"] == tag]
        if rs:
            out[tag] = {k: float(np.mean([r[k] for r in rs])) for k in KEYS}
    return out


def attribute_support(profiles, rd):
    """Measurement-support analysis for the caption attributes (all 28 voices)."""
    names = list(rd["descriptor_names"])
    idx = {n: i for i, n in enumerate(names)}
    voices = sorted(profiles)
    desc = {v: np.stack([r["descriptor"].numpy() for r in rd["voices"][v]]) for v in voices}
    keys = ["f0_mean", "f0_std", "syllable_rate", "rms", "tilt_mean", "centroid_mean", "flatness_mean", "hnr_2_4khz", "hnr_1_9khz"]
    support = {}
    for k in keys:
        means = [desc[v][:, idx[k]].mean() for v in voices]
        withins = [desc[v][:, idx[k]].std() for v in voices]
        support[k] = {"between_voice_sd": float(np.std(means)), "mean_within_voice_sd": float(np.mean(withins)),
                      "between_over_within": float(np.std(means) / max(np.mean(withins), 1e-9)),
                      "range": [float(min(means)), float(max(means))]}
    # correlations across voice means
    M = np.stack([np.array([desc[v][:, idx[k]].mean() for k in keys]) for v in voices])
    C = np.corrcoef(M.T)
    corr = {f"{keys[i]}__{keys[j]}": round(float(C[i, j]), 3) for i in range(len(keys)) for j in range(i + 1, len(keys))}
    # text-normalised pace vs descriptor syllable_rate
    ph = np.array([profiles[v]["values"]["phoneme_rate"] for v in voices])
    sy = np.array([profiles[v]["values"]["syllable_rate"] for v in voices])
    f0 = np.array([profiles[v]["values"]["f0_mean"] for v in voices])
    hnr = np.array([profiles[v]["values"]["hnr_2_4khz"] for v in voices])
    flat = np.array([profiles[v]["values"]["flatness_mean"] for v in voices])
    # gender separation by F0
    fem = [profiles[v]["values"]["f0_mean"] for v in voices if profiles[v]["gender"] == "female"]
    mal = [profiles[v]["values"]["f0_mean"] for v in voices if profiles[v]["gender"] == "male"]
    # ECAPA -> descriptors leave-one-voice-out ridge
    train_v = [v for v in voices if profiles[v]["split"] == "train"]
    Xe = np.stack([r["ecapa"].numpy() for v in train_v for r in rd["voices"][v]])
    Xd = np.stack([r["descriptor"].numpy() for v in train_v for r in rd["voices"][v]])
    gv = np.array([v for v in train_v for r in rd["voices"][v]])
    ridge = {}
    for k in ["f0_mean", "f0_std", "syllable_rate", "rms", "tilt_mean", "centroid_mean"]:
        y = Xd[:, idx[k]]
        pred = np.zeros_like(y)
        for v in train_v:
            tr = gv != v
            te = gv == v
            A = np.concatenate([Xe[tr], np.ones((tr.sum(), 1))], 1)
            B = np.concatenate([Xe[te], np.ones((te.sum(), 1))], 1)
            W = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ y[tr])
            pred[te] = B @ W
        ridge[k] = round(float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3)
    return {
        "between_within_variance": support,
        "correlations_voice_means": corr,
        "pace_measures": {
            "corr_syllable_rate_vs_phoneme_rate": round(float(np.corrcoef(sy, ph)[0, 1]), 3),
            "syllable_rate_range": [float(sy.min()), float(sy.max())],
            "phoneme_rate_range": [float(ph.min()), float(ph.max())],
            "note": "Reference texts differ per voice; syllable_rate is sensitive to wording, while phoneme_rate = upstream phoneme count / duration normalises for text.",
        },
        "breathiness_support": {
            "corr_hnr24_vs_f0": round(float(np.corrcoef(hnr, f0)[0, 1]), 3),
            "corr_flatness_vs_hnr24": round(float(np.corrcoef(flat, hnr)[0, 1]), 3),
            "note": "HNR tracks F0 strongly, and flatness is uncorrelated with HNR; a breathiness/clearness axis is not supported and was excluded from captions.",
        },
        "gender_f0": {
            "female_mean": float(np.mean(fem)), "female_min": float(np.min(fem)),
            "male_mean": float(np.mean(mal)), "male_max": float(np.max(mal)),
            "overlap": [float(np.min(fem)), float(np.max(mal))],
            "note": "Gender is taken from the Kokoro voice ID, not from F0; F0 ranges overlap (e.g. af_alloy 144.5 Hz vs am_santa 167.6 Hz). Accent is metadata only and is not acoustically verified.",
        },
        "ecapa_to_descriptor_loo_ridge_r2": ridge,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--heldout", default="/app/vendor/paradee/training/data/heldout_200.jsonl")
    ap.add_argument("--assets", default="/data/assets/paradee_v13")
    ap.add_argument("--synthesis", default="/data/models/continuous_pilot/synthesis_int8.onnx")
    ap.add_argument("--out", default="/data/runs/design/probe")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--perturb-sentences", type=int, default=3)
    ap.add_argument("--oracle-sentences", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rf, rd, split, held = D.load_reference_assets(args.corpus, args.heldout)
    profiles = D.build_voice_profiles(rf, rd, split, held)
    voices = sorted(profiles)
    train_v = [v for v in voices if profiles[v]["split"] == "train"]
    names = list(rd["descriptor_names"])
    idx = {n: i for i, n in enumerate(names)}
    rich = {v: np.concatenate([profiles[v]["ecapa_mean"], profiles[v]["descriptors_mean"]]) for v in voices}
    rich_train = np.concatenate([profiles[v]["rich_per_ref"] for v in train_v], axis=0)
    feat_sd = rich_train.std(0)

    hrows = D.load_heldout(args.heldout)
    p_sents = hrows[: args.perturb_sentences]
    o_sents = hrows[: args.oracle_sentences]

    def items_for(tag, feat, sents):
        return [{"tag": tag, "sent": s["id"], "phonemes": s["phonemes"], "features": feat} for s in sents]

    base = rich["af_heart"].copy()
    items = items_for("base_af_heart", base, p_sents)
    for k in PERTURB:
        j = 192 + idx[k]
        for sgn in (-1, 1):
            f = base.copy()
            f[j] = f[j] + sgn * 1.5 * feat_sd[j]
            items += items_for(f"{k}_{sgn*1.5:+.1f}sd", f, p_sents)
    # block swaps and ECAPA interpolation
    items += items_for("am_onyx_full", rich["am_onyx"], p_sents)
    items += items_for("ecapa_onyx_desc_heart", np.concatenate([rich["am_onyx"][:192], base[192:]]), p_sents)
    items += items_for("ecapa_heart_desc_onyx", np.concatenate([base[:192], rich["am_onyx"][192:]]), p_sents)
    for w in (0.25, 0.5, 0.75):
        e = (1 - w) * rich["af_heart"][:192] + w * rich["am_onyx"][:192]
        e = e / max(np.linalg.norm(e), 1e-8)
        items += items_for(f"ecapa_interp_onyx_{w:.2f}", np.concatenate([e, base[192:]]), p_sents)
    # oracle: true mean rich feature for every voice
    for v in voices:
        items += items_for(f"oracle::{v}", rich[v], o_sents)

    print(f"probe: {len(items)} synth+measure items", flush=True)
    recs = _run_items(items, str(Path(args.synthesis)), str(Path(args.assets) / "config.json"), workers=args.workers)
    tags = sorted({r["tag"] for r in recs})
    agg = _agg(recs, tags)
    base_m = agg["base_af_heart"]
    sensitivity = {}
    for k in PERTURB:
        lo = agg[f"{k}_-1.5sd"]
        hi = agg[f"{k}_+1.5sd"]
        sensitivity[k] = {
            f"{k}_delta": {"out_f0_mean": hi["f0_mean"] - lo["f0_mean"], "out_f0_std": hi["f0_std"] - lo["f0_std"],
                           "out_syllable_rate": hi["syllable_rate"] - lo["syllable_rate"], "out_rms": hi["rms"] - lo["rms"],
                           "out_tilt": hi["tilt_mean"] - lo["tilt_mean"], "out_centroid": hi["centroid_mean"] - lo["centroid_mean"],
                           "out_hnr": hi["hnr_2_4khz"] - lo["hnr_2_4khz"], "out_duration_s": hi["duration_s"] - lo["duration_s"]},
            "lo": {kk: lo[kk] for kk in KEYS}, "hi": {kk: hi[kk] for kk in KEYS},
        }
    block = {t: agg[t] for t in ["base_af_heart", "am_onyx_full", "ecapa_onyx_desc_heart", "ecapa_heart_desc_onyx"]}
    interp = {t: agg[t] for t in ["ecapa_interp_onyx_0.25", "ecapa_interp_onyx_0.50", "ecapa_interp_onyx_0.75"]}

    # oracle attribute reproduction
    oracle_rows = []
    for v in voices:
        o = agg[f"oracle::{v}"]
        tv = profiles[v]["values"]
        oracle_rows.append({
            "voice": v, "split": profiles[v]["split"],
            "gen": {k: o[k] for k in KEYS},
            "target": {k: tv[k] for k in ["f0_mean", "f0_std", "syllable_rate", "rms", "tilt_mean", "phoneme_rate"]},
            "abs_err": {k: abs(o[k] - tv[k]) for k in ["f0_mean", "f0_std", "syllable_rate", "rms", "tilt_mean", "phoneme_rate"]},
        })
    from scipy.stats import spearmanr
    oracle_corr = {}
    for k in ["f0_mean", "f0_std", "syllable_rate", "rms", "tilt_mean", "phoneme_rate"]:
        gv = [r["gen"][k] for r in oracle_rows]
        tv = [r["target"][k] for r in oracle_rows]
        oracle_corr[k] = {"spearman_rho": float(spearmanr(gv, tv).statistic), "p": float(spearmanr(gv, tv).pvalue),
                          "mae": float(np.mean(np.abs(np.array(gv) - np.array(tv)))),
                          "target_std": float(np.std(tv))}
    probe = {
        "n_items": len(items),
        "sensitivity_single_descriptor_1p5sd": sensitivity,
        "block_swap_and_ecapa_interp": {"block": block, "interp": interp},
        "oracle_attribute_reproduction": {
            "rows": oracle_rows, "correlations": oracle_corr,
            "note": "True target mean rich feature synthesised on 3 heldout sentences; measures how faithfully the continuous model reproduces the target voice's measured attributes when given the true feature vector.",
        },
        "attribute_support": attribute_support(profiles, rd),
        "elapsed_s": round(time.time() - t0, 1),
    }
    D.save_json(out / "probe.json", probe)
    # compact text table
    lines = ["# Feature controllability probe", "",
             "Single-descriptor perturbation (+/-1.5 train SD) at fixed ECAPA (af_heart base; 3 heldout sentences):", "",
             "| descriptor | out F0 d(Hz) | out F0std d | out syll/s d | out RMS d | out tilt d | out dur d(s) |",
             "|---|---|---|---|---|---|---|"]
    for k, v in sensitivity.items():
        d = v[f"{k}_delta"]
        lines.append(f"| {k} | {d['out_f0_mean']:+.2f} | {d['out_f0_std']:+.2f} | {d['out_syllable_rate']:+.3f} | "
                     f"{d['out_rms']:+.4f} | {d['out_tilt']:+.3f} | {d['out_duration_s']:+.3f} |")
    lines += ["", "Block swaps / ECAPA interpolation:", "",
              "| condition | F0 Hz | F0 std | syll/s | RMS | tilt | centroid | phoneme/s |", "|---|---|---|---|---|---|---|---|"]
    for t in ["base_af_heart", "am_onyx_full", "ecapa_onyx_desc_heart", "ecapa_heart_desc_onyx",
              "ecapa_interp_onyx_0.25", "ecapa_interp_onyx_0.50", "ecapa_interp_onyx_0.75"]:
        m = agg[t]
        lines.append(f"| {t} | {m['f0_mean']:.1f} | {m['f0_std']:.1f} | {m['syllable_rate']:.2f} | {m['rms']:.3f} | "
                     f"{m['tilt_mean']:.2f} | {m['centroid_mean']:.0f} | {m['phoneme_rate']:.2f} |")
    lines += ["", "Oracle feature -> audio attribute reproduction (true target mean rich feature, 3 heldout sentences):", "",
              "| attribute | Spearman rho | MAE | target SD |", "|---|---|---|---|"]
    for k, c in oracle_corr.items():
        lines.append(f"| {k} | {c['spearman_rho']:.3f} | {c['mae']:.2f} | {c['target_std']:.2f} |")
    (out / "probe_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"wrote {out / 'probe.json'}", flush=True)


if __name__ == "__main__":
    main()
