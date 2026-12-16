#!/usr/bin/env python3
"""Evaluate the E5 voice-design prototype (description -> features -> ONNX audio).

Synthesis sets (all from upstream heldout_200 phoneme strings, same wording for
every voice so attributes are comparable):
  design          28 target voices x 20 sentences, primary held-out caption F6_v0 (flowing family), seed 0
  oracle          28 voices x 5 sentences from the target voice's true mean rich feature
  stock           28 voices x 5 sentences from the nearest metadata-matched train voice
  design_det      28 voices x 5 sentences, deterministic conditional mean (no seed)
  design_direct   28 voices x 5 sentences from the direct-290d Gaussian arm (if present)
  paraphrase      28 voices x 4 captions (S_stack_v0, F4_v0, F4_v1, F5_v0) x 5 sentences, seed 0
                  (F6_v0 comes from design; 5 captions total: 4 seen-template + 1 held-out template)
  seed            28 voices x seeds {1,2,3} x 5 sentences, caption F6_v0 (seed 0 from design)
  repro           3 voices x 5 sentences x 2 runs, caption F6_v0 seed 0

Evaluations:
  * feature-level (all 672 captions): attribute accuracy by split/template, mu
    paraphrase consistency, seed spread, nearest-train voice, sigma statistics
  * audio-level attribute adherence (5-sentence matched sets, calibrated on oracle),
    gender F0 separation, Spearman rank and MAE against target refs and oracle
  * audio paraphrase consistency (ECAPA same-voice across paraphrases vs teacher
    anchors), attribute stability
  * seed diversity (ECAPA, F0/attribute spread, clusters, in-range rate)
  * reproducibility (same description+seed -> bit-identical; fresh ONNX sessions;
    Python RNG independence)
  * novelty vs stock selection (nearest-train / target similarity, clusters,
    collapse, and whether design beats nearest stock voice on attributes)
  * feature-space controllability probe is in scripts/design_probe.py

Usage (Modal):
  python scripts/design_eval.py --corpus /data/corpus/kokoro28 \
     --data /data/runs/design/data --model /data/runs/design/model.pt ...
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ("/app/src", str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from paradee_voice import design as D  # noqa: E402

try:
    from scipy.stats import spearmanr
except Exception:  # pragma: no cover
    spearmanr = None

MEAS_KEYS = [
    "f0_mean", "f0_std", "f0_p10", "f0_p90", "voiced_frac", "syllable_rate",
    "rms", "peak", "crest", "zcr", "centroid_mean", "bandwidth_mean",
    "rolloff85_mean", "flatness_mean", "tilt_mean", "hnr_2_4khz", "hnr_1_9khz",
    "phoneme_rate", "duration_s",
]
TARGET_ATTR_KEYS = {
    "register": "f0_mean", "range": "f0_std", "pace": "phoneme_rate",
    "energy": "rms", "timbre": "tilt_mean",
}
EVAL_CAPTIONS = [("F6_v0", "flowing", 0), ("F4_v0", "contrast", 0), ("F4_v1", "contrast", 1),
                 ("F5_v0", "brief", 0), ("S_stack_v0", "stack", 0)]
EVAL_CAPTION_MAP = {cid: (fam, var) for cid, fam, var in EVAL_CAPTIONS}
HELDOUT_CAPTION_IDS = ["F6_v0"]
PRIMARY_CAPTION_ID = "F6_v0"
REPRO_VOICES = ["af_heart", "af_nicole", "bm_george"]


def log(msg: str) -> None:
    print(f"[design_eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Synthesis worker
# ---------------------------------------------------------------------------

_W = {}


def _worker_init(synthesis_path: str, config_path: str, threads: int):
    from paradee_voice import speaker_features as SF  # noqa: F401
    import soundfile as sf  # noqa: F401
    _W["sess"] = D.make_onnx_session(synthesis_path, threads=threads)
    _W["vocab"] = json.load(open(config_path, encoding="utf-8"))["vocab"]
    _W["sf"] = sf


def _worker_run(chunk):
    from paradee_voice import speaker_features as SF
    from paradee_voice import eval_metrics as em
    sess, vocab, sf = _W["sess"], _W["vocab"], _W["sf"]
    out = []
    for it in chunk:
        y = D.synthesize_onnx(sess, vocab, it["phonemes"], np.asarray(it["features"], dtype=np.float32))
        wav_path = Path(it["wav_path"])
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), y, 24000, subtype="PCM_16")
        # Fast FFT-autocorrelation F0 for speed on the full 1990-clip grid;
        # thresholds are calibrated on oracle-generated values measured the
        # same way (see report/notes). Reference targets remain pyin-based.
        d = SF.extract_descriptors(y, 24000, fast_f0=True)
        desc_names = SF.DESCRIPTOR_NAMES
        rec = {k: it[k] for k in ("item_id", "condition", "voice", "caption_id", "seed", "sent_idx",
                                  "phoneme_id", "run") if k in it}
        rec.update({k: it.get(k) for k in ("stock_voice", "family", "variant", "feature_source")})
        rec["audio_rel"] = it["audio_rel"]
        rec["n_phonemes"] = len(it["phonemes"])
        rec["duration_s"] = len(y) / 24000.0
        rec["phoneme_rate"] = rec["n_phonemes"] / max(rec["duration_s"], 1e-9)
        for k in MEAS_KEYS:
            if k in ("phoneme_rate", "duration_s"):
                continue
            rec[k] = float(d[desc_names.index(k)])
        ws = em.waveform_stats(y, sr=24000)
        rec.update({"peak_dbfs": ws["peak_dbfs"], "rms_dbfs": ws["rms_dbfs"],
                    "clipping_frac": ws["clipping_frac_ge_0.99"], "silent": ws["silent"],
                    "nonfinite": ws["nonfinite"], "n_samples": ws["n_samples"]})
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Helpers for records
# ---------------------------------------------------------------------------


def filt(recs, **kw):
    out = []
    for r in recs:
        ok = True
        for k, v in kw.items():
            if callable(v):
                if not v(r):
                    ok = False
                    break
            elif r.get(k) != v:
                ok = False
                break
        if ok:
            out.append(r)
    return out


def group_by(recs, key="voice"):
    g = defaultdict(list)
    for r in recs:
        g[r[key]].append(r)
    return g


def mean_attrs(rs):
    return {k: float(np.mean([r[k] for r in rs])) for k in MEAS_KEYS}


def voice_means(recs):
    return {v: mean_attrs(rs) for v, rs in group_by(recs, "voice").items()}


def ecapa_loader(path: str):
    z = np.load(path, allow_pickle=True)
    ids = [str(x) for x in z["item_ids"]]
    E = z["embeddings"].astype(np.float32)
    return {i: E[j] for j, i in enumerate(ids)}


def voice_ecapa(recs, ecapa):
    out = {}
    for v, rs in group_by(recs, "voice").items():
        E = np.stack([ecapa[r["item_id"]] for r in rs])
        out[v] = D.l2_normalize(E.mean(0))
    return out


def pair_mean_cos(centroids: dict, keys=None):
    keys = sorted(centroids) if keys is None else list(keys)
    vals = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            vals.append(D.cosine(centroids[keys[i]], centroids[keys[j]]))
    return float(np.mean(vals)) if vals else float("nan"), vals


def spearman(x, y):
    if spearmanr is None:
        return float("nan"), float("nan")
    r = spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


# ---------------------------------------------------------------------------
# Feature-level evaluation (all descriptions; no synthesis)
# ---------------------------------------------------------------------------


def evaluate_feature_level(args, profiles, rows, rd, model, stock_map, out_dir):
    from paradee_voice.speaker_features import DESCRIPTOR_NAMES
    desc_idx = {n: i for i, n in enumerate(DESCRIPTOR_NAMES)}
    voices = sorted(profiles)
    train_voices = [v for v in voices if profiles[v]["split"] == "train"]
    texts = [r["text"] for r in rows]
    mu, sigma = model.conditional(texts)
    mu_feats = model.decode_features(mu)
    samples = model.features_for(texts, seeds=[0] * len(texts))["features"]
    try:
        head_labels = model.predicted_attribute_labels(texts)
    except Exception:
        head_labels = [None] * len(texts)

    def pred_from_feat(f):
        d = f[192:]
        return {
            "f0_mean": float(d[desc_idx["f0_mean"]]), "f0_std": float(d[desc_idx["f0_std"]]),
            "rms": float(d[desc_idx["rms"]]), "tilt_mean": float(d[desc_idx["tilt_mean"]]),
            "syllable_rate": float(d[desc_idx["syllable_rate"]]),
        }

    def labels_from_pred(pred, gender):
        reg_t = D.THRESHOLDS["register_f0_hz"][gender]
        out = {}
        out["register"] = "low" if pred["f0_mean"] < reg_t["low_max"] else ("high" if pred["f0_mean"] >= reg_t["high_min"] else "mid")
        rng_t = D.THRESHOLDS["range_f0_std_hz"]
        out["range"] = "narrow" if pred["f0_std"] < rng_t["narrow_max"] else ("wide" if pred["f0_std"] >= rng_t["wide_min"] else "medium")
        en_t = D.THRESHOLDS["energy_rms"]
        out["energy"] = "soft" if pred["rms"] < en_t["soft_max"] else ("strong" if pred["rms"] >= en_t["strong_min"] else "medium")
        ti_t = D.THRESHOLDS["timbre_tilt"]
        out["timbre"] = "warm" if pred["tilt_mean"] < ti_t["warm_max"] else ("bright" if pred["tilt_mean"] >= ti_t["bright_min"] else "neutral")
        return out

    records = []
    for i, (r, mf, sf) in enumerate(zip(rows, mu_feats, samples)):
        pred = pred_from_feat(mf)
        pl = labels_from_pred(pred, r["labels"]["gender"])
        rec = {"voice": r["voice"], "split": r["split"], "speaker_split": r["speaker_split"],
               "family": r["family"], "variant": r["variant"], "id": r["id"],
               "text": r["text"], "asserted": r["asserted"], "labels": r["labels"],
               "pred_values": pred, "pred_labels": pl,
               "head_labels": head_labels[i],
               "ecapa_mu": D.l2_normalize(mf[:192]).tolist(),
               "ecapa_sample": D.l2_normalize(sf[:192]).tolist(),
               "sigma_norm": float(np.linalg.norm(sigma[i]))}
        records.append(rec)
    # group stats by split/family
    def attr_accuracy(recs, attrs=("register", "range", "energy", "timbre")):
        res = {}
        for a in attrs:
            vals = [r["pred_labels"][a] == r["asserted"][a] for r in recs if a in r["asserted"]]
            res[a] = {"acc": float(np.mean(vals)) if vals else None, "n": len(vals)}
        # gender accuracy using global threshold from predicted F0 means
        fem = [r["pred_values"]["f0_mean"] for r in recs if r["labels"]["gender"] == "female"]
        mal = [r["pred_values"]["f0_mean"] for r in recs if r["labels"]["gender"] == "male"]
        if fem and mal:
            thr = 0.5 * (float(np.mean(fem)) + float(np.mean(mal)))
            ok = [1.0 if (v > thr) == (r["labels"]["gender"] == "female") else 0.0
                  for r in recs for v in [r["pred_values"]["f0_mean"]]]
            auc = float(np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in fem for b in mal]))
            res["gender"] = {"acc": float(np.mean(ok)), "auc": auc, "threshold_hz": thr,
                             "pred_f0_female_mean": float(np.mean(fem)), "pred_f0_male_mean": float(np.mean(mal))}
        means = [res[a]["acc"] for a in attrs if res.get(a, {}).get("acc") is not None]
        res["composite_non_gender"] = float(np.mean(means)) if means else None
        return res

    split_defs = {
        "train_seen_template": lambda r: r["split"] == "train" and r["family"] in D.TRAIN_FAMILIES,
        "train_sparse": lambda r: r["split"] == "train" and r["family"] == "sparse",
        "train_heldout_template": lambda r: r["split"] == "train_heldout",
        "dev": lambda r: r["split"] == "dev",
        "test": lambda r: r["split"] == "test",
        "dev_test": lambda r: r["split"] in ("dev", "test"),
        "dev_test_seen_template": lambda r: r["split"] in ("dev", "test") and r["family"] in D.TRAIN_FAMILIES,
        "dev_test_heldout_template": lambda r: r["split"] in ("dev", "test") and r["family"] in D.HELDOUT_FAMILIES,
        "all_dense": lambda r: r["family"] != "sparse",
    }
    by_split = {name: attr_accuracy([r for r in records if fn(r)]) for name, fn in split_defs.items()}

    def head_accuracy(recs):
        res = {}
        for a in D.ATTRIBUTES:
            vals = [(r["head_labels"] or {}).get(a) == r["asserted"][a] for r in recs if a in r["asserted"]]
            res[a] = {"acc": float(np.mean(vals)) if vals else None, "n": len(vals)}
        return res
    head_by_split = {name: head_accuracy([r for r in records if fn(r)]) for name, fn in split_defs.items()}

    # Spearman: predicted descriptor values vs target voice ref measurements (by split)
    corr = {}
    for name, fn in split_defs.items():
        sub = [r for r in records if fn(r)]
        if len(sub) < 4:
            continue
        c = {}
        for pkey, tkey in [("f0_mean", "f0_mean"), ("f0_std", "f0_std"), ("rms", "rms"),
                           ("tilt_mean", "tilt_mean"), ("syllable_rate", "syllable_rate")]:
            xv = [r["pred_values"][pkey] for r in sub]
            yv = [profiles[r["voice"]]["values"][tkey] for r in sub]
            rho, p = spearman(xv, yv)
            c[pkey] = {"spearman_rho": rho, "p": p}
        # syllable_rate vs target phoneme_rate (pace proxy)
        rho, p = spearman([r["pred_values"]["syllable_rate"] for r in sub],
                          [profiles[r["voice"]]["values"]["phoneme_rate"] for r in sub])
        c["syllable_rate_vs_target_phoneme_rate"] = {"spearman_rho": rho, "p": p}
        corr[name] = c

    # paraphrase consistency at feature level (mu ECAPA cosine across captions of same voice)
    def pair_cos_sets(recs, families=None):
        vals = []
        for v, rs in group_by(recs, "voice").items():
            if families is not None:
                rs = [r for r in rs if r["family"] in families]
            if len(rs) < 2:
                continue
            E = D.l2_normalize(np.stack([r["ecapa_mu"] for r in rs]))
            S = E @ E.T
            iu = np.triu_indices(len(rs), 1)
            vals.extend(S[iu].tolist())
        return float(np.mean(vals)) if vals else None

    eval_caption_keys = {(f, var) for _, f, var in EVAL_CAPTIONS}
    para = {}
    for name, fn in split_defs.items():
        sub = [r for r in records if fn(r) and r["family"] != "sparse"]
        if not sub:
            continue
        entry = {
            "all_captions_cos": pair_cos_sets(sub),
            "heldout_template_captions_cos": pair_cos_sets(sub, set(D.HELDOUT_FAMILIES)),
            "train_template_captions_cos": pair_cos_sets(sub, set(D.TRAIN_FAMILIES)),
            "eval_caption_cos": pair_cos_sets([r for r in sub if (r["family"], r["variant"]) in eval_caption_keys]),
        }
        # attribute spread across a voice's descriptions (predicted values)
        spreads = {}
        for pkey in ["f0_mean", "f0_std", "rms", "tilt_mean", "syllable_rate"]:
            stds = []
            for v, rs in group_by(sub, "voice").items():
                if len(rs) < 2:
                    continue
                stds.append(float(np.std([r["pred_values"][pkey] for r in rs])))
            spreads[pkey] = float(np.mean(stds)) if stds else None
        entry["pred_attr_std_across_captions"] = spreads
        para[name] = entry
    # seed spread at feature level (primary caption)
    _pf, _pv = EVAL_CAPTION_MAP[PRIMARY_CAPTION_ID]
    primary_rows = [r for r in rows if r["family"] == _pf and r["variant"] == _pv]
    p_texts = [r["text"] for r in primary_rows]
    seed_feats = []
    for s in range(4):
        seed_feats.append(model.features_for(p_texts, seeds=[s] * len(p_texts))["features"])
    seed_feats = np.stack(seed_feats, 0)
    seed_ec = D.l2_normalize(seed_feats[:, :, :192].reshape(-1, 192)).reshape(4, len(primary_rows), 192)
    seed_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            seed_pairs.append((seed_ec[i] * seed_ec[j]).sum(-1))
    seed_pairs = np.stack(seed_pairs, 0)
    train_centroids = {v: profiles[v]["ecapa_mean"] for v in train_voices}
    def nearest_train(vec):
        best, bc = None, -2.0
        for t, c in train_centroids.items():
            cs = D.cosine(vec, c)
            if cs > bc:
                best, bc = t, cs
        return best, bc
    mu_ec = D.l2_normalize(mu_feats[:, :192])
    dense_idx = [i for i, r in enumerate(rows) if r["family"] != "sparse"]
    nearest = [nearest_train(e) for e in mu_ec]
    target_cos = [D.cosine(e, profiles[r["voice"]]["ecapa_mean"]) for e, r in zip(mu_ec, rows)]
    train_mask = np.array([r["speaker_split"] == "train" for r in rows])
    nearest_agree_train = float(np.mean([n[0] == r["voice"] for n, r in zip(nearest, rows)
                                        if r["speaker_split"] == "train" and r["family"] != "sparse"]))
    nearest_counts = Counter(n[0] for n in nearest)
    feature_level = {
        "n_descriptions": len(rows),
        "model_arch": model.arch, "z_dim": model.meta.get("z_dim"),
        "attr_accuracy": by_split,
        "attr_head_accuracy": head_by_split,
        "spearman_pred_vs_target": corr,
        "paraphrase_consistency": para,
        "seed_feature_stats": {
            "mean_within_caption_seed_ecapa_cos": float(seed_pairs.mean()),
            "per_voice_mean_seed_cos": {r["voice"]: float(seed_pairs[:, i].mean()) for i, r in enumerate(primary_rows)},
            "std_f0_across_seeds_mean": float(np.std(seed_feats[:, :, 192 + desc_idx["f0_mean"]], 0).mean()),
            "std_phoneme_proxy_syllable_rate_across_seeds_mean": float(np.std(seed_feats[:, :, 192 + desc_idx["syllable_rate"]], 0).mean()),
            "sigma_norm_mean": float(np.linalg.norm(sigma, axis=1).mean()),
            "sigma_norm_by_split": {name: float(np.linalg.norm(sigma[[i for i, r in enumerate(rows) if fn(r)]], axis=1).mean())
                                    for name, fn in split_defs.items()},
            "mean_mu_norm": float(np.linalg.norm(mu, axis=1).mean()),
            "seed_pair_cos_by_voice": {r["voice"]: float(seed_pairs[:, i].mean()) for i, r in enumerate(primary_rows)},
        },
        "mu_identity": {
            "target_cos_mean_all": float(np.mean(target_cos)),
            "target_cos_mean_train": float(np.mean([c for c, m in zip(target_cos, train_mask) if m])),
            "target_cos_mean_dev_test": float(np.mean([c for c, m in zip(target_cos, train_mask) if not m])),
            "nearest_train_cos_mean": float(np.mean([n[1] for n in nearest])),
            "nearest_train_voice_counts": dict(nearest_counts),
            "nearest_train_agrees_with_target_train": nearest_agree_train,
            "n_distinct_nearest_train_voices": len(nearest_counts),
            "top_nearest_train_share": float(max(nearest_counts.values()) / len(nearest)),
            "note": "mu identity stats cover all descriptions including sparse training captions; attr/para stats exclude sparse except the train_sparse row.",
        },
    }
    D.save_json(out_dir / "feature_level.json", feature_level)
    with open(out_dir / "feature_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=D._json_default) + "\n")
    return feature_level


# ---------------------------------------------------------------------------
# Build synthesis plan
# ---------------------------------------------------------------------------


def build_plan(args, profiles, rows, model, direct_model):
    voices = sorted(profiles)
    if args.limit_voices:
        voices = voices[: args.limit_voices]
    voices = [v for v in voices if v in profiles]
    rows_by_key = {(r["voice"], r["family"], r["variant"]): r for r in rows}
    held = D.load_heldout(args.heldout)
    primary_rows = held[: args.sentences]
    secondary_rows = held[: args.secondary]
    train_voices = [v for v in sorted(profiles) if profiles[v]["split"] == "train"]
    stock_map = D.select_stock_baselines(profiles, train_voices, match_metadata=True)
    stock_map_unconstrained = D.select_stock_baselines(profiles, train_voices, match_metadata=False)
    assets = Path(args.assets)
    synth_path = Path(args.synthesis)
    audio_root = Path(args.audio)

    def caption_row(voice, cid):
        for c, fam, var in EVAL_CAPTIONS:
            if c == cid:
                return rows_by_key[(voice, fam, var)]
        raise KeyError(cid)

    def make_item(condition, voice, caption_id, seed, sent_idx, sent, features, feature_source,
                  wav_rel, stock_voice=None, run=None, extra=None):
        rec = {
            "item_id": f"{condition}|{voice}|{caption_id}|s{seed}|{sent['id']}" + (f"|run{run}" if run is not None else ""),
            "condition": condition, "voice": voice, "caption_id": caption_id, "seed": int(seed),
            "sent_idx": int(sent_idx), "phoneme_id": sent["id"], "phonemes": sent["phonemes"],
            "text": sent["text"], "audio_rel": wav_rel, "wav_path": str(audio_root / wav_rel),
            "features": [float(x) for x in features], "feature_source": feature_source,
        }
        if stock_voice is not None:
            rec["stock_voice"] = stock_voice
        if run is not None:
            rec["run"] = int(run)
        if extra:
            rec.update(extra)
        return rec

    items = []
    for voice in voices:
        row = caption_row(voice, PRIMARY_CAPTION_ID)
        # ---- design primary: 20 sentences, seed 0
        out = model.features_for([row["text"]], seeds=[0])
        feat = out["features"][0]
        for si, sent in enumerate(primary_rows):
            rel = f"design/{voice}/{PRIMARY_CAPTION_ID}/s0/{sent['id']}.wav"
            items.append(make_item("design", voice, PRIMARY_CAPTION_ID, 0, si, sent, feat, "design_gaussian",
                                   rel, extra={"family": row["family"], "variant": row["variant"]}))
        # ---- oracle: target true mean rich feature
        ofeat = profiles[voice]["rich_mean"]
        for si, sent in enumerate(secondary_rows):
            rel = f"oracle/{voice}/target/s0/{sent['id']}.wav"
            items.append(make_item("oracle", voice, "target", 0, si, sent, ofeat, "target_mean_rich",
                                   rel, extra={"family": row["family"], "variant": row["variant"]}))
        # ---- stock baseline: nearest metadata-matched train voice
        sv = stock_map[voice]["stock_voice"]
        sfeat = profiles[sv]["rich_mean"]
        for si, sent in enumerate(secondary_rows):
            rel = f"stock/{voice}/{sv}/s0/{sent['id']}.wav"
            items.append(make_item("stock", voice, "stock", 0, si, sent, sfeat, "stock_mean_rich",
                                   rel, stock_voice=sv, extra={"family": row["family"], "variant": row["variant"]}))
        # ---- deterministic conditional mean
        dout = model.features_for([row["text"]], deterministic=True)
        dfeat = dout["features"][0]
        for si, sent in enumerate(secondary_rows):
            rel = f"design_det/{voice}/{PRIMARY_CAPTION_ID}/det/{sent['id']}.wav"
            items.append(make_item("design_det", voice, PRIMARY_CAPTION_ID, 0, si, sent, dfeat, "design_mu",
                                   rel, extra={"family": row["family"], "variant": row["variant"]}))
        # ---- direct arm ablation
        if direct_model is not None:
            dfout = direct_model.features_for([row["text"]], seeds=[0])
            dffeat = dfout["features"][0]
            for si, sent in enumerate(secondary_rows):
                rel = f"design_direct/{voice}/{PRIMARY_CAPTION_ID}/s0/{sent['id']}.wav"
                items.append(make_item("design_direct", voice, PRIMARY_CAPTION_ID, 0, si, sent, dffeat,
                                       "design_direct_gaussian", rel,
                                       extra={"family": row["family"], "variant": row["variant"]}))
        # ---- paraphrase captions (excluding the primary caption, taken from design primary)
        for cid in [c for c in [e[0] for e in EVAL_CAPTIONS] if c != PRIMARY_CAPTION_ID]:
            prow = caption_row(voice, cid)
            pout = model.features_for([prow["text"]], seeds=[0])
            pfeat = pout["features"][0]
            for si, sent in enumerate(secondary_rows):
                rel = f"paraphrase/{voice}/{cid}/s0/{sent['id']}.wav"
                items.append(make_item("paraphrase", voice, cid, 0, si, sent, pfeat, "design_gaussian",
                                       rel, extra={"family": prow["family"], "variant": prow["variant"]}))
        # ---- seed diversity: seeds 1..2 (seed 0 comes from design primary first 5)
        for seed in (1, 2):
            sout = model.features_for([row["text"]], seeds=[seed])
            sfeat2 = sout["features"][0]
            for si, sent in enumerate(secondary_rows):
                rel = f"seed/{voice}/{PRIMARY_CAPTION_ID}/s{seed}/{sent['id']}.wav"
                items.append(make_item("seed", voice, PRIMARY_CAPTION_ID, seed, si, sent, sfeat2,
                                       "design_gaussian", rel,
                                       extra={"family": row["family"], "variant": row["variant"]}))
    # ---- reproducibility: two runs (separate items; workers use independent ONNX sessions)
    for voice in REPRO_VOICES:
        if voice not in profiles:
            continue
        row = caption_row(voice, PRIMARY_CAPTION_ID)
        rfeat = model.features_for([row["text"]], seeds=[0])["features"][0]
        for run in (0, 1):
            for si, sent in enumerate(secondary_rows):
                rel = f"repro/{voice}/{PRIMARY_CAPTION_ID}/s0/run{run}/{sent['id']}.wav"
                items.append(make_item("repro", voice, PRIMARY_CAPTION_ID, 0, si, sent, rfeat,
                                       "design_gaussian", rel, run=run,
                                       extra={"family": row["family"], "variant": row["variant"]}))
    meta = {
        "n_items": len(items), "voices": voices, "primary_rows": [r["id"] for r in primary_rows],
        "secondary_rows": [r["id"] for r in secondary_rows],
        "stock_map": stock_map, "stock_map_unconstrained": stock_map_unconstrained,
        "eval_captions": [c[0] for c in EVAL_CAPTIONS],
        "repro_voices": [v for v in REPRO_VOICES if v in profiles],
        "seed_values": [0, 1, 2],
        "n_sentences_primary": len(primary_rows), "n_sentences_secondary": len(secondary_rows),
        "assets": str(assets), "synthesis": str(synth_path), "audio_root": str(audio_root),
    }
    return items, meta, stock_map, stock_map_unconstrained, rows_by_key


# ---------------------------------------------------------------------------
# Reproducibility checks (fresh ONNX sessions, RNG independence)
# ---------------------------------------------------------------------------


def reproducibility_checks(args, profiles, model, items, audio_root, rows_by_key):
    import onnxruntime as ort
    cfg = json.load(open(Path(args.assets) / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    held = D.load_heldout(args.heldout)[: args.secondary]
    voices = [v for v in REPRO_VOICES if v in profiles]
    row0 = rows_by_key[(voices[0], *EVAL_CAPTION_MAP[PRIMARY_CAPTION_ID])]
    text = row0["text"]
    # 1) same description+seed encoded twice (same process) and after perturbing global RNG
    f_a = model.features_for([text], seeds=[0])["features"][0]
    np.random.seed(11)
    f_b = model.features_for([text], seeds=[0])["features"][0]
    np.random.seed(999)
    _ = np.random.rand(10)
    f_c = model.features_for([text], seeds=[0])["features"][0]
    f_d = model.features_for([text], seeds=[1])["features"][0]
    feat_same = bool(np.array_equal(f_a, f_b) and np.array_equal(f_a, f_c))
    feat_seed_diff = bool(not np.array_equal(f_a, f_d))
    # 2) fresh ONNX sessions, same feature vector and sentence
    synth_path = args.synthesis
    s1 = ort.InferenceSession(str(synth_path), providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(str(synth_path), providers=["CPUExecutionProvider"])
    y1 = D.synthesize_onnx(s1, vocab, held[0]["phonemes"], f_a)
    y2 = D.synthesize_onnx(s2, vocab, held[0]["phonemes"], f_a)
    y1b = D.synthesize_onnx(s1, vocab, held[0]["phonemes"], f_a)
    sha = lambda y: hashlib.sha256(np.asarray(y, dtype=np.float32).tobytes()).hexdigest()
    # 3) deterministic mu vs seed 0
    det = model.features_for([text], deterministic=True)["features"][0]
    y_det = D.synthesize_onnx(s1, vocab, held[0]["phonemes"], det)
    # 4) repro items written by pool
    repro = filt(items, condition="repro")
    pair_diff = []
    for v in voices:
        for si, sent in enumerate(held):
            rel0 = f"repro/{v}/{PRIMARY_CAPTION_ID}/s0/run0/{sent['id']}.wav"
            rel1 = f"repro/{v}/{PRIMARY_CAPTION_ID}/s0/run1/{sent['id']}.wav"
            p0, p1 = audio_root / rel0, audio_root / rel1
            if p0.exists() and p1.exists():
                import soundfile as sf
                a, _ = sf.read(str(p0), dtype="float32")
                b, _ = sf.read(str(p1), dtype="float32")
                pair_diff.append({"voice": v, "sent": sent["id"], "equal": bool(np.array_equal(a, b)),
                                  "max_abs_diff": float(np.max(np.abs(a - b))) if a.shape == b.shape else None,
                                  "len_a": int(len(a)), "len_b": int(len(b))})
    out = {
        "same_description_same_seed_features_bit_identical": feat_same,
        "different_seed_changes_features": feat_seed_diff,
        "feature_max_abs_diff_same_seed": float(np.max(np.abs(f_a - f_b))),
        "feature_max_abs_diff_seed1": float(np.max(np.abs(f_a - f_d))),
        "onnx_same_feature_fresh_sessions_equal": bool(np.array_equal(y1, y2)),
        "onnx_same_feature_repeat_equal": bool(np.array_equal(y1, y1b)),
        "onnx_max_abs_diff_fresh_sessions": float(np.max(np.abs(y1 - y2))) if y1.shape == y2.shape else None,
        "onnx_sha256_fresh_sessions": [sha(y1), sha(y2)],
        "onnx_graph_deterministic": bool(np.array_equal(y1, y2) and np.array_equal(y1, y1b)),
        "deterministic_mu_vs_seed0_feature_max_abs_diff": float(np.max(np.abs(f_a - det))),
        "deterministic_mu_vs_seed0_audio_cos": D.cosine(y1, y_det) if y1.shape == y_det.shape else None,
        "repro_pool_pairs": pair_diff,
        "repro_pool_all_equal": bool(pair_diff and all(p["equal"] for p in pair_diff)),
        "notes": [
            "Seeds control only the feature-space Gaussian draw (numpy default_rng(seed)), not ONNX Runtime.",
            "The synthesis and encoder ONNX graphs are deterministic (no stochastic nodes, no dropout at inference); "
            "the same feature vector + phoneme string therefore yields bit-identical PCM16 audio on the same build.",
            "Different seeds give different feature vectors; seed reproducibility does NOT imply different seeds are identical.",
            "ONNX numerical reproducibility across different CPU/GPU builds or thread counts is not guaranteed and was not tested.",
        ],
    }
    return out


# ---------------------------------------------------------------------------
# Attribute adherence (audio)
# ---------------------------------------------------------------------------


def attribute_eval(args, profiles, rows_by_key, recs, calib_out, out_dir):
    voices = sorted({r["voice"] for r in recs if r["condition"] == "design"})
    secondary = args.secondary
    primary_row = {v: rows_by_key[(v, *EVAL_CAPTION_MAP[PRIMARY_CAPTION_ID])] for v in voices}

    def matched(condition):
        return filt(recs, condition=condition)

    def five(condition):
        return filt(recs, condition=condition, sent_idx=lambda x: x < secondary)

    oracle_means = voice_means(five("oracle"))
    calib = D.calibrate_generated_thresholds(profiles, oracle_means, voices)
    # gender threshold from oracle-generated F0
    of0f = [oracle_means[v]["f0_mean"] for v in voices if profiles[v]["gender"] == "female"]
    of0m = [oracle_means[v]["f0_mean"] for v in voices if profiles[v]["gender"] == "male"]
    gender_thr = float(0.5 * (np.mean(of0f) + np.mean(of0m)))

    def classify(means):
        out = {}
        for v, m in means.items():
            gender = profiles[v]["gender"]
            labels = {
                "register": D.label_from_generated(m["f0_mean"], "register", calib, gender),
                "range": D.label_from_generated(m["f0_std"], "range", calib),
                "pace": D.label_from_generated(m["phoneme_rate"], "pace", calib),
                "energy": D.label_from_generated(m["rms"], "energy", calib),
                "timbre": D.label_from_generated(m["tilt_mean"], "timbre", calib),
                "gender": "female" if m["f0_mean"] > gender_thr else "male",
            }
            out[v] = labels
        return out

    def cond_eval(name, means, sentences_desc):
        labels = classify(means)
        rows = []
        for v in voices:
            asserted = primary_row[v]["asserted"]
            match = {a: labels[v][a] == asserted[a] for a in D.ATTRIBUTES}
            rows.append({"voice": v, "split": profiles[v]["split"], "asserted": asserted,
                         "labels": labels[v], "match": match,
                         "values": {k: means[v][k] for k in ["f0_mean", "f0_std", "phoneme_rate", "rms", "tilt_mean", "syllable_rate"]},
                         "target_values": {k: profiles[v]["values"][k] for k in ["f0_mean", "f0_std", "phoneme_rate", "rms", "tilt_mean", "syllable_rate"]},
                         "oracle_values": {k: oracle_means[v][k] for k in ["f0_mean", "f0_std", "phoneme_rate", "rms", "tilt_mean", "syllable_rate"]}})
        by_split = {}
        for split_name, sel in [("all", lambda v: True), ("train", lambda v: profiles[v]["split"] == "train"),
                                ("dev_test", lambda v: profiles[v]["split"] in ("dev", "test")),
                                ("dev", lambda v: profiles[v]["split"] == "dev"),
                                ("test", lambda v: profiles[v]["split"] == "test")]:
            sub = [r for r in rows if sel(r["voice"])]
            per = {}
            for a in D.ATTRIBUTES:
                per[a] = float(np.mean([r["match"][a] for r in sub])) if sub else None
            per["composite"] = float(np.mean([per[a] for a in D.ATTRIBUTES if per[a] is not None]))
            by_split[split_name] = {"n": len(sub), **per}
        # correlations and MAE
        corr = {}
        for attr, key in TARGET_ATTR_KEYS.items():
            gv = [r["values"][key] for r in rows]
            tv = [r["target_values"][key] for r in rows]
            ov = [r["oracle_values"][key] for r in rows]
            rho_t, p_t = spearman(gv, tv)
            rho_o, p_o = spearman(gv, ov)
            mae_t = float(np.mean(np.abs(np.array(gv) - np.array(tv))))
            baseline_mae = float(np.mean(np.abs(np.array(ov) - np.array(tv))))
            std_t = float(np.std(tv))
            corr[attr] = {"measured_key": key, "spearman_gen_vs_target": rho_t, "p_target": p_t,
                          "spearman_gen_vs_oracle": rho_o, "p_oracle": p_o,
                          "mae_gen_vs_target": mae_t, "mae_oracle_vs_target": baseline_mae,
                          "normalized_mae": mae_t / max(std_t, 1e-9),
                          "target_std": std_t, "gen_std": float(np.std(gv)), "oracle_std": float(np.std(ov))}
        # gender AUC
        fem = [r["values"]["f0_mean"] for r in rows if profiles[r["voice"]]["gender"] == "female"]
        mal = [r["values"]["f0_mean"] for r in rows if profiles[r["voice"]]["gender"] == "male"]
        auc = float(np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in fem for b in mal])) if fem and mal else None
        return {
            "condition": name, "n_sentences_per_voice": sentences_desc,
            "accuracy_by_split": by_split, "correlations": corr,
            "gender_f0_auc": auc, "gender_threshold_hz": gender_thr,
            "gender_f0_means": {"female": float(np.mean(fem)) if fem else None, "male": float(np.mean(mal)) if mal else None},
            "per_voice": rows,
        }

    conditions = {}
    conditions["design"] = cond_eval("design", voice_means(five("design")), secondary)
    conditions["oracle"] = cond_eval("oracle", oracle_means, secondary)
    conditions["stock_nearest"] = cond_eval("stock_nearest", voice_means(five("stock")), secondary)
    conditions["design_det"] = cond_eval("design_det", voice_means(five("design_det")), secondary)
    if filt(recs, condition="design_direct"):
        conditions["design_direct"] = cond_eval("design_direct", voice_means(five("design_direct")), secondary)
    conditions["design_20sent"] = cond_eval("design_20sent", voice_means(matched("design")), args.sentences)

    out = {
        "calibration": calib,
        "calibration_note": "Generated-scale thresholds are quantiles of oracle-generated values (true target features synthesised) matching reference-bin fractions; gender threshold = midpoint of oracle female/male mean F0. Oracle accuracy is a control on how well the continuous model reproduces target attributes when given the true target feature, not a perfect upper bound.",
        "gender_threshold_hz": gender_thr,
        "conditions": conditions,
    }
    D.save_json(out_dir / "attribute_eval.json", out)
    return out


# ---------------------------------------------------------------------------
# Teacher anchors
# ---------------------------------------------------------------------------


def teacher_anchors(profiles):
    voices = sorted(profiles)
    same = []
    for v in voices:
        E = D.l2_normalize(np.stack(profiles[v]["ecapa_per_ref"]))
        S = E @ E.T
        iu = np.triu_indices(len(E), 1)
        same.extend(S[iu].tolist())
    cross = []
    mean_cross = []
    for i in range(len(voices)):
        for j in range(i + 1, len(voices)):
            a = D.l2_normalize(np.stack(profiles[voices[i]]["ecapa_per_ref"]))
            b = D.l2_normalize(np.stack(profiles[voices[j]]["ecapa_per_ref"]))
            M = a @ b.T
            cross.extend(M.reshape(-1).tolist())
            mean_cross.append(D.cosine(profiles[voices[i]]["ecapa_mean"], profiles[voices[j]]["ecapa_mean"]))
    return {
        "teacher_same_voice_cross_sentence_cos": float(np.mean(same)),
        "teacher_cross_voice_ref_cos": float(np.mean(cross)),
        "teacher_cross_voice_centroid_cos": float(np.mean(mean_cross)),
        "n_same_pairs": len(same), "n_cross_pairs": len(cross),
        "note": "SpeechBrain ECAPA on the 5 reference clips per voice (different sentences); teacher voices are Kokoro-82M stock voices.",
    }


# ---------------------------------------------------------------------------
# Paraphrase consistency (audio)
# ---------------------------------------------------------------------------


def paraphrase_eval(args, profiles, rows_by_key, recs, ecapa, anchors, out_dir):
    voices = sorted({r["voice"] for r in recs if r["condition"] == "design"})
    secondary = args.secondary
    by = {(r["condition"], r["voice"], r["caption_id"], r["sent_idx"]): r for r in recs}
    # primary caption (F6_v0) -> design primary (sent_idx 0..4); others -> paraphrase condition
    def get_rec(voice, cid, sent_idx):
        if cid == PRIMARY_CAPTION_ID:
            return by.get(("design", voice, cid, sent_idx))
        return by.get(("paraphrase", voice, cid, sent_idx))

    cids = [c[0] for c in EVAL_CAPTIONS]
    pair_types = {}
    pair_sims = []
    missing = 0
    for v in voices:
        for si in range(secondary):
            vecs = {}
            for cid in cids:
                r = get_rec(v, cid, si)
                if r is None:
                    missing += 1
                    continue
                vecs[cid] = ecapa.get(r["item_id"])
            for i in range(len(cids)):
                for j in range(i + 1, len(cids)):
                    a, b = cids[i], cids[j]
                    if a not in vecs or b not in vecs:
                        continue
                    cs = D.cosine(vecs[a], vecs[b])
                    if a in HELDOUT_CAPTION_IDS or b in HELDOUT_CAPTION_IDS:
                        ptype = "heldout_template_vs_seen"
                    elif {a, b} == {"F4_v0", "F4_v1"}:
                        ptype = "within_contrast_family_seen"
                    else:
                        ptype = "seen_template_pair"
                    pair_types.setdefault(ptype, []).append(cs)
                    pair_sims.append({"voice": v, "sent_idx": si, "a": a, "b": b, "type": ptype, "cos": cs})
    # cross-voice floor: same caption + same sentence, different target voices
    cross = []
    for cid in cids:
        for si in range(secondary):
            vs = []
            for v in voices:
                r = get_rec(v, cid, si)
                if r is not None:
                    vs.append((v, ecapa.get(r["item_id"])))
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    cross.append(D.cosine(vs[i][1], vs[j][1]))
    # caption-mean level: per voice mean ECAPA (over 5 sentences) per caption
    cap_mean_cos = []
    for v in voices:
        means = {}
        for cid in cids:
            rs = [get_rec(v, cid, si) for si in range(secondary)]
            rs = [r for r in rs if r is not None]
            if rs:
                means[cid] = D.l2_normalize(np.stack([ecapa[r["item_id"]] for r in rs]).mean(0))
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                if cids[i] in means and cids[j] in means:
                    cap_mean_cos.append(D.cosine(means[cids[i]], means[cids[j]]))

    # attribute stability across the 5 paraphrases (5-sentence means)
    attr_stab = {k: [] for k in ["f0_mean", "f0_std", "phoneme_rate", "rms", "tilt_mean", "syllable_rate"]}
    for v in voices:
        for k in attr_stab:
            vals = []
            for cid in cids:
                rs = [get_rec(v, cid, si) for si in range(secondary)]
                rs = [r for r in rs if r is not None]
                if rs:
                    vals.append(float(np.mean([r[k] for r in rs])))
            if len(vals) >= 2:
                attr_stab[k].append(float(np.std(vals)))
    # target label adherence per paraphrase
    labels_by_caption = {}
    for cid in cids:
        rows_c = []
        for v in voices:
            row = rows_by_key[(v, "contrast" if cid in ("F4_v0", "F4_v1") else ("stack" if cid == "S_stack_v0" else ("brief" if cid == "F5_v0" else "flowing")),
                               int(cid.split("_v")[1]))]
            rows_c.append(row)
        labels_by_caption[cid] = rows_c

    norm = lambda x: (x - anchors["teacher_cross_voice_ref_cos"]) / (
        anchors["teacher_same_voice_cross_sentence_cos"] - anchors["teacher_cross_voice_ref_cos"])
    out = {
        "captions": cids,
        "n_missing_clips": missing,
        "same_voice_paraphrase_cos_all_pairs": float(np.mean([p["cos"] for p in pair_sims])) if pair_sims else None,
        "same_voice_paraphrase_cos_all_pairs_normalized": float(norm(np.mean([p["cos"] for p in pair_sims]))) if pair_sims else None,
        "by_pair_type": {k: {"n_pairs": len(v), "mean_cos": float(np.mean(v)),
                             "normalized": float(norm(np.mean(v)))} for k, v in pair_types.items()},
        "caption_mean_paraphrase_cos": float(np.mean(cap_mean_cos)) if cap_mean_cos else None,
        "caption_mean_paraphrase_cos_normalized": float(norm(np.mean(cap_mean_cos))) if cap_mean_cos else None,
        "cross_voice_same_caption_sentence_cos": float(np.mean(cross)) if cross else None,
        "teacher_anchors": anchors,
        "attribute_std_across_paraphrases_mean": {k: float(np.mean(v)) for k, v in attr_stab.items()},
        "target_attr_std_across_voices": {k: float(np.std([profiles[v]["values"][k] for v in voices]))
                                          for k in attr_stab},
        "note": "Same-voice paraphrase pairs use the same 5 heldout sentences. Captions: F6_v0 is the held-out `flowing` template (also the primary caption), F4_v0/F4_v1/F5_v0/S_stack_v0 are seen training templates. F6_v0 clips come from the design primary set first 5 sentences.",
    }
    D.save_json(out_dir / "paraphrase_eval.json", out)
    return out


# ---------------------------------------------------------------------------
# Seed diversity (audio)
# ---------------------------------------------------------------------------


def seed_eval(args, profiles, rows_by_key, recs, ecapa, anchors, calib, out_dir):
    voices = sorted({r["voice"] for r in recs if r["condition"] == "design"})
    secondary = args.secondary
    seeds = [0, 1, 2]
    # seed 0 from design primary first 5; seeds 1..2 from seed condition
    def get_rec(voice, seed, si):
        if seed == 0:
            return next((r for r in recs if r["condition"] == "design" and r["voice"] == voice and r["sent_idx"] == si), None)
        return next((r for r in recs if r["condition"] == "seed" and r["voice"] == voice and r["seed"] == seed and r["sent_idx"] == si), None)

    # Build [voice][seed] list of records
    table = {}
    missing = 0
    for v in voices:
        for s in seeds:
            rs = []
            for si in range(secondary):
                r = get_rec(v, s, si)
                if r is None:
                    missing += 1
                else:
                    rs.append(r)
            table[(v, s)] = rs
    # per-voice per-seed means
    seed_means = {v: {s: {"attrs": mean_attrs(table[(v, s)]) if table[(v, s)] else None,
                          "ecapa": D.l2_normalize(np.stack([ecapa[r["item_id"]] for r in table[(v, s)]]).mean(0)) if table[(v, s)] else None}
                       for s in seeds} for v in voices}
    # within-voice seed pairwise ECAPA cosine (same sentence) and voice-mean level
    within = []
    per_voice_seed_cos = {}
    for v in voices:
        vals = []
        for si in range(secondary):
            vecs = [ecapa[table[(v, s)][si]["item_id"]] for s in seeds if len(table[(v, s)]) > si]
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    vals.append(D.cosine(vecs[i], vecs[j]))
        if vals:
            per_voice_seed_cos[v] = float(np.mean(vals))
            within.extend(vals)
    # voice-mean level pairwise
    mean_pairs = []
    for v in voices:
        vecs = [seed_means[v][s]["ecapa"] for s in seeds if seed_means[v][s]["ecapa"] is not None]
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                mean_pairs.append(D.cosine(vecs[i], vecs[j]))
    # cross-voice same seed
    cross = []
    for s in seeds:
        for si in range(secondary):
            vs = [ecapa[table[(v, s)][si]["item_id"]] for v in voices if len(table[(v, s)]) > si]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    cross.append(D.cosine(vs[i], vs[j]))
    # attribute spread across seeds (per voice mean over 5 sentences)
    attr_stab = {k: [] for k in ["f0_mean", "f0_std", "phoneme_rate", "rms", "tilt_mean"]}
    for v in voices:
        for k in attr_stab:
            vals = [seed_means[v][s]["attrs"][k] for s in seeds if seed_means[v][s]["attrs"] is not None]
            if len(vals) >= 2:
                attr_stab[k].append(float(np.std(vals)))
    # attribute adherence per seed / in-range rate
    row = {v: rows_by_key[(v, *EVAL_CAPTION_MAP[PRIMARY_CAPTION_ID])] for v in voices}
    in_range = {a: [] for a in D.ATTRIBUTES}
    per_seed_acc = {s: {a: [] for a in D.ATTRIBUTES} for s in seeds}
    for v in voices:
        for s in seeds:
            m = seed_means[v][s]["attrs"]
            if m is None:
                continue
            gen = {
                "register": D.label_from_generated(m["f0_mean"], "register", calib, profiles[v]["gender"]),
                "range": D.label_from_generated(m["f0_std"], "range", calib),
                "pace": D.label_from_generated(m["phoneme_rate"], "pace", calib),
                "energy": D.label_from_generated(m["rms"], "energy", calib),
                "timbre": D.label_from_generated(m["tilt_mean"], "timbre", calib),
            }
            for a, lab in gen.items():
                ok = lab == row[v]["asserted"][a]
                in_range[a].append(ok)
                per_seed_acc[s][a].append(ok)
    # cluster / collapse analysis on 112 instances
    instance_ids = [(v, s) for v in voices for s in seeds if seed_means[v][s]["ecapa"] is not None]
    inst_E = np.stack([seed_means[v][s]["ecapa"] for v, s in instance_ids])
    cluster = {thr: D.cluster_count(inst_E, thr) for thr in (0.3, 0.5, 0.7)}
    train_voices = [v for v in voices if profiles[v]["split"] == "train"]
    train_cent = {t: profiles[t]["ecapa_mean"] for t in train_voices}
    def nearest_train(vec):
        best, bc = None, -2.0
        for t, c in train_cent.items():
            cs = D.cosine(vec, c)
            if cs > bc:
                best, bc = t, cs
        return best, bc
    nearest = [nearest_train(e) for e in inst_E]
    nearest_counts = Counter(n[0] for n in nearest)
    nearest_agree_train = float(np.mean([n[0] == v for n, (v, s) in zip(nearest, instance_ids) if profiles[v]["split"] == "train"])) if any(profiles[v]["split"] == "train" for v, s in instance_ids) else None
    # per-voice seed clusters (4 seeds, mean-level)
    per_voice_clusters = {}
    for v in voices:
        vecs = [seed_means[v][s]["ecapa"] for s in seeds if seed_means[v][s]["ecapa"] is not None]
        per_voice_clusters[v] = D.cluster_count(np.stack(vecs), 0.5) if len(vecs) >= 2 else 1
    # seed0 vs seed spread comparison
    norm = lambda x: (x - anchors["teacher_cross_voice_ref_cos"]) / (
        anchors["teacher_same_voice_cross_sentence_cos"] - anchors["teacher_cross_voice_ref_cos"])
    out = {
        "n_instances": len(instance_ids), "n_missing_clips": missing,
        "within_voice_seed_ecapa_cos_mean": float(np.mean(within)) if within else None,
        "within_voice_seed_ecapa_cos_normalized": float(norm(np.mean(within))) if within else None,
        "within_voice_seed_ecapa_cos_per_voice": per_voice_seed_cos,
        "voice_mean_seed_pair_cos": float(np.mean(mean_pairs)) if mean_pairs else None,
        "cross_voice_same_seed_ecapa_cos_mean": float(np.mean(cross)) if cross else None,
        "attribute_std_across_seeds_mean": {k: float(np.mean(v)) for k, v in attr_stab.items()},
        "target_attr_std_across_voices": {k: float(np.std([profiles[v]["values"][k] for v in voices])) for k in attr_stab},
        "in_range_rate_across_seeds": {a: {"rate": float(np.mean(v)), "n": len(v)} for a, v in in_range.items()},
        "in_range_composite": float(np.mean([np.mean(v) for v in in_range.values()])),
        "per_seed_accuracy": {str(s): {a: float(np.mean(per_seed_acc[s][a])) for a in D.ATTRIBUTES} for s in seeds},
        "clusters": {
            "n_instances": len(inst_E), "cluster_count_by_threshold": cluster,
            "effective_rank": D.effective_rank(inst_E),
            "pairwise_cos_mean": float(np.mean(D.pairwise_cosine(inst_E)[np.triu_indices(len(inst_E), 1)])),
            "nearest_train_voice_counts": dict(nearest_counts),
            "n_distinct_nearest_train_voices": len(nearest_counts),
            "nearest_train_agrees_with_target_train": nearest_agree_train,
            "per_voice_seed_clusters_at_0.5": per_voice_clusters,
            "fraction_voices_with_multiple_seed_clusters": float(np.mean([c > 1 for c in per_voice_clusters.values()])),
        },
        "teacher_anchors": anchors,
        "note": "Seeds 0-2 use the same primary caption (F6_v0) and the same 5 heldout sentences; seed 0 comes from the design primary set. Cluster count = connected components at the stated ECAPA cosine threshold.",
    }
    D.save_json(out_dir / "seed_eval.json", out)
    return out


# ---------------------------------------------------------------------------
# Novelty vs stock selection, clusters, identity
# ---------------------------------------------------------------------------


def novelty_eval(args, profiles, rows_by_key, recs, ecapa, anchors, attribute_out, out_dir):
    voices = sorted({r["voice"] for r in recs if r["condition"] == "design"})
    secondary = args.secondary
    train_voices = [v for v in voices if profiles[v]["split"] == "train"]
    train_cent = {t: profiles[t]["ecapa_mean"] for t in train_voices}
    target_cent = {v: profiles[v]["ecapa_mean"] for v in voices}

    def nearest_train(vec):
        best, bc = None, -2.0
        for t, c in train_cent.items():
            cs = D.cosine(vec, c)
            if cs > bc:
                best, bc = t, cs
        return best, bc

    conds = {
        "design_20sent": filt(recs, condition="design"),
        "design_5sent": filt(recs, condition="design", sent_idx=lambda x: x < secondary),
        "oracle": filt(recs, condition="oracle"),
        "stock_nearest": filt(recs, condition="stock"),
        "design_det": filt(recs, condition="design_det"),
    }
    if filt(recs, condition="design_direct"):
        conds["design_direct"] = filt(recs, condition="design_direct")
    out = {"conditions": {}}
    for name, rs in conds.items():
        V = voice_ecapa(rs, ecapa)
        keys = [v for v in voices if v in V]
        E = np.stack([V[v] for v in keys])
        same_target = {v: D.cosine(V[v], target_cent[v]) for v in keys}
        nearest = {v: nearest_train(V[v]) for v in keys}
        nearest_cos = [nearest[v][1] for v in keys]
        nearest_counts = Counter(nearest[v][0] for v in keys)
        pair_cos, _ = pair_mean_cos({v: V[v] for v in keys})
        S = D.pairwise_cosine(E)
        iu = np.triu_indices(len(keys), 1)
        clusters = {str(thr): D.cluster_count(E, thr) for thr in (0.3, 0.5, 0.7)}
        tr = [v for v in keys if profiles[v]["split"] == "train"]
        dv = [v for v in keys if profiles[v]["split"] in ("dev", "test")]
        acc = attribute_out["conditions"].get(
            {"design_20sent": "design_20sent", "design_5sent": "design", "oracle": "oracle",
             "stock_nearest": "stock_nearest", "design_det": "design_det", "design_direct": "design_direct"}[name],
            {}).get("accuracy_by_split", {})
        out["conditions"][name] = {
            "n_voices": len(keys),
            "identity_to_target_mean": float(np.mean(list(same_target.values()))),
            "identity_to_target_train": float(np.mean([same_target[v] for v in tr])) if tr else None,
            "identity_to_target_dev_test": float(np.mean([same_target[v] for v in dv])) if dv else None,
            "nearest_train_cos_mean": float(np.mean(nearest_cos)),
            "novelty_1_minus_nearest_train_cos": float(1.0 - np.mean(nearest_cos)),
            "nearest_train_cos_train": float(np.mean([nearest[v][1] for v in tr])) if tr else None,
            "nearest_train_cos_dev_test": float(np.mean([nearest[v][1] for v in dv])) if dv else None,
            "nearest_train_voice_counts": dict(nearest_counts),
            "n_distinct_nearest_train_voices": len(nearest_counts),
            "top_nearest_train_share": float(max(nearest_counts.values()) / len(keys)),
            "nearest_train_is_intended_target_train": float(np.mean([nearest[v][0] == v for v in tr])) if tr else None,
            "pairwise_voice_cos_mean": pair_cos,
            "effective_rank": D.effective_rank(E),
            "cluster_count_by_threshold": clusters,
            "attribute_composite_accuracy": {k: v.get("composite") for k, v in acc.items()},
        }
        out["conditions"][name]["per_voice"] = {
            v: {"identity_to_target": same_target[v], "nearest_train_voice": nearest[v][0],
                "nearest_train_cos": nearest[v][1], "split": profiles[v]["split"]} for v in keys}
    # teacher and stock reference diversity
    teacher_E = np.stack([target_cent[v] for v in voices])
    out["reference"] = {
        "teacher_target_voice_centroids": {
            "pairwise_cos_mean": pair_mean_cos({v: target_cent[v] for v in voices})[0],
            "effective_rank": D.effective_rank(teacher_E),
            "cluster_count_by_threshold": {str(thr): D.cluster_count(teacher_E, thr) for thr in (0.3, 0.5, 0.7)},
        },
        "stock_selected_voices": {
            "n_unique_stock_voices": len({out["conditions"]["stock_nearest"]["per_voice"][v]["nearest_train_voice"] for v in voices}),
            "selection": {v: out["conditions"]["stock_nearest"]["per_voice"][v]["nearest_train_voice"] for v in voices},
        },
        "teacher_anchors": anchors,
    }
    D.save_json(out_dir / "novelty_eval.json", out)
    return out


# ---------------------------------------------------------------------------
# Failure examples
# ---------------------------------------------------------------------------


def failure_examples(profiles, rows_by_key, attribute_out, paraphrase_out, seed_out, novelty_out):
    voices = sorted(profiles)
    prim = attribute_out["conditions"]["design"]
    rows = []
    for v in voices:
        r = next(x for x in prim["per_voice"] if x["voice"] == v)
        misses = [a for a in D.ATTRIBUTES if not r["match"][a]]
        rows.append({"voice": v, "split": profiles[v]["split"], "n_mismatch": len(misses),
                     "mismatched_attributes": misses,
                     "asserted": r["asserted"], "generated_labels": r["labels"],
                     "target_values": r["target_values"], "generated_values": r["values"],
                     "description": rows_by_key[(v, *EVAL_CAPTION_MAP[PRIMARY_CAPTION_ID])]["text"]})
    rows.sort(key=lambda x: (-x["n_mismatch"], x["voice"]))
    # voices where stock baseline matches more attributes than design
    stock = {r["voice"]: r for r in attribute_out["conditions"]["stock_nearest"]["per_voice"]}
    design = {r["voice"]: r for r in prim["per_voice"]}
    stock_wins = []
    for v in voices:
        dm = sum(design[v]["match"].values())
        sm = sum(stock[v]["match"].values())
        if sm > dm:
            stock_wins.append({"voice": v, "split": profiles[v]["split"],
                               "design_matches": dm, "stock_matches": sm,
                               "design_labels": design[v]["labels"],
                               "stock_labels": stock[v]["labels"],
                               "asserted": design[v]["asserted"],
                               "description": rows_by_key[(v, *EVAL_CAPTION_MAP[PRIMARY_CAPTION_ID])]["text"]})
    pv = paraphrase_out["within_voice_seed_ecapa_cos_per_voice"] if "within_voice_seed_ecapa_cos_per_voice" in paraphrase_out else None
    seed_cos = seed_out["within_voice_seed_ecapa_cos_per_voice"]
    worst_para = sorted(
        [{"voice": v, "mean_seed_ecapa_cos": c} for v, c in seed_cos.items()],
        key=lambda x: -x["mean_seed_ecapa_cos"])[:5] if seed_cos else []
    # seed in-range failures
    seed_fail = []
    for v in voices:
        acc = seed_out["in_range_rate_across_seeds"]
        seed_fail.append({"voice": v, "split": profiles[v]["split"],
                          "seed_pair_cos": seed_cos.get(v)})
    return {
        "worst_attribute_mismatches_design": rows[:10],
        "voices_where_stock_beats_design": sorted(stock_wins, key=lambda x: -(x["stock_matches"] - x["design_matches"])),
        "highest_seed_collapse_voices": worst_para,
        "note": "Attribute mismatch counts are over 7 asserted attributes of the primary held-out caption F6_v0 (flowing template; 5-sentence matched audio means for design).",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--heldout", default="/app/vendor/paradee/training/data/heldout_200.jsonl")
    ap.add_argument("--data", default="/data/runs/design/data")
    ap.add_argument("--model", default="/data/runs/design/model.pt")
    ap.add_argument("--direct-model", default="")
    ap.add_argument("--assets", default="/data/assets/paradee_v13")
    ap.add_argument("--synthesis", default="/data/models/continuous_pilot/synthesis_int8.onnx")
    ap.add_argument("--out", default="/data/runs/design/eval")
    ap.add_argument("--audio", default="/data/runs/design/audio")
    ap.add_argument("--ecapa-cache", default="/data/runs/baseline_eval/cache/ecapa")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sentences", type=int, default=20)
    ap.add_argument("--secondary", type=int, default=5)
    ap.add_argument("--limit-voices", type=int, default=0)
    ap.add_argument("--skip-audio", action="store_true")
    ap.add_argument("--feature-only", action="store_true")
    ap.add_argument("--skip-feature", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--stage", default="all", choices=["all", "feature", "synth", "analyze"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t_start = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_root = Path(args.audio)
    audio_root.mkdir(parents=True, exist_ok=True)

    rf, rd, split, held = D.load_reference_assets(args.corpus, args.heldout)
    profiles = D.build_voice_profiles(rf, rd, split, held)
    rows = [json.loads(l) for l in open(Path(args.data) / "descriptions.jsonl", encoding="utf-8")]
    model = D.DesignModel.load(args.model)
    direct_model = D.DesignModel.load(args.direct_model) if args.direct_model and Path(args.direct_model).exists() else None
    log(f"loaded model arch={model.arch} z_dim={model.meta.get('z_dim')} best_step={model.meta.get('best_step')} | "
        f"voices={len(profiles)} descriptions={len(rows)} direct={'yes' if direct_model else 'no'}")

    items, meta, stock_map, stock_map_unc, rows_by_key = build_plan(args, profiles, rows, model, direct_model)
    D.save_json(out_dir / "plan_meta.json", meta)
    with open(out_dir / "items_manifest.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            it2 = {k: v for k, v in it.items() if k not in ("features", "phonemes")}
            f.write(json.dumps(it2, ensure_ascii=False, default=D._json_default) + "\n")
    feats = {it["item_id"]: np.asarray(it["features"], dtype=np.float32) for it in items}
    np.savez_compressed(out_dir / "item_features.npz", item_ids=np.array(list(feats)),
                        features=np.stack([feats[k] for k in feats]))
    log(f"plan: {len(items)} clips ({len({it['condition'] for it in items})} conditions)")

    # ---------------- feature-level (no audio) ---------------------------
    feature_level = None
    if args.stage in ("all", "feature") and not args.skip_audio:
        if args.skip_feature and (out_dir / "feature_level.json").exists():
            feature_level = json.load(open(out_dir / "feature_level.json", encoding="utf-8"))
            log("feature-level reused from feature_level.json")
        else:
            feature_level = evaluate_feature_level(args, profiles, rows, rd, model, stock_map, out_dir)
        log(f"feature-level done: dev+test seen-template attr acc "
            f"{feature_level['attr_accuracy']['dev_test_seen_template']['composite_non_gender']:.3f} "
            f"heldout-template {feature_level['attr_accuracy']['dev_test_heldout_template']['composite_non_gender']:.3f} "
            f"train_seen {feature_level['attr_accuracy']['train_seen_template']['composite_non_gender']:.3f}")
    if args.feature_only or args.skip_audio:
        log("feature-only/skip-audio: stopping after feature-level evaluation")
        D.save_json(out_dir / "run_summary.json", {"feature_level_only": True, "elapsed_s": round(time.time() - t_start, 1)})
        return

    # ---------------- synthesis + measurement ----------------------------
    rec_path = out_dir / "measurements.jsonl"
    if args.clean:
        for _p in (rec_path, out_dir / "embeddings.npz"):
            if _p.exists():
                _p.unlink()
                log(f"cleaned {_p}")
    recs = []
    if args.stage in ("all", "synth"):
        if rec_path.exists() and args.stage == "synth":
            log("measurements.jsonl exists; reusing (delete to resynth)")
        if not rec_path.exists():
            log(f"synthesising + measuring {len(items)} clips with {args.workers} workers...")
            chunks = [items[i::args.workers] for i in range(args.workers)]
            chunks = [c for c in chunks if c]
            ctx = mp.get_context("fork")
            t0 = time.time()
            with ctx.Pool(processes=args.workers, initializer=_worker_init,
                          initargs=(args.synthesis, str(Path(args.assets) / "config.json"), 1)) as pool:
                done = 0
                with open(rec_path, "w", encoding="utf-8") as f:
                    for part in pool.imap_unordered(_worker_run, chunks, chunksize=8):
                        for r in part:
                            f.write(json.dumps(r, ensure_ascii=False, default=D._json_default) + "\n")
                        done += len(part)
                        if done % 200 < len(part):
                            log(f"  synth/measure {done}/{len(items)} ({time.time() - t0:.0f}s)")
                        f.flush()
            log(f"synthesis+measurement done in {time.time() - t0:.0f}s")
        recs = [json.loads(l) for l in open(rec_path, encoding="utf-8")]
        log(f"loaded {len(recs)} measurement records")
        # ECAPA on all generated clips
        ecapa_path = out_dir / "embeddings.npz"
        if not ecapa_path.exists():
            import torch
            from paradee_voice.eval_metrics import EcapaEncoder
            device = "cuda" if torch.cuda.is_available() else "cpu"
            log(f"computing ECAPA embeddings on {device} (cache {args.ecapa_cache})...")
            enc = EcapaEncoder(device=device, savedir=args.ecapa_cache)
            ec_recs = [r for r in recs if r["condition"] != "repro"]
            paths = [str(audio_root / r["audio_rel"]) for r in ec_recs]
            ids = [r["item_id"] for r in ec_recs]
            embs = []
            t0 = time.time()
            step = 64
            for i in range(0, len(paths), step):
                embs.append(enc.embed_arrays([__import__("soundfile").read(p, dtype="float32")[0] for p in paths[i:i + step]], sr=24000, batch_size=step))
                if (i // step) % 4 == 0:
                    log(f"  ecapa {min(i + step, len(paths))}/{len(paths)} ({time.time() - t0:.0f}s)")
            E = np.concatenate(embs, axis=0).astype(np.float32)
            np.savez_compressed(ecapa_path, item_ids=np.array(ids), embeddings=E)
            log(f"ECAPA done in {time.time() - t0:.0f}s")
    else:
        recs = [json.loads(l) for l in open(rec_path, encoding="utf-8")]

    # ---------------- analyze --------------------------------------------
    ecapa = ecapa_loader(str(out_dir / "embeddings.npz"))
    anchors = teacher_anchors(profiles)
    D.save_json(out_dir / "teacher_anchors.json", anchors)
    log(f"teacher anchors: same={anchors['teacher_same_voice_cross_sentence_cos']:.3f} "
        f"cross={anchors['teacher_cross_voice_ref_cos']:.3f}")
    attribute_out = attribute_eval(args, profiles, rows_by_key, recs, None, out_dir)
    log("attribute eval done")
    para_out = paraphrase_eval(args, profiles, rows_by_key, recs, ecapa, anchors, out_dir)
    log(f"paraphrase eval done: same-voice cos {para_out['same_voice_paraphrase_cos_all_pairs']:.3f}")
    seed_out = seed_eval(args, profiles, rows_by_key, recs, ecapa, anchors, attribute_out["calibration"], out_dir)
    log(f"seed eval done: within-voice seed cos {seed_out['within_voice_seed_ecapa_cos_mean']:.3f} "
        f"clusters@0.5 {seed_out['clusters']['cluster_count_by_threshold']['0.5']}/{seed_out['n_instances']}")
    novelty_out = novelty_eval(args, profiles, rows_by_key, recs, ecapa, anchors, attribute_out, out_dir)
    log("novelty eval done")
    repro = reproducibility_checks(args, profiles, model, items, audio_root, rows_by_key)
    D.save_json(out_dir / "reproducibility.json", repro)
    log(f"reproducibility: feature bit-identical={repro['same_description_same_seed_features_bit_identical']} "
        f"onnx deterministic={repro['onnx_graph_deterministic']} pool equal={repro['repro_pool_all_equal']}")
    fails = failure_examples(profiles, rows_by_key, attribute_out, para_out, seed_out, novelty_out)
    D.save_json(out_dir / "failure_examples.json", fails)

    # audio sanity
    sanity = {}
    for cond in sorted({r["condition"] for r in recs}):
        rs = filt(recs, condition=cond)
        sanity[cond] = {
            "n_clips": len(rs),
            "duration_s_mean": float(np.mean([r["duration_s"] for r in rs])),
            "phoneme_rate_mean": float(np.mean([r["phoneme_rate"] for r in rs])),
            "silent_clips": int(sum(bool(r["silent"]) for r in rs)),
            "nonfinite_clips": int(sum(bool(r["nonfinite"]) for r in rs)),
            "clipping_frac_max": float(max(r["clipping_frac"] for r in rs)),
            "peak_dbfs_mean": float(np.mean([r["peak_dbfs"] for r in rs])),
            "rms_dbfs_mean": float(np.mean([r["rms_dbfs"] for r in rs])),
        }
    # duration ratio design/oracle per voice
    dur_design = {v: np.mean([r["duration_s"] for r in filt(recs, condition="design", voice=v, sent_idx=lambda x: x < args.secondary)]) for v in meta["voices"]}
    dur_oracle = {v: np.mean([r["duration_s"] for r in filt(recs, condition="oracle", voice=v)]) for v in meta["voices"]}
    sanity["duration_ratio_design_oracle"] = {"mean": float(np.mean([dur_design[v] / dur_oracle[v] for v in meta["voices"]])),
                                              "per_voice": {v: float(dur_design[v] / dur_oracle[v]) for v in meta["voices"]}}
    D.save_json(out_dir / "audio_sanity.json", sanity)

    # model/training metadata
    report = {
        "schema": "paradee-voice/design-eval/v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {k: v for k, v in vars(args).items()},
        "model": {"arch": model.arch, "z_dim": model.meta.get("z_dim"), "best_step": model.meta.get("best_step"),
                  "dev_eval": model.meta.get("dev_eval"), "train_meta": {k: v for k, v in model.meta.items() if k not in ("dev_eval",)},
                  "param_count": int(sum(p.numel() for p in model.encoder.parameters()))},
        "direct_model": None if direct_model is None else {"arch": direct_model.arch, "z_dim": direct_model.meta.get("z_dim"),
                                                           "best_step": direct_model.meta.get("best_step")},
        "plan": {k: v for k, v in meta.items() if k not in ("stock_map",)},
        "stock_selection": {v: {"stock_voice": stock_map[v]["stock_voice"], "distance": stock_map[v]["distance"]} for v in stock_map},
        "stock_selection_unconstrained": {v: stock_map_unc[v]["stock_voice"] for v in stock_map_unc},
        "feature_level_file": "feature_level.json",
        "attribute_eval": attribute_out,
        "paraphrase_eval": para_out,
        "seed_eval": seed_out,
        "novelty_eval": novelty_out,
        "reproducibility": repro,
        "failure_examples": fails,
        "audio_sanity": sanity,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    D.save_json(out_dir / "report.json", report)
    log(f"wrote {out_dir / 'report.json'} in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
