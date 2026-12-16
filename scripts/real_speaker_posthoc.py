#!/usr/bin/env python3
"""Post-hoc calibration of the real-speaker probe: gender-matched floors.

Reads ``eval/embeddings_<encoder>.npz`` + probe manifests and computes, for the
real unseen speakers and the synthetic Kokoro control:

* same-speaker vs opposite-gender and same-gender different-speaker floors,
  separately for the real anchors, the generated clips and the Kokoro teacher;
* trial-anchor summaries calibrated only against same-gender speakers, and the
  generated P(same) / threshold pass rates under that stricter calibration;
* per-speaker normalized similarity against both the all-other and the
  same-gender cross-speaker floor (0 = cross-speaker mean, 1 = same-speaker
  anchor mean);
* encoder agreement on the per-speaker normalized scores.

Writes ``eval/posthoc_same_gender.json``.

  python3 scripts/real_speaker_posthoc.py --root results/real_speaker_probe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def cos(a, b):
    return float(np.dot(a, b))


def norm_sim(raw, same_mean, diff_mean):
    d = same_mean - diff_mean
    return float((raw - diff_mean) / d) if abs(d) > 1e-9 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/real_speaker_probe")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "eval/posthoc_same_gender.json"
    prov = json.loads((root / "data/dataset_provenance.json").read_text())
    gender = {s["speaker_id"]: s["gender"] for s in prov["speakers"]}
    voices = [v["voice"] for v in prov["synthetic_control"]["voices"]]
    vgender = {v: ("F" if v[1] == "f" else "M") for v in voices}
    targs = [json.loads(l) for l in open(root / "data/heldout_targets.jsonl") if l.strip()]
    anchors = [json.loads(l) for l in open(root / "data/real_anchor_manifest.jsonl") if l.strip()]

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from paradee_voice import eval_metrics as em

    res: dict = {"real": {}, "synthetic": {}, "definition": {
        "same_gender_floor": "cosine to references of other speakers sharing the target gender; "
                            "for synthetic voices, Kokoro voice prefix af/bf=F, am/bm=M",
        "normalized_similarity": "(raw - cross_mean) / (same_speaker_mean - cross_mean); 0 = cross-speaker mean, 1 = same-speaker mean",
    }}

    for enc in ("ecapa", "wavlm"):
        z = np.load(root / f"eval/embeddings_{enc}.npz", allow_pickle=True)
        E = {str(i): e for i, e in zip(z["ids"], z["emb"])}

        # ---------------- real speakers
        rp: dict = {"per_speaker": {}}
        gen_same_all, gen_sameg_all, gen_oppg_all = [], [], []
        anc_same_all, anc_sameg_all, anc_oppg_all = [], [], []
        for sid in gender:
            R = E[f"ref/{sid}/ref_main"]
            A = [E[f"anchor/{sid}/{a['id']}"] for a in anchors if a["speaker_id"] == sid]
            G = [E[f"real/{sid}/{t['target_id']}"] for t in targs]
            same_g = [cos(x, R) for x in G]
            s_g, o_g, s_a, o_a = [], [], [], []
            for o in gender:
                if o == sid:
                    continue
                Ro = E[f"ref/{o}/ref_main"]
                (s_g if gender[o] == gender[sid] else o_g).extend(cos(x, Ro) for x in G)
                (s_a if gender[o] == gender[sid] else o_a).extend(cos(x, Ro) for x in A)
            same_a = [cos(x, R) for x in A]
            gen_same_all += same_g
            gen_sameg_all += s_g
            gen_oppg_all += o_g
            anc_same_all += same_a
            anc_sameg_all += s_a
            anc_oppg_all += o_a
            rp["per_speaker"][sid] = {
                "gender": gender[sid],
                "gen_same": round(float(np.mean(same_g)), 4),
                "gen_same_gender_cross": round(float(np.mean(s_g)), 4),
                "gen_opposite_gender_cross": round(float(np.mean(o_g)), 4),
                "anchor_same": round(float(np.mean(same_a)), 4),
                "anchor_same_gender_cross": round(float(np.mean(s_a)), 4),
                "anchor_opposite_gender_cross": round(float(np.mean(o_a)), 4),
                "normalized_vs_all_cross": round(norm_sim(np.mean(same_g), np.mean(same_a), np.mean(s_a + o_a)), 3),
                "normalized_vs_same_gender_cross": round(norm_sim(np.mean(same_g), np.mean(same_a), np.mean(s_a)), 3),
            }
        # pooled trial calibration against same-gender others only
        asum_sg = em.anchor_summary(anc_same_all, anc_sameg_all, n_boot=1000, seed=0)
        plat = asum_sg["platt"]
        p_same = np.asarray(em.apply_platt(gen_same_all, plat))
        p_sameg = np.asarray(em.apply_platt(gen_sameg_all, plat))
        thr = asum_sg["separation"]["eer_threshold_cos"]
        rp["calibration_same_gender_floors"] = {
            "anchor_trial": {
                "same_mean": round(float(np.mean(anc_same_all)), 4),
                "same_gender_cross_mean": round(float(np.mean(anc_sameg_all)), 4),
                "opposite_gender_cross_mean": round(float(np.mean(anc_oppg_all)), 4),
                "separation": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in asum_sg["separation"].items()},
                "platt": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in plat.items()},
            },
            "gen_vs_own_ref": {
                "same_mean": round(float(np.mean(gen_same_all)), 4),
                "same_gender_cross_mean": round(float(np.mean(gen_sameg_all)), 4),
                "opposite_gender_cross_mean": round(float(np.mean(gen_oppg_all)), 4),
                "p_same_mean": round(float(p_same.mean()), 4),
                "frac_p_gt_0.5": round(float((p_same > 0.5).mean()), 4),
                "frac_ge_real_same_gender_eer_thr": round(float((np.asarray(gen_same_all) >= thr).mean()), 4),
                "eer_threshold_cos": round(float(thr), 4),
            },
            "gen_vs_same_gender_other_refs": {
                "mean": round(float(np.mean(gen_sameg_all)), 4),
                "p_same_mean": round(float(p_sameg.mean()), 4),
                "frac_p_gt_0.5": round(float((p_sameg > 0.5).mean()), 4),
                "frac_ge_real_same_gender_eer_thr": round(float((np.asarray(gen_sameg_all) >= thr).mean()), 4),
            },
            "pooled_normalized_vs_same_gender_cross": round(
                norm_sim(np.mean(gen_same_all), np.mean(anc_same_all), np.mean(anc_sameg_all)), 4),
            "mean_per_speaker_normalized_vs_same_gender_cross": round(
                float(np.mean([v["normalized_vs_same_gender_cross"] for v in rp["per_speaker"].values()])), 4),
            "mean_per_speaker_normalized_vs_all_cross": round(
                float(np.mean([v["normalized_vs_all_cross"] for v in rp["per_speaker"].values()])), 4),
        }
        res["real"][enc] = rp

        # ---------------- synthetic control
        sp: dict = {"per_speaker": {}}
        # teacher anchors
        t_same, t_sameg, t_oppg = [], [], []
        g_same, g_sameg, g_oppg = [], [], []
        teacher_by_voice = {}
        for v in voices:
            R = E[f"synth_ref/{v}"]
            T = [E[f"teacher/{v}/{t['target_id']}"] for t in targs]
            G = [E[f"synth/{v}/{t['target_id']}"] for t in targs]
            teacher_by_voice[v] = T
            ts = [cos(x, R) for x in T]
            gs = [cos(x, R) for x in G]
            tsg, tog, gsg, gog = [], [], [], []
            for o in voices:
                if o == v:
                    continue
                Ro = E[f"synth_ref/{o}"]
                if vgender[o] == vgender[v]:
                    tsg.extend(cos(x, Ro) for x in T)
                    gsg.extend(cos(x, Ro) for x in G)
                else:
                    tog.extend(cos(x, Ro) for x in T)
                    gog.extend(cos(x, Ro) for x in G)
            t_same += ts
            t_sameg += tsg
            t_oppg += tog
            g_same += gs
            g_sameg += gsg
            g_oppg += gog
            sp["per_speaker"][v] = {
                "gender": vgender[v],
                "gen_same": round(float(np.mean(gs)), 4),
                "gen_same_gender_cross": round(float(np.mean(gsg)), 4),
                "gen_opposite_gender_cross": round(float(np.mean(gog)), 4),
                "teacher_same": round(float(np.mean(ts)), 4),
                "teacher_same_gender_cross": round(float(np.mean(tsg)), 4),
                "teacher_opposite_gender_cross": round(float(np.mean(tog)), 4),
                "normalized_vs_all_cross": round(norm_sim(np.mean(gs), np.mean(ts), np.mean(tsg + tog)), 3),
                "normalized_vs_same_gender_cross": round(norm_sim(np.mean(gs), np.mean(ts), np.mean(tsg)), 3),
            }
        asum_sg = em.anchor_summary(t_same, t_sameg, n_boot=1000, seed=0)
        plat = asum_sg["platt"]
        p_same = np.asarray(em.apply_platt(g_same, plat))
        p_sameg = np.asarray(em.apply_platt(g_sameg, plat))
        thr = asum_sg["separation"]["eer_threshold_cos"]
        sp["calibration_same_gender_floors"] = {
            "anchor_trial": {
                "same_mean": round(float(np.mean(t_same)), 4),
                "same_gender_cross_mean": round(float(np.mean(t_sameg)), 4),
                "opposite_gender_cross_mean": round(float(np.mean(t_oppg)), 4),
                "separation": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in asum_sg["separation"].items()},
                "platt": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in plat.items()},
            },
            "gen_vs_own_ref": {
                "same_mean": round(float(np.mean(g_same)), 4),
                "same_gender_cross_mean": round(float(np.mean(g_sameg)), 4),
                "opposite_gender_cross_mean": round(float(np.mean(g_oppg)), 4),
                "p_same_mean": round(float(p_same.mean()), 4),
                "frac_p_gt_0.5": round(float((p_same > 0.5).mean()), 4),
                "frac_ge_real_same_gender_eer_thr": round(float((np.asarray(g_same) >= thr).mean()), 4),
                "eer_threshold_cos": round(float(thr), 4),
            },
            "gen_vs_same_gender_other_refs": {
                "mean": round(float(np.mean(g_sameg)), 4),
                "p_same_mean": round(float(p_sameg.mean()), 4),
                "frac_p_gt_0.5": round(float((p_sameg > 0.5).mean()), 4),
                "frac_ge_real_same_gender_eer_thr": round(float((np.asarray(g_sameg) >= thr).mean()), 4),
            },
            "pooled_normalized_vs_same_gender_cross": round(
                norm_sim(np.mean(g_same), np.mean(t_same), np.mean(t_sameg)), 4),
            "mean_per_speaker_normalized_vs_same_gender_cross": round(
                float(np.mean([v["normalized_vs_same_gender_cross"] for v in sp["per_speaker"].values()])), 4),
            "mean_per_speaker_normalized_vs_all_cross": round(
                float(np.mean([v["normalized_vs_all_cross"] for v in sp["per_speaker"].values()])), 4),
        }
        res["synthetic"][enc] = sp

    # cross-encoder agreement of per-speaker normalized similarity
    agree = {}
    for dom in ("real", "synthetic"):
        if "ecapa" in res[dom] and "wavlm" in res[dom]:
            e = res[dom]["ecapa"]["per_speaker"]
            w = res[dom]["wavlm"]["per_speaker"]
            keys = [k for k in e if k in w]
            a = np.array([e[k]["normalized_vs_same_gender_cross"] for k in keys])
            b = np.array([w[k]["normalized_vs_same_gender_cross"] for k in keys])
            agree[dom] = {
                "n": len(keys),
                "pearson_r_same_gender_normalized": round(float(np.corrcoef(a, b)[0, 1]), 3),
                "per_speaker": {k: {"ecapa": e[k]["normalized_vs_same_gender_cross"], "wavlm": w[k]["normalized_vs_same_gender_cross"]} for k in keys},
            }
    res["cross_encoder_agreement"] = agree
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
