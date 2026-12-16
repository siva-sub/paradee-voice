#!/usr/bin/env python3
"""Probe 1: Where do speaker identity and prosody live in Kokoro / Paradee?

This is an analysis-only experiment on upstream models. It does not modify or
fine-tune any released weights.

Sections
  A. Kokoro length-indexed voicepacks: timbre (0:128) vs prosody (128:256),
     how they vary across phoneme lengths and speakers, and how their geometry
     relates to ECAPA speaker similarity of generated speech.
  B. Paradee-8M v1.3 native style tables (text 8x32, decoder 8x16), their
     geometry, and whether they correlate with teacher voice geometry.
  C. Style-swap synthesis on Paradee 1.3: hold text style fixed / swap decoder
     style and vice versa; identity (ECAPA) and prosody (duration, F0) effects.
  D. Linear interpolation of decoder/text style to test continuity.

Usage:
  python scripts/probe_style.py --device cuda --out /data/runs/probe_style
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# imports that need torch are done inside main() so --help is fast
OUT = Path("results/probe_style")


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def pca_var(X, k=5):
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2
    ratio = var / max(var.sum(), 1e-12)
    return {"explained": [round(float(x), 4) for x in ratio[:k]],
            "cumulative": [round(float(x), 4) for x in np.cumsum(ratio[:k])],
            "components": Vt[:k].tolist(), "scores": (Xc @ Vt[:k].T).tolist()}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-sent", type=int, default=5)
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "samples").mkdir(exist_ok=True)

    import torch
    import torch.nn.functional as F
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from kokoro import KPipeline
    from speechbrain.inference.speaker import EncoderClassifier

    sys.path.insert(0, "/app/vendor/paradee/training/scripts")
    sys.path.insert(0, "/app/vendor/paradee/training")
    from student import TextStudent, alignment
    from vhead import VDecoder, SR

    sys.path.insert(0, "/app/src")
    from paradee_voice.probe_utils import (
        load_heldout_phonemes, load_paradee, synth_paradee, synth_paradee_swapped,
        kokoro_run, f0_stats, ensure_paradee_assets,
    )

    dev = torch.device(args.device)
    torch.manual_seed(0)
    np.random.seed(0)
    report = {"device": str(dev), "sections": {}}

    # ---------------------------------------------------------------- models
    print("[load] Kokoro-82M ...", flush=True)
    pipe = KPipeline(lang_code="a", device=str(dev), repo_id="hexgrad/Kokoro-82M")
    km = pipe.model.eval()
    print("[load] ECAPA ...", flush=True)
    spk = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(OUT / "ecapa"),
        run_opts={"device": str(dev)},
    )
    spk.eval()

    @torch.no_grad()
    def embed(wav):
        # wav float32 np [S] at 24k; ECAPA wants 16k
        import torchaudio
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None]
        x = torchaudio.functional.resample(x, 24000, 16000).to(dev)
        e = spk.encode_batch(x).squeeze().detach().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-12)

    def teacher(ps, pack, device=dev):
        return kokoro_run(km, ps, pack, device=device)

    # ---------------------------------------------------------------- A. voicepacks
    print("[A] downloading English voicepacks ...", flush=True)
    eng_voices = [
        "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole",
        "af_nova", "af_river", "af_sarah", "af_sky",
        "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
        "am_puck", "am_santa",
        "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
        "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    ]
    packs = {}
    for v in eng_voices:
        p = hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt")
        packs[v] = torch.load(p, map_location="cpu", weights_only=True).float()
    rows = [10, 30, 60, 100, 150, 200, 300, 400, 500]
    pack_stats = {}
    for v, pack in packs.items():
        tim = pack[[r - 1 for r in rows], 0, :128].numpy()
        pro = pack[[r - 1 for r in rows], 0, 128:].numpy()
        pack_stats[v] = {
            "shape": list(pack.shape),
            "timbre_mean": tim.mean(0).tolist(),
            "timbre_std_across_len": float(tim.std(0).mean()),
            "timbre_std_across_voices_norm": float(np.linalg.norm(tim.mean(0))),
            "prosody_mean": pro.mean(0).tolist(),
            "prosody_std_across_len": float(pro.std(0).mean()),
            "prosody_std_across_voices_norm": float(np.linalg.norm(pro.mean(0))),
            "timbre_row_cosine_min": float(min(cosine(tim[0], t) for t in tim[1:])),
            "prosody_row_cosine_min": float(min(cosine(pro[0], t) for t in pro[1:])),
            "timbre_len_cos_1_vs_500": cosine(tim[0], tim[-1]),
            "prosody_len_cos_1_vs_500": cosine(pro[0], pro[-1]),
        }
    V = len(eng_voices)
    tim_mean = np.stack([pack_stats[v]["timbre_mean"] for v in eng_voices])
    pro_mean = np.stack([pack_stats[v]["prosody_mean"] for v in eng_voices])
    tim_pca = pca_var(tim_mean, 8)
    pro_pca = pca_var(pro_mean, 8)
    # variance decomposition: across voices vs across lengths (within voice)
    # pick rows and compute
    tim_all = np.stack([packs[v][[r - 1 for r in rows], 0, :128].numpy() for v in eng_voices])  # [V,R,128]
    pro_all = np.stack([packs[v][[r - 1 for r in rows], 0, 128:].numpy() for v in eng_voices])
    def var_decomp(X):
        # X [V,R,D]
        gm = X.mean((0, 1), keepdims=True)
        v_between = ((X.mean(1, keepdims=True) - gm) ** 2).sum() / X.size
        v_within = ((X - X.mean(1, keepdims=True)) ** 2).sum() / X.size
        return {"between_voice_var_frac": float(v_between / (v_between + v_within)),
                "within_voice_len_var_frac": float(v_within / (v_between + v_within))}
    section_a = {
        "n_voices": V, "rows": rows, "voicepacks": pack_stats,
        "timbre_pca": {k: tim_pca[k] for k in ("explained", "cumulative")},
        "prosody_pca": {k: pro_pca[k] for k in ("explained", "cumulative")},
        "timbre_var_decomp": var_decomp(tim_all),
        "prosody_var_decomp": var_decomp(pro_all),
    }

    # teacher audio + ECAPA geometry for all 28 voices (use 2 sentences)
    held = load_heldout_phonemes()
    probe_ps = [held[i]["phonemes"] for i in range(2)]
    print("[A] synthesising teacher audio for 28 voices ...", flush=True)
    emb_teacher = {}
    for v in eng_voices:
        es = []
        for ps in probe_ps:
            out = teacher(ps, packs[v])
            es.append(embed(out["audio"]))
        emb_teacher[v] = np.mean(es, 0)
        emb_teacher[v] /= np.linalg.norm(emb_teacher[v]) + 1e-12

    def dist_corr(X, Y, metric="cosine"):
        # pairwise distances
        ds = []
        for i in range(len(X)):
            for j in range(i + 1, len(X)):
                if metric == "cosine":
                    a = 1 - cosine(X[i], X[j]); b = 1 - cosine(Y[i], Y[j])
                else:
                    a = np.linalg.norm(X[i] - X[j]); b = np.linalg.norm(Y[i] - Y[j])
                ds.append((a, b))
        ds = np.array(ds)
        return float(np.corrcoef(ds[:, 0], ds[:, 1])[0, 1])
    emb_arr = np.stack([emb_teacher[v] for v in eng_voices])
    # length-indexed mean style geometry
    def voice_style(pack, which="timbre", rows=rows):
        sl = slice(0, 128) if which == "timbre" else slice(128, 256)
        return pack[[r - 1 for r in rows], 0, sl].numpy().mean(0)
    tim_vecs = np.stack([voice_style(packs[v], "timbre") for v in eng_voices])
    pro_vecs = np.stack([voice_style(packs[v], "prosody") for v in eng_voices])
    section_a.update({
        "teacher_ecapa_geometry": {
            "corr_timbre_distance_vs_ecapa_distance": dist_corr(tim_vecs, emb_arr),
            "corr_prosody_distance_vs_ecapa_distance": dist_corr(pro_vecs, emb_arr),
            "corr_timbre_cosine_vs_ecapa_cosine": float(np.corrcoef(
                [cosine(tim_vecs[i], tim_vecs[j]) for i in range(V) for j in range(i + 1, V)],
                [cosine(emb_arr[i], emb_arr[j]) for i in range(V) for j in range(i + 1, V)])[0, 1]),
            "within_voice_ref_vs_other_ecapa": {
                # same teacher voice, two different sentences
                "same_sentence_self": 1.0,
                "mean_same_voice_cross_sentence": float(np.mean([cosine(embed(teacher(ps, packs[v])["audio"]), emb_teacher[v]) for v in eng_voices[:8] for ps in probe_ps])),
                "mean_cross_voice": float(np.mean([cosine(emb_teacher[eng_voices[i]], emb_teacher[eng_voices[j]]) for i in range(8) for j in range(i + 1, 8)])),
            },
        }
    })
    report["sections"]["A_kokoro_voicepacks"] = section_a

    # ---------------------------------------------------------------- B. Paradee style tables
    print("[B] loading Paradee 1.3 ...", flush=True)
    assets = ensure_paradee_assets()
    ts, vd, cfg = load_paradee(str(assets), dev)
    st_text = ts.style.detach().cpu().numpy()  # [8,32]
    st_dec = vd.style.detach().cpu().numpy()   # [8,16]
    pv = cfg["voices"]
    def pca_dict(X, k=6):
        r = pca_var(X, k); return {"explained": r["explained"], "cumulative": r["cumulative"]}
    section_b = {
        "voices": pv,
        "text_style_shape": list(st_text.shape), "decoder_style_shape": list(st_dec.shape),
        "text_style_norms": [round(float(np.linalg.norm(x)), 3) for x in st_text],
        "decoder_style_norms": [round(float(np.linalg.norm(x)), 3) for x in st_dec],
        "text_style_pca": pca_dict(st_text),
        "decoder_style_pca": pca_dict(st_dec),
        "text_style_pairwise_cos": [[round(cosine(st_text[i], st_text[j]), 3) for j in range(8)] for i in range(8)],
        "decoder_style_pairwise_cos": [[round(cosine(st_dec[i], st_dec[j]), 3) for j in range(8)] for i in range(8)],
        "text_style_raw_vectors": st_text.tolist(),
        "decoder_style_raw_vectors": st_dec.tolist(),
    }
    # Compare with Kokoro voicepacks for the 8 voices in Paradee (hf_alpha etc.)
    koko_map = {"af_heart": "af_heart", "bf_isabella": "bf_isabella", "am_puck": "am_puck", "bm_fable": "bm_fable",
                "hf_alpha": "hf_alpha", "hm_omega": "hm_omega", "ff_siwis": "ff_siwis", "em_alex": "em_alex"}
    koko_tim, koko_pro = [], []
    for v in pv:
        p = packs.get(koko_map[v])
        if p is None:
            p = torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{koko_map[v]}.pt"), map_location="cpu", weights_only=True).float()
        koko_tim.append(voice_style(p, "timbre")); koko_pro.append(voice_style(p, "prosody"))
    koko_tim = np.stack(koko_tim); koko_pro = np.stack(koko_pro)
    def pairwise(X):
        return np.array([cosine(X[i], X[j]) for i in range(len(X)) for j in range(i + 1, len(X))])
    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])
    section_b["geometry_vs_kokoro_teacher"] = {
        "corr_text_style_cos_vs_teacher_timbre_cos": corr(pairwise(st_text), pairwise(koko_tim)),
        "corr_text_style_cos_vs_teacher_prosody_cos": corr(pairwise(st_text), pairwise(koko_pro)),
        "corr_dec_style_cos_vs_teacher_timbre_cos": corr(pairwise(st_dec), pairwise(koko_tim)),
        "corr_dec_style_cos_vs_teacher_prosody_cos": corr(pairwise(st_dec), pairwise(koko_pro)),
        "corr_text_vs_dec_style_cos": corr(pairwise(st_text), pairwise(st_dec)),
        "note": "8 points only; descriptive, not inferential",
    }
    report["sections"]["B_paradee_style_tables"] = section_b

    # ---------------------------------------------------------------- C. swap synthesis
    print("[C] style-swap synthesis ...", flush=True)
    sents = held[: args.n_sent]
    # precompute ids
    vocab = cfg["vocab"]
    id_sets = []
    for r in sents:
        ids = [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]
        id_sets.append(torch.LongTensor(ids))
    # full synthesis for each of the 8 voices
    full_audio = {}
    full_emb = {}
    for vi, v in enumerate(pv):
        auds, embs = [], []
        for k, ids in enumerate(id_sets):
            a = synth_paradee(ts, vd, ids.to(dev), text_voice=vi, dec_voice=vi)
            auds.append(a)
            embs.append(embed(a))
            if vi < 8 and k == 0:
                sf.write(OUT / "samples" / f"full_{v}.wav", a, 24000)
        full_audio[vi] = auds
        full_emb[vi] = np.mean(embs, 0) / (np.linalg.norm(np.mean(embs, 0)) + 1e-12)
    # reference teacher emb for same voices (first sentence) using teacher audio
    teach_emb = {}
    for vi, v in enumerate(pv):
        a = teacher(sents[0]["phonemes"], packs[v] if v in packs else torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt"), map_location="cpu", weights_only=True).float())
        teach_emb[vi] = embed(a["audio"])

    def sim_matrix(embs):
        n = len(embs)
        return [[round(cosine(embs[i], embs[j]), 3) for j in range(n)] for i in range(n)]
    section_c = {
        "full_voice_ecapa_cos": sim_matrix([full_emb[i] for i in range(8)]),
        "student_vs_teacher_same_voice_ecapa_cos": {pv[i]: round(cosine(full_emb[i], teach_emb[i]), 3) for i in range(8)},
        "student_vs_teacher_cross_voice_ecapa_cos": {
            pv[i]: {pv[j]: round(cosine(full_emb[i], teach_emb[j]), 3) for j in range(8)} for i in range(8)
        },
        "swaps": {},
    }
    # For each pair A,B: text from A + dec from B, and text from B + dec from A
    # Use English voices 0..3 plus one cross-gender pair; all pairs of 0..3 for compactness.
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            v_a, v_b = pv[a], pv[b]
            # text A, decoder B
            e_tb, e_bt = [], []
            for ids in id_sets[1:3]:
                y_tb = synth_paradee_swapped(ts, vd, ids.to(dev), st_text[a], st_dec[b])
                y_bt = synth_paradee_swapped(ts, vd, ids.to(dev), st_text[b], st_dec[a])
                e_tb.append(embed(y_tb)); e_bt.append(embed(y_bt))
            e_tb = np.mean(e_tb, 0); e_tb /= np.linalg.norm(e_tb) + 1e-12
            e_bt = np.mean(e_bt, 0); e_bt /= np.linalg.norm(e_bt) + 1e-12
            # get durations? recompute and measure F0
            y_tb = synth_paradee_swapped(ts, vd, id_sets[0].to(dev), st_text[a], st_dec[b])
            y_bt = synth_paradee_swapped(ts, vd, id_sets[0].to(dev), st_text[b], st_dec[a])
            sf.write(OUT / "samples" / f"swap_text{a}_dec{b}.wav", y_tb, 24000)
            sf.write(OUT / "samples" / f"swap_text{b}_dec{a}.wav", y_bt, 24000)
            section_c["swaps"][f"text_{v_a}__dec_{v_b}"] = {
                "ecapa_to_full_A": round(cosine(e_tb, full_emb[a]), 3),
                "ecapa_to_full_B": round(cosine(e_tb, full_emb[b]), 3),
                "ecapa_to_teacher_A": round(cosine(e_tb, teach_emb[a]), 3),
                "ecapa_to_teacher_B": round(cosine(e_tb, teach_emb[b]), 3),
                "duration_s": round(len(y_tb) / 24000, 2),
                "f0_mean_hz": round(f0_stats(y_tb)["mean"], 1),
                "f0_std_hz": round(f0_stats(y_tb)["std"], 1),
            }
            section_c["swaps"][f"text_{v_b}__dec_{v_a}"] = {
                "ecapa_to_full_A": round(cosine(e_bt, full_emb[a]), 3),
                "ecapa_to_full_B": round(cosine(e_bt, full_emb[b]), 3),
                "ecapa_to_teacher_A": round(cosine(e_bt, teach_emb[a]), 3),
                "ecapa_to_teacher_B": round(cosine(e_bt, teach_emb[b]), 3),
                "duration_s": round(len(y_bt) / 24000, 2),
                "f0_mean_hz": round(f0_stats(y_bt)["mean"], 1),
                "f0_std_hz": round(f0_stats(y_bt)["std"], 1),
            }
    report["sections"]["C_style_swap"] = section_c

    # ---------------------------------------------------------------- D. interpolation
    print("[D] style interpolation ...", flush=True)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    section_d = {"alphas": alphas, "decoder_interp": {}, "text_interp": {}}
    # pair 0 (af_heart) -> 2 (am_puck), and 1 (bf_isabella) -> 3 (bm_fable)
    for a, b in [(0, 2), (1, 3)]:
        rows = []
        for al in alphas:
            s_dec = (1 - al) * st_dec[a] + al * st_dec[b]
            s_text = st_text[a]
            y = synth_paradee_swapped(ts, vd, id_sets[0].to(dev), s_text, s_dec)
            e = embed(y)
            f = f0_stats(y)
            rows.append({"alpha": al, "ecapa_to_A": round(cosine(e, full_emb[a]), 3), "ecapa_to_B": round(cosine(e, full_emb[b]), 3),
                         "duration_s": round(len(y) / 24000, 2), "f0_mean": round(f["mean"], 1), "f0_std": round(f["std"], 1)})
            sf.write(OUT / "samples" / f"interp_dec_{a}_{b}_{al}.wav", y, 24000)
        section_d["decoder_interp"][f"{pv[a]}->{pv[b]}"] = rows
        rows = []
        for al in alphas:
            s_text = (1 - al) * st_text[a] + al * st_text[b]
            s_dec = st_dec[a]
            y = synth_paradee_swapped(ts, vd, id_sets[0].to(dev), s_text, s_dec)
            e = embed(y)
            f = f0_stats(y)
            rows.append({"alpha": al, "ecapa_to_A": round(cosine(e, full_emb[a]), 3), "ecapa_to_B": round(cosine(e, full_emb[b]), 3),
                         "duration_s": round(len(y) / 24000, 2), "f0_mean": round(f["mean"], 1), "f0_std": round(f["std"], 1)})
            sf.write(OUT / "samples" / f"interp_text_{a}_{b}_{al}.wav", y, 24000)
        section_d["text_interp"][f"{pv[a]}->{pv[b]}"] = rows
    report["sections"]["D_interpolation"] = section_d

    # ---------------------------------------------------------------- write
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    # compact summary for console
    print(json.dumps({
        "A_timbre_var_decomp": section_a["timbre_var_decomp"],
        "A_prosody_var_decomp": section_a["prosody_var_decomp"],
        "A_timbre_pca": section_a["timbre_pca"],
        "A_prosody_pca": section_a["prosody_pca"],
        "A_ecapa_geo": section_a["teacher_ecapa_geometry"],
        "B_teacher_corr": section_b["geometry_vs_kokoro_teacher"],
        "C_student_teacher": section_c["student_vs_teacher_same_voice_ecapa_cos"],
        "D_dec_interp": section_d["decoder_interp"],
        "D_text_interp": section_d["text_interp"],
    }, indent=2), flush=True)
    print(f"wrote {OUT / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
