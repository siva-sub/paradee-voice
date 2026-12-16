#!/usr/bin/env python3
"""Generate figures for the real-speaker external probe from eval/report.json.

  .venv/bin/python scripts/real_speaker_figures.py \
      --report results/real_speaker_probe/eval/report.json \
      --out results/real_speaker_probe/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {
    "real_gen": "#c0392b",
    "real_anchor": "#e67e22",
    "real_diff": "#95a5a6",
    "synth_gen": "#2471a3",
    "synth_anchor": "#5dade2",
    "synth_diff": "#bdc3c7",
}


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=160)
    plt.close(fig)
    print("wrote", out / name)


def fig_identity(rep: dict, out: Path) -> None:
    dg = rep["domain_gap"]
    encs = [e for e in ("ecapa", "wavlm") if f"{e}_gen_per_clip" in dg["real"]]
    if not encs:
        return
    fig, axes = plt.subplots(1, len(encs), figsize=(5.6 * len(encs), 4.2))
    if len(encs) == 1:
        axes = [axes]
    for ax, enc in zip(axes, encs):
        labels = ["Real\nunseen", "Synthetic\ncontrol"]
        gen = [dg["real"][f"{enc}_gen_per_clip"], dg["synthetic"][f"{enc}_gen_per_clip"]]
        anc = [dg["real"][f"{enc}_anchor_same"], dg["synthetic"][f"{enc}_anchor_same"]]
        flo = [dg["real"][f"{enc}_cross_floor"], dg["synthetic"][f"{enc}_cross_floor"]]
        x = np.arange(2)
        w = 0.26
        b1 = ax.bar(x - w, gen, w, label="generated target vs ref", color=[COL["real_gen"], COL["synth_gen"]], edgecolor="black", linewidth=0.4)
        b2 = ax.bar(x, anc, w, label="same-speaker anchor vs ref", color=[COL["real_anchor"], COL["synth_anchor"]], edgecolor="black", linewidth=0.4)
        b3 = ax.bar(x + w, flo, w, label="different-speaker floor", color=[COL["real_diff"], COL["synth_diff"]], edgecolor="black", linewidth=0.4)
        for bars in (b1, b2, b3):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(f"{enc.upper()} cosine similarity")
        ax.set_title(f"{enc.upper()}: identity is far below real-speaker anchor")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    save(fig, out, "fig_identity_domain_gap.png")


def fig_wer_utmos(rep: dict, out: Path) -> None:
    asr_g = rep["asr"]["groups"]
    utm_g = rep["utmos"]["groups"]

    def a_wer(prefix: str):
        for k, v in asr_g.items():
            if k.startswith(prefix):
                return 100.0 * v["overall"]["wer"], 100.0 * v["overall"]["wer_ci95"][0], 100.0 * v["overall"]["wer_ci95"][1]
        return None

    def u_mean(group: str, name: str):
        g = utm_g.get(group)
        if not g or name not in g or not isinstance(g[name], dict):
            return None
        return g[name]["overall"]["mean"]

    rows = [
        ("Real generated", "real_primary", "real_primary"),
        ("Real anchors\n(real speech)", "real_anchors", "real_anchors (real speech)"),
        ("Synthetic generated", "synthetic_control", "synthetic_control"),
        ("Synthetic teacher\n(Kokoro)", "synthetic_teacher", "synthetic_teacher"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    x = np.arange(len(rows))
    wer = [a_wer(r[1]) for r in rows]
    if all(w is not None for w in wer):
        vals = [w[0] for w in wer]
        errs = [[w[0] - w[1] for w in wer], [w[2] - w[0] for w in wer]]
        cols = ["#c0392b", "#e67e22", "#2471a3", "#5dade2"]
        axes[0].bar(x, vals, color=cols, edgecolor="black", linewidth=0.4)
        axes[0].errorbar(x, vals, yerr=errs, fmt="none", ecolor="black", capsize=3, linewidth=1)
        for xi, v in zip(x, vals):
            axes[0].text(xi, v + max(errs[1][xi], 0) + 0.3, f"{v:.2f}%", ha="center", fontsize=8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([r[0] for r in rows], fontsize=8)
        axes[0].set_ylabel("faster-whisper large-v3 WER (%)")
        axes[0].set_title("Intelligibility: real TTS is not the weak point")
        axes[0].set_ylim(0, max(vals) * 1.35 + 0.5)
        axes[0].grid(axis="y", alpha=0.25)

    u22 = [u_mean(r[2], "utmos22_strong") for r in rows]
    uv2 = [u_mean(r[2], "utmosv2") for r in rows]
    if all(v is not None for v in u22):
        w = 0.36
        axes[1].bar(x - w / 2, u22, w, label="UTMOS22-strong", color="#7d3c98", edgecolor="black", linewidth=0.4)
        axes[1].bar(x + w / 2, uv2, w, label="UTMOSv2", color="#1abc9c", edgecolor="black", linewidth=0.4)
        for xi, a, b in zip(x, u22, uv2):
            axes[1].text(xi - w / 2, a + 0.03, f"{a:.2f}", ha="center", fontsize=7.5)
            axes[1].text(xi + w / 2, b + 0.03, f"{b:.2f}", ha="center", fontsize=7.5)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([r[0] for r in rows], fontsize=8)
        axes[1].set_ylabel("predicted naturalness (1-5)")
        axes[1].set_title("Naturalness: proxies rate generated above real anchors")
        axes[1].set_ylim(0, 5.2)
        axes[1].legend(fontsize=7.5, frameon=False, loc="lower right")
        axes[1].grid(axis="y", alpha=0.25)
    save(fig, out, "fig_wer_utmos.png")


def fig_f0(rep: dict, out: Path) -> None:
    f0r = rep["acoustic"]["f0_compare"]["real"]["per_speaker"]
    f0s = rep["acoustic"]["f0_compare"]["synthetic"]["per_speaker"]
    if not f0r and not f0s:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    for ax, data, title in [(axes[0], f0r, "Real speakers (LibriTTS-R)"), (axes[1], f0s, "Synthetic control (Kokoro)")]:
        spks = list(data.keys())
        if not spks:
            ax.axis("off")
            continue
        x = np.arange(len(spks))
        w = 0.26
        ax.bar(x - w, [data[s]["gen"] for s in spks], w, label="generated", color="#c0392b" if "Real" in title else "#2471a3", edgecolor="black", linewidth=0.4)
        ax.bar(x, [data[s]["ref"] for s in spks], w, label="reference clip", color="#e67e22" if "Real" in title else "#5dade2", edgecolor="black", linewidth=0.4)
        anc_key = "anchor" if "anchor" in next(iter(data.values())) else "teacher"
        ax.bar(x + w, [data[s].get(anc_key) for s in spks], w, label="real anchors" if anc_key == "anchor" else "teacher", color="#7f8c8d" if anc_key == "anchor" else "#1abc9c", edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(spks, fontsize=8)
        ax.set_ylabel("mean F0 (Hz)")
        ax.set_title(f"F0 transfer: {title}")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    save(fig, out, "fig_f0_transfer.png")


def fig_sensitivity(rep: dict, out: Path) -> None:
    sens = rep["speaker_similarity"]["real_sensitivity"].get("by_condition", {})
    enc = "ecapa" if "ecapa" in sens else (next(iter(sens)) if sens else None)
    if enc is None:
        return
    conds = list(sens[enc].keys())
    label_map = {
        "ref_main": "clean ~7s", "ref_short": "clean ~3s", "ref_long": "clean ~10s",
        "ref_noisy10": "AWGN 10 dB", "ref_noisy5": "AWGN 5 dB", "ref_speech10": "competing spk 10 dB",
    }
    gen_cond, anc_cond, gen_clean = [], [], []
    for c in conds:
        d = sens[enc][c]
        gen_cond.append(d["block"]["overall"]["same_per_clip_mean"])
        anc_cond.append(d["anchor_block"]["overall"]["same_per_clip_mean"])
        gen_clean.append(d["gen_vs_clean_ref"]["per_clip_mean"])
    x = np.arange(len(conds))
    w = 0.27
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    axes[0].bar(x - w, gen_cond, w, label="gen vs condition ref", color="#c0392b", edgecolor="black", linewidth=0.4)
    axes[0].bar(x, anc_cond, w, label="real anchors vs condition ref", color="#e67e22", edgecolor="black", linewidth=0.4)
    axes[0].bar(x + w, gen_clean, w, label="gen vs clean ref", color="#2471a3", edgecolor="black", linewidth=0.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([label_map.get(c, c) for c in conds], fontsize=7.5, rotation=15)
    axes[0].set_ylabel(f"{enc.upper()} cosine similarity")
    axes[0].set_title("Reference robustness: identity")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    # WER by condition
    wer = rep["asr"].get("by_condition", {})
    if wer:
        c2 = [c for c in conds if c in wer]
        if c2:
            vals = [100.0 * wer[c]["wer"] for c in c2]
            axes[1].bar(np.arange(len(c2)), vals, color="#7d3c98", edgecolor="black", linewidth=0.4)
            for i, v in enumerate(vals):
                axes[1].text(i, v + 0.15, f"{v:.2f}%", ha="center", fontsize=8)
            axes[1].set_xticks(np.arange(len(c2)))
            axes[1].set_xticklabels([label_map.get(c, c) for c in c2], fontsize=7.5, rotation=15)
            axes[1].set_ylabel("WER (%)")
            axes[1].set_title("Reference robustness: intelligibility")
            axes[1].grid(axis="y", alpha=0.25)
    save(fig, out, "fig_reference_sensitivity.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="results/real_speaker_probe/eval/report.json")
    ap.add_argument("--out", default="results/real_speaker_probe/figures")
    args = ap.parse_args()
    rep = json.loads(Path(args.report).read_text())
    out = Path(args.out)
    fig_identity(rep, out)
    fig_wer_utmos(rep, out)
    fig_f0(rep, out)
    fig_sensitivity(rep, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
