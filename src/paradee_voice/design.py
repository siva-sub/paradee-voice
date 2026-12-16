"""Preliminary E5 natural-language voice-design prototype (Paradee Voice).

This module is a self-contained prototype for the Phase-2 E5 question:

    Can a compact text encoder map a natural-language voice description to a
    conditional speaker-feature distribution whose samples synthesise with the
    existing continuous ONNX bundle, and stay measurable?

It deliberately keeps the claim narrow. Descriptions are *template captions*
derived from acoustic measurements (never human-authored persona text), and
only attributes that are actually measured are asserted in captions:

  gender      metadata from the Kokoro voice ID (af/bf = female, am/bm = male)
  accent      metadata from the Kokoro voice ID (a* = US, b* = UK); NOT
              acoustically verified anywhere in this prototype
  register    mean F0 over the 5 reference clips (Hz), binned by gender
  range       F0 standard deviation over the reference clips (Hz)
  pace        text-normalised articulation rate over the reference clips,
              phonemes/second using the upstream heldout phoneme strings
  energy      mean RMS of the reference clips
  timbre      spectral tilt (log power slope 0.2-8 kHz); warm = steeper
              (darker) tilt, bright = flatter (brighter) tilt

What is deliberately *not* asserted: age, personality, emotion, accent
realisation, "breathy/clear" (the descriptors do not support a breathiness
axis: HNR tracks F0 at r=0.77 and flatness does not correlate with HNR at
r=0.04, and reference texts differ per voice so flatness/spectral statistics are
text-confounded). See docs/VOICE_DESIGN_PROTOTYPE.md.

Feature representation
----------------------
The continuous ONNX bundle consumes the 290-d "rich" feature vector
[ECAPA(192) ; explicit descriptors(98)] (see speaker_features.py). With 20
training speakers, predicting a full 290-d conditional Gaussian is
under-determined, so the default arm fits a PCA on the *training* reference
features (standardised per dimension), trains a char-level TextStyleEncoder to
predict a conditional Gaussian over the resulting 32-d whitened code, and
projects sampled codes back through the PCA. An alternative direct 290-d
Gaussian arm is provided for comparison. The projection is fit on training
speakers only; dev/test speakers are never used to fit feature statistics or
PCA.

The ONNX synthesis graph itself is deterministic given a feature vector, so
the user "seed" controls the feature-space Gaussian draw only. Same
description + same seed therefore gives bit-identical audio; different seeds
give different feature vectors and therefore different voices (within whatever
spread the learned conditional Gaussian has).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Attribute definitions (kept explicit and shared by corpus + evaluation)
# ---------------------------------------------------------------------------

ATTRIBUTES = ["gender", "accent", "register", "range", "pace", "energy", "timbre"]
ATTRIBUTE_LABELS = {
    "gender": ["female", "male"],
    "accent": ["US", "UK"],
    "register": ["low", "mid", "high"],
    "range": ["narrow", "medium", "wide"],
    "pace": ["slow", "medium", "fast"],
    "energy": ["soft", "medium", "strong"],
    "timbre": ["warm", "neutral", "bright"],
}

# Bins are defined on per-voice means over the 5 reference clips.
THRESHOLDS = {
    "register_f0_hz": {"female": {"low_max": 165.0, "high_min": 200.0},
                       "male": {"low_max": 119.0, "high_min": 145.0}},
    "range_f0_std_hz": {"narrow_max": 28.0, "wide_min": 40.0},      # < narrow_max, >= wide_min
    "pace_phonemes_per_s": {"slow_max": 15.0, "fast_min": 16.2},    # < slow_max, > fast_min
    "energy_rms": {"soft_max": 0.0495, "strong_min": 0.065},        # < soft_max, >= strong_min
    "timbre_tilt": {"warm_max": -2.10, "bright_min": -1.75},        # < warm_max, >= bright_min
}

# Attributes that are asserted in captions, with the measured quantity behind
# each label, used in the documentation and reports.
ATTRIBUTE_MEASUREMENT = {
    "gender": "Kokoro voice-ID prefix (metadata; af/bf female, am/bm male)",
    "accent": "Kokoro voice-ID prefix (metadata; a* US, b* UK) - not acoustically verified",
    "register": "per-voice mean F0 (librosa.pyin on the 5 reference clips)",
    "range": "per-voice F0 standard deviation on the 5 reference clips",
    "pace": "text-normalised articulation rate: upstream phoneme count / duration over the 5 reference clips",
    "energy": "per-voice mean RMS of the 5 reference clips",
    "timbre": "per-voice spectral tilt (log-power slope 0.2-8 kHz, mean over reference STFTs)",
}

# Descriptors used as the attribute-loss target for the design encoder.
KEY_DESCRIPTOR_NAMES = [
    "f0_mean", "f0_std", "syllable_rate", "rms", "tilt_mean",
    "centroid_mean", "flatness_mean", "hnr_2_4khz",
]


def voice_metadata(voice: str) -> dict[str, str]:
    """Gender and accent metadata from the Kokoro voice ID."""
    if not re.match(r"^[ab][fm]_", voice):
        raise ValueError(f"unexpected voice id {voice!r}")
    return {
        "gender": "female" if voice[1] == "f" else "male",
        "accent": "US" if voice[0] == "a" else "UK",
    }


def bin_attributes(gender: str, accent: str, values: Mapping[str, float]) -> dict[str, str]:
    """Map measured per-voice values to the seven caption labels."""
    f0 = float(values["f0_mean"])
    f0_std = float(values["f0_std"])
    phps = float(values["phoneme_rate"])
    rms = float(values["rms"])
    tilt = float(values["tilt_mean"])
    reg_t = THRESHOLDS["register_f0_hz"][gender]
    register = "low" if f0 < reg_t["low_max"] else ("high" if f0 >= reg_t["high_min"] else "mid")
    rng_t = THRESHOLDS["range_f0_std_hz"]
    pitch_range = "narrow" if f0_std < rng_t["narrow_max"] else ("wide" if f0_std >= rng_t["wide_min"] else "medium")
    pace_t = THRESHOLDS["pace_phonemes_per_s"]
    pace = "slow" if phps < pace_t["slow_max"] else ("fast" if phps > pace_t["fast_min"] else "medium")
    en_t = THRESHOLDS["energy_rms"]
    energy = "soft" if rms < en_t["soft_max"] else ("strong" if rms >= en_t["strong_min"] else "medium")
    ti_t = THRESHOLDS["timbre_tilt"]
    timbre = "warm" if tilt < ti_t["warm_max"] else ("bright" if tilt >= ti_t["bright_min"] else "neutral")
    return {"gender": gender, "accent": accent, "register": register, "range": pitch_range,
            "pace": pace, "energy": energy, "timbre": timbre}


# ---------------------------------------------------------------------------
# Reference loading and per-voice profiles
# ---------------------------------------------------------------------------


def load_heldout(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_reference_assets(corpus: str | Path, heldout_path: str | Path):
    """Load reference features, descriptors, split and heldout phoneme strings.

    Returns (ref_features, ref_descriptors, split, heldout_by_text).
    `ref_descriptors.pt` rows carry per-ref `descriptor` (98), `ecapa` (192) and
    `rich` (290); `ref_features.pt` rows carry the reference `text` and
    `duration_s`. Rows align by voice and ref_idx.
    """
    import torch

    corpus = Path(corpus)
    rf = torch.load(corpus / "ref_features.pt", map_location="cpu", weights_only=False)
    rd = torch.load(corpus / "ref_descriptors.pt", map_location="cpu", weights_only=False)
    split_path = corpus / "split_v2.json"
    if split_path.exists():
        split = json.load(open(split_path, encoding="utf-8"))
    else:
        split = {"train": rf.get("train_voices", []), "dev": [], "test": []}
    held = load_heldout(heldout_path)
    held_by_text = {r["text"]: r for r in held}
    return rf, rd, split, held_by_text


def build_voice_profiles(rf, rd, split, held_by_text) -> dict[str, dict]:
    """Per-voice measured profile, attribute labels and standardised target features."""
    names = list(rd["descriptor_names"])
    idx = {n: i for i, n in enumerate(names)}
    voices = sorted(rd["voices"])
    profiles: dict[str, dict] = {}
    for v in voices:
        refs = rd["voices"][v]
        ref_meta = {int(r["ref_idx"]): r for r in rf["voices"][v]}
        desc = np.stack([r["descriptor"].numpy().astype(np.float64) for r in refs])
        rich = np.stack([r["rich"].numpy().astype(np.float64) for r in refs])
        ecapa = np.stack([r["ecapa"].numpy().astype(np.float64) for r in refs])
        # text-normalised articulation rate from upstream phoneme strings
        phon_total = 0
        dur_total = 0.0
        phon_texts = []
        for r in refs:
            meta = ref_meta[int(r["ref_idx"])]
            ph = held_by_text.get(meta["text"], {}).get("phonemes")
            if ph is None:
                raise KeyError(f"reference text missing from heldout phonemes: {meta['text'][:50]!r}")
            phon_total += len(ph)
            dur_total += float(meta["duration_s"])
            phon_texts.append(len(ph))
        dmean = desc.mean(0)
        values = {
            "f0_mean": float(dmean[idx["f0_mean"]]),
            "f0_std": float(dmean[idx["f0_std"]]),
            "f0_p10": float(dmean[idx["f0_p10"]]),
            "f0_p90": float(dmean[idx["f0_p90"]]),
            "voiced_frac": float(dmean[idx["voiced_frac"]]),
            "rms": float(dmean[idx["rms"]]),
            "crest": float(dmean[idx["crest"]]),
            "zcr": float(dmean[idx["zcr"]]),
            "syllable_rate": float(dmean[idx["syllable_rate"]]),
            "centroid_mean": float(dmean[idx["centroid_mean"]]),
            "bandwidth_mean": float(dmean[idx["bandwidth_mean"]]),
            "rolloff85_mean": float(dmean[idx["rolloff85_mean"]]),
            "flatness_mean": float(dmean[idx["flatness_mean"]]),
            "tilt_mean": float(dmean[idx["tilt_mean"]]),
            "hnr_2_4khz": float(dmean[idx["hnr_2_4khz"]]),
            "hnr_1_9khz": float(dmean[idx["hnr_1_9khz"]]),
            "phoneme_rate": float(phon_total / max(dur_total, 1e-9)),
            "ref_duration_s": float(dur_total),
        }
        meta = voice_metadata(v)
        labels = bin_attributes(meta["gender"], meta["accent"], values)
        # reference-clip level stats used for normalisation and controls
        ecapa_mean = ecapa.mean(0)
        ecapa_mean = ecapa_mean / max(np.linalg.norm(ecapa_mean), 1e-12)
        profiles[v] = {
            "voice": v,
            "split": "train" if v in split["train"] else ("dev" if v in split["dev"] else "test"),
            "gender": meta["gender"],
            "accent": meta["accent"],
            "values": values,
            "labels": labels,
            "descriptors_mean": dmean,
            "descriptors_per_ref": desc,
            "rich_mean": rich.mean(0),
            "rich_per_ref": rich,
            "ecapa_mean": ecapa_mean,
            "ecapa_per_ref": ecapa,
            "refs": [{"ref_idx": int(r["ref_idx"]), "text": ref_meta[int(r["ref_idx"])]["text"],
                      "duration_s": float(ref_meta[int(r["ref_idx"])]["duration_s"]),
                      "phonemes": int(phon_texts[i])} for i, r in enumerate(refs)],
        }
    return profiles


# ---------------------------------------------------------------------------
# Template/synthetic description generator
# ---------------------------------------------------------------------------

_GENDER_NOUN = {"female": "woman", "male": "man"}
_GENDER_ADJ = {"female": "female", "male": "male"}
_PRONOUN = {"female": "She", "male": "He"}
_ACCENT_ADJ = {"US": "American", "UK": "British"}
_ACCENT_CODE = {"US": "US English", "UK": "UK English"}
_ACCENT_SHORT = {"US": "US", "UK": "UK"}


def _a_an(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def _pick(options: Sequence[str], *key) -> str:
    h = hashlib.sha1("|".join(map(str, key)).encode()).digest()
    return options[h[0] % len(options)]


# Register adjective used before "voice" ("a warm, mid-range American female voice").
_REG_ADJ = {
    ("female", "low"): ["low-pitched", "low-register", "low"],
    ("female", "mid"): ["mid-range", "mid-pitched", "middle-register"],
    ("female", "high"): ["high-pitched", "high-register", "high"],
    ("male", "low"): ["deep", "low-pitched", "deep-register"],
    ("male", "mid"): ["mid-range", "mid-pitched", "mid-low"],
    ("male", "high"): ["higher-pitched", "high-register", "comparatively high"],
}
_RANGE_ADJ = {
    "narrow": ["narrow, even", "narrow", "fairly level"],
    "medium": ["moderate", "medium-width", "middling"],
    "wide": ["wide, lively", "wide", "broad, varied"],
}
_PACE_ADJ = {
    "slow": ["slow, measured", "slow", "leisurely"],
    "medium": ["medium", "moderate", "steady"],
    "fast": ["fast, brisk", "fast", "quick"],
}
_ENERGY_ADJ = {
    "soft": ["soft", "quiet", "gentle"],
    "medium": ["moderate", "steady", "medium"],
    "strong": ["strong, projecting", "strong", "full"],
}
_TIMBRE_ADJ = {
    "warm": ["warm and dark", "warm and mellow", "warm and low-mid"],
    "neutral": ["even and balanced", "neutral and balanced", "balanced"],
    "bright": ["bright and forward", "bright and present", "bright and lively"],
}
# Short (noun-phrase / label) variants
_REG_SHORT = {
    ("female", "low"): ["low-pitched", "low-register", "low"],
    ("female", "mid"): ["mid-range", "mid-pitched", "middle-register"],
    ("female", "high"): ["high-pitched", "high-register", "high"],
    ("male", "low"): ["deep", "low-pitched", "deep-register"],
    ("male", "mid"): ["mid-range", "mid-pitched", "mid-low"],
    ("male", "high"): ["higher-pitched", "high-register", "comparatively high"],
}
_PACE_SHORT = {"slow": ["slow", "slow, measured", "leisurely"],
               "medium": ["medium", "moderate", "steady"],
               "fast": ["fast", "fast, brisk", "quick"]}
_ENERGY_SHORT = {"soft": ["soft", "quiet", "gentle"],
                 "medium": ["moderate", "steady", "medium"],
                 "strong": ["strong", "projecting", "full"]}
_TIMBRE_SHORT = {"warm": ["warm, dark", "warm, mellow", "warm"],
                 "neutral": ["neutral, balanced", "even, balanced", "balanced"],
                 "bright": ["bright, forward", "bright", "bright, present"]}

# Contrastive phrases (F4) - each phrasing is valid for its bin by construction.
_REG_CONTRAST = {
    ("female", "low"): ["low rather than high", "low, not high"],
    ("female", "mid"): ["mid-range rather than especially high or low", "mid-range, neither high nor low"],
    ("female", "high"): ["high rather than low", "high, not low"],
    ("male", "low"): ["deep rather than high", "deep, not high"],
    ("male", "mid"): ["mid-range rather than especially deep or high", "mid-range, neither deep nor high"],
    ("male", "high"): ["higher-pitched rather than deep", "higher-pitched, not deep"],
}
_RANGE_CONTRAST = {
    "narrow": ["a narrow, even pitch range rather than a wide one", "a narrow pitch range rather than a broad one"],
    "medium": ["a moderate pitch range rather than a very flat or very wide one",
               "a moderate pitch range, neither flat nor wide"],
    "wide": ["a wide, lively pitch range rather than a narrow, even one",
             "a wide pitch range rather than a narrow one"],
}
_PACE_CONTRAST = {
    "slow": ["speaks slowly rather than quickly", "speaks slowly, not quickly"],
    "medium": ["speaks at a medium pace rather than especially slowly or quickly",
               "speaks at a medium pace, neither slow nor fast"],
    "fast": ["speaks quickly rather than slowly", "speaks quickly, not slowly"],
}
_ENERGY_CONTRAST = {
    "soft": ["has soft energy rather than a strong projection", "has soft, quiet energy rather than a strong one"],
    "medium": ["has moderate energy rather than a very soft or very strong delivery",
               "has moderate energy, neither soft nor strong"],
    "strong": ["has strong, projecting energy rather than a soft delivery",
               "has strong, projecting energy rather than a quiet one"],
}
_TIMBRE_CONTRAST = {
    "warm": ["the timbre is warm rather than bright", "the timbre is warm and dark rather than bright"],
    "neutral": ["the timbre is even and balanced, neither warm nor bright",
                "the timbre is neutral, neither warm nor bright"],
    "bright": ["the timbre is bright and forward rather than warm and dark",
               "the timbre is bright and forward, not warm and dark"],
}

# F5 studio brief values
_REG_BRIEF = {("female", "low"): ["low-pitched", "low"], ("female", "mid"): ["mid-range", "mid"],
              ("female", "high"): ["high-pitched", "high"], ("male", "low"): ["deep", "low"],
              ("male", "mid"): ["mid-range", "mid-low"], ("male", "high"): ["higher-pitched", "higher"]}
_RANGE_BRIEF = {"narrow": ["narrow/even", "narrow"], "medium": ["moderate", "medium", "moderate"],
                "wide": ["wide/lively", "wide"]}
_PACE_BRIEF = {"slow": ["slow", "slow"], "medium": ["medium", "medium"], "fast": ["fast", "fast"]}
_ENERGY_BRIEF = {"soft": ["soft", "soft"], "medium": ["moderate", "moderate"], "strong": ["strong", "strong"]}
_TIMBRE_BRIEF = {"warm": ["warm/dark", "warm"], "neutral": ["even/balanced", "balanced"],
                 "bright": ["bright/forward", "bright"]}

# F6 flowing values
_PACE_FLOW = {"slow": ["slow and measured", "slow and deliberate"],
              "medium": ["steady and medium-paced", "even and medium-paced"],
              "fast": ["fast and brisk", "quick and brisk"]}
_RANGE_FLOW = {"narrow": ["narrow and even", "narrow and fairly level"],
               "medium": ["moderate", "moderate in width"],
               "wide": ["wide and lively", "wide and varied"]}
_ENERGY_FLOW = {"soft": ["soft and gentle", "soft and quiet"],
                "medium": ["moderate", "moderate and steady"],
                "strong": ["strong and projecting", "strong and full"]}
_TIMBRE_FLOW = {"warm": ["warm rather than bright", "warm and dark rather than bright"],
                "neutral": ["even and balanced, neither warm nor bright", "neutral and balanced"],
                "bright": ["bright and forward rather than warm and dark", "bright and forward, not warm and dark"]}


def _slot(table, key, *hash_key):
    opts = table[key]
    return _pick(opts, *hash_key)


def render_caption(family: str, variant: int, labels: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    """Render one description for the given family/variant and attribute labels.

    Returns (text, asserted_labels). Asserted labels are a subset of `labels`;
    variants 1 and 2 deliberately omit two attributes each so that compositions
    vary and omissions are supervised by the conditional target pool.
    """
    g, a = labels["gender"], labels["accent"]
    reg = labels["register"]
    rng = labels["range"]
    pace = labels["pace"]
    energy = labels["energy"]
    timbre = labels["timbre"]
    gn = _GENDER_NOUN[g]
    ga = _GENDER_ADJ[g]
    an = _a_an(_ACCENT_ADJ[a])  # "an American" / "a British"
    hk = (family, variant, g, a, reg, rng, pace, energy, timbre)
    base_asserted = {"gender": g, "accent": a}
    asserted = {**base_asserted, "register": reg}
    reg_adj = _slot(_REG_ADJ, (g, reg), *hk)
    range_adj = _slot(_RANGE_ADJ, rng, *hk)
    pace_adj = _slot(_PACE_ADJ, pace, *hk)
    energy_adj = _slot(_ENERGY_ADJ, energy, *hk)
    timbre_adj = _slot(_TIMBRE_ADJ, timbre, *hk)
    reg_short = _slot(_REG_SHORT, (g, reg), *hk)
    pace_short = _slot(_PACE_SHORT, pace, *hk)
    energy_short = _slot(_ENERGY_SHORT, energy, *hk)
    timbre_short = _slot(_TIMBRE_SHORT, timbre, *hk)

    if family == "stack":
        base = f"{_ACCENT_ADJ[a]} {ga} voice: {reg_short}"
        if variant == 0:
            return (f"{base}, {range_adj} pitch range, {pace_short} pace, {energy_short} energy, {timbre_short} timbre.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy, "timbre": timbre})
        if variant == 1:
            return (f"{base}, {pace_short} pace, {timbre_short} timbre.",
                    {**asserted, "pace": pace, "timbre": timbre})
        if variant == 2:
            return (f"{base}, {range_adj} pitch range, {pace_short} pace, {energy_short} energy.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy})
        return (f"{_ACCENT_ADJ[a]} {ga} voice: {pace_short} pace, {timbre_short} timbre.",
                {**base_asserted, "pace": pace, "timbre": timbre})

    if family == "prose":
        if variant == 0:
            return (f"This is {an} {gn} with a {reg_adj} voice and a {range_adj} pitch range. "
                    f"{_PRONOUN[g]} speaks at a {pace_adj} pace with {energy_adj} energy, and the timbre is {timbre_adj}.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy, "timbre": timbre})
        if variant == 1:
            return (f"This is {an} {gn} with a {reg_adj} voice. "
                    f"{_PRONOUN[g]} speaks at a {pace_adj} pace, and the timbre is {timbre_adj}.",
                    {**asserted, "pace": pace, "timbre": timbre})
        if variant == 2:
            return (f"This is {an} {gn} with a {reg_adj} voice and a {range_adj} pitch range. "
                    f"{_PRONOUN[g]} speaks at a {pace_adj} pace with {energy_adj} energy.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy})
        return (f"This is {an} {gn}; {_PRONOUN[g].lower()} speaks at a {pace_adj} pace, and the timbre is {timbre_adj}.",
                {**base_asserted, "pace": pace, "timbre": timbre})

    if family == "first_person":
        if variant == 0:
            return (f"I'm {an} {gn} with a {reg_adj} voice and a {range_adj} pitch range. "
                    f"I speak at a {pace_adj} pace with {energy_adj} energy, and my tone is {timbre_adj}.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy, "timbre": timbre})
        if variant == 1:
            return (f"I'm {an} {gn} with a {reg_adj} voice. "
                    f"I speak at a {pace_adj} pace, and my tone is {timbre_adj}.",
                    {**asserted, "pace": pace, "timbre": timbre})
        if variant == 2:
            return (f"I'm {an} {gn} with a {reg_adj} voice and a {range_adj} pitch range. "
                    f"I speak at a {pace_adj} pace with {energy_adj} energy.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy})
        return (f"I'm {an} {gn}, and I speak at a {pace_adj} pace; my tone is {timbre_adj}.",
                {**base_asserted, "pace": pace, "timbre": timbre})

    if family == "contrast":
        reg_c = _slot(_REG_CONTRAST, (g, reg), *hk)
        rng_c = _slot(_RANGE_CONTRAST, rng, *hk)
        pace_c = _slot(_PACE_CONTRAST, pace, *hk)
        en_c = _slot(_ENERGY_CONTRAST, energy, *hk)
        ti_c = _slot(_TIMBRE_CONTRAST, timbre, *hk)
        subject = f"{an.title()} {gn}'s voice, {reg_c}"
        if variant == 0:
            return (f"{subject}, with {rng_c}. "
                    f"{_PRONOUN[g]} {pace_c}, {en_c}, and {ti_c}.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy, "timbre": timbre})
        if variant == 1:
            return (f"{subject}. {_PRONOUN[g]} {pace_c}, and {ti_c}.",
                    {**asserted, "pace": pace, "timbre": timbre})
        if variant == 2:
            return (f"{subject}, with {rng_c}. {_PRONOUN[g]} {pace_c}, and {en_c}.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy})
        return (f"{an.title()} {gn}'s voice. {_PRONOUN[g]} {pace_c}, and {ti_c}.",
                {**base_asserted, "pace": pace, "timbre": timbre})

    if family == "brief":
        reg_b = _slot(_REG_BRIEF, (g, reg), *hk)
        range_b = _slot(_RANGE_BRIEF, rng, *hk)
        pace_b = _slot(_PACE_BRIEF, pace, *hk)
        energy_b = _slot(_ENERGY_BRIEF, energy, *hk)
        timbre_b = _slot(_TIMBRE_BRIEF, timbre, *hk)
        base = f"Voice brief - {_ACCENT_CODE[a]}, {ga}; register: {reg_b}"
        if variant == 0:
            return (f"{base}; pitch range: {range_b}; pace: {pace_b}; energy: {energy_b}; timbre: {timbre_b}.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy, "timbre": timbre})
        if variant == 1:
            return (f"{base}; pace: {pace_b}; timbre: {timbre_b}.",
                    {**asserted, "pace": pace, "timbre": timbre})
        if variant == 2:
            return (f"{base}; pitch range: {range_b}; pace: {pace_b}; energy: {energy_b}.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy})
        return (f"Voice brief - {_ACCENT_CODE[a]}, {ga}; pace: {pace_b}; timbre: {timbre_b}.",
                {**base_asserted, "pace": pace, "timbre": timbre})

    if family == "flowing":
        pace_f = _slot(_PACE_FLOW, pace, *hk)
        range_f = _slot(_RANGE_FLOW, rng, *hk)
        energy_f = _slot(_ENERGY_FLOW, energy, *hk)
        timbre_f = _slot(_TIMBRE_FLOW, timbre, *hk)
        head = f"The voice sounds like {an} {gn} with a {reg_adj} voice."
        if variant == 0:
            return (f"{head} The delivery is {pace_f}, the pitch range is {range_f}, "
                    f"the energy is {energy_f}, and the tone is {timbre_f}.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy, "timbre": timbre})
        if variant == 1:
            return (f"{head} The delivery is {pace_f}, and the tone is {timbre_f}.",
                    {**asserted, "pace": pace, "timbre": timbre})
        if variant == 2:
            return (f"{head} The delivery is {pace_f}, the pitch range is {range_f}, and the energy is {energy_f}.",
                    {**asserted, "range": rng, "pace": pace, "energy": energy})
        return (f"The voice sounds like {an} {gn}. The delivery is {pace_f}, and the tone is {timbre_f}.",
                {**base_asserted, "pace": pace, "timbre": timbre})

    raise ValueError(f"unknown family {family!r}")


# Sparse / attribute-subset captions (train only). These make many training
# speakers share a caption, so the encoder learns compositional attribute
# semantics and the conditional pools become genuinely multi-speaker. They are
# not used as synthesis-eval captions.
SPARSE_VARIANTS = 17
_REG_PRED = {
    ("female", "low"): ["low-pitched", "low-register"], ("female", "mid"): ["mid-range", "mid-pitched"],
    ("female", "high"): ["high-pitched", "high-register"], ("male", "low"): ["deep", "low-pitched"],
    ("male", "mid"): ["mid-range", "mid-low"], ("male", "high"): ["higher-pitched", "high-register"],
}
_REG_STANDALONE = {
    ("female", "low"): ["low", "low-pitched"], ("female", "mid"): ["mid-range", "middle"],
    ("female", "high"): ["high", "high-pitched"], ("male", "low"): ["deep", "low"],
    ("male", "mid"): ["mid-range", "mid-low"], ("male", "high"): ["higher", "higher-pitched"],
}


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def render_sparse_caption(variant: int, labels: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    g, a = labels["gender"], labels["accent"]
    gn, ga = _GENDER_NOUN[g], _GENDER_ADJ[g]
    an = _a_an(_ACCENT_ADJ[a])
    anc = _ACCENT_ADJ[a]
    hk = ("sparse", variant, g, a, labels["register"], labels["range"], labels["pace"], labels["energy"], labels["timbre"])
    reg_short = _slot(_REG_SHORT, (g, labels["register"]), *hk)
    reg_adj = _slot(_REG_ADJ, (g, labels["register"]), *hk)
    reg_pred = _slot(_REG_PRED, (g, labels["register"]), *hk)
    reg_std = _slot(_REG_STANDALONE, (g, labels["register"]), *hk)
    range_adj = _slot(_RANGE_ADJ, labels["range"], *hk)
    pace_adj = _slot(_PACE_ADJ, labels["pace"], *hk)
    pace_short = _slot(_PACE_SHORT, labels["pace"], *hk)
    energy_adj = _slot(_ENERGY_ADJ, labels["energy"], *hk)
    energy_short = _slot(_ENERGY_SHORT, labels["energy"], *hk)
    timbre_adj = _slot(_TIMBRE_ADJ, labels["timbre"], *hk)
    timbre_short = _slot(_TIMBRE_SHORT, labels["timbre"], *hk)
    base = {"gender": g, "accent": a}
    v = variant
    if v == 0:
        return f"{anc} {ga} voice, {reg_pred}.", {**base, "register": labels["register"]}
    if v == 1:
        return f"{anc} {ga} voice, {pace_short} pace.", {**base, "pace": labels["pace"]}
    if v == 2:
        return f"{anc} {ga} voice, {energy_short} energy.", {**base, "energy": labels["energy"]}
    if v == 3:
        return f"{anc} {ga} voice, {timbre_short} timbre.", {**base, "timbre": labels["timbre"]}
    if v == 4:
        return f"{anc} {ga} voice, {range_adj} pitch range.", {**base, "range": labels["range"]}
    if v == 5:
        return f"{_cap(an)} {gn}'s voice with a {timbre_adj} timbre.", {**base, "timbre": labels["timbre"]}
    if v == 6:
        return f"{_cap(an)} {gn}'s voice at a {pace_adj} pace.", {**base, "pace": labels["pace"]}
    if v == 7:
        return f"{_cap(an)} {gn}'s voice with {energy_adj} energy.", {**base, "energy": labels["energy"]}
    if v == 8:
        return f"{_cap(an)} {gn}'s voice in a {reg_std} register.", {**base, "register": labels["register"]}
    if v == 9:
        return f"{_cap(an)} {gn}'s voice with a {range_adj} pitch range.", {**base, "range": labels["range"]}
    if v == 10:
        return f"{anc} {ga} voice: {reg_short}, {timbre_short} timbre.", {**base, "register": labels["register"], "timbre": labels["timbre"]}
    if v == 11:
        return f"{anc} {ga} voice: {pace_short} pace, {energy_short} energy.", {**base, "pace": labels["pace"], "energy": labels["energy"]}
    if v == 12:
        return f"{anc} {ga} voice: {range_adj} pitch range, {timbre_short} timbre.", {**base, "range": labels["range"], "timbre": labels["timbre"]}
    if v == 13:
        return f"{anc} {ga} voice: {reg_short}, {pace_short} pace.", {**base, "register": labels["register"], "pace": labels["pace"]}
    if v == 14:
        return f"{anc} {ga} voice: {energy_short} energy, {timbre_short} timbre.", {**base, "energy": labels["energy"], "timbre": labels["timbre"]}
    if v == 15:
        return f"{anc} {ga} voice.", base
    if v == 16:
        return f"{_cap(an)} {gn}'s voice.", base
    raise ValueError(f"unknown sparse variant {v}")


# The `flowing` template family is held out completely (all 4 variants, all
# voices) and is the primary synthesis caption; the other five families are
# used as training templates (plus sparse attribute-subset captions and
# synthetic attribute-grid compositions).
TRAIN_FAMILIES = ["stack", "prose", "first_person", "contrast", "brief"]
HELDOUT_FAMILIES = ["flowing"]
ALL_FAMILIES = TRAIN_FAMILIES + HELDOUT_FAMILIES
EVAL_CAPTION_IDS = ["F6_v0", "F4_v0", "F4_v1", "F5_v0", "S_stack_v0"]
PRIMARY_CAPTION_ID = "F6_v0"
PRIMARY_CAPTION_KEY = ("flowing", 0)
FAMILY_CODE = {"contrast": "F4", "brief": "F5", "flowing": "F6", "stack": "S_stack"}


def build_description_corpus(profiles: Mapping[str, dict], split: Mapping[str, list[str]]) -> tuple[list[dict], dict]:
    """Generate the full caption corpus (train/dev/test/train_heldout splits)."""
    rows: list[dict] = []
    for voice in sorted(profiles):
        p = profiles[voice]
        speaker_split = p["split"]
        families = list(ALL_FAMILIES)
        if speaker_split == "train":
            families.append("sparse")
        for fam in families:
            is_heldout = fam in HELDOUT_FAMILIES
            variants = range(SPARSE_VARIANTS) if fam == "sparse" else range(4)
            for variant in variants:
                if fam == "sparse":
                    text, asserted = render_sparse_caption(variant, p["labels"])
                else:
                    text, asserted = render_caption(fam, variant, p["labels"])
                if speaker_split == "train":
                    desc_split = "train_heldout" if is_heldout else "train"
                    use = "train" if not is_heldout else "eval_template"
                else:
                    desc_split = speaker_split  # dev or test
                    use = "eval"
                row = {
                    "id": f"{voice}__{fam}_v{variant}",
                    "voice": voice,
                    "speaker_split": speaker_split,
                    "split": desc_split,
                    "use": use,
                    "family": fam,
                    "variant": variant,
                    "text": text,
                    "asserted": asserted,
                    "labels": p["labels"],
                    "target_values": p["values"],
                    "synthetic_caption": True,
                    "provenance": "template caption generated from measured acoustic attributes (not human-authored)",
                }
                rows.append(row)
    # note: variants 0..3 per family; variants 0-2 cover full / omit-range+energy /
    # omit-timbre compositions, variant 3 asserts only gender, accent, pace and
    # timbre (more ambiguous target pools for conditional-distribution learning).
    # attach short eval caption ids (F4_v0 etc.) for convenience
    for r in rows:
        if r["family"] in FAMILY_CODE:
            r["eval_caption_id"] = f"{FAMILY_CODE[r['family']]}_v{r['variant']}"
    caption_counts = Counter(r["text"] for r in rows if r["split"] == "train")
    stats = {
        "schema": "paradee-voice/design-corpus/v1",
        "n_voices": len(profiles),
        "n_rows": len(rows),
        "n_captions_total": len({r["text"] for r in rows}),
        "splits": {
            "train": {"n_rows": sum(r["split"] == "train" for r in rows),
                      "voices": sorted({r["voice"] for r in rows if r["split"] == "train"})},
            "train_heldout": {"n_rows": sum(r["split"] == "train_heldout" for r in rows),
                              "voices": sorted({r["voice"] for r in rows if r["split"] == "train_heldout"})},
            "dev": {"n_rows": sum(r["split"] == "dev" for r in rows),
                    "voices": sorted({r["voice"] for r in rows if r["split"] == "dev"})},
            "test": {"n_rows": sum(r["split"] == "test" for r in rows),
                     "voices": sorted({r["voice"] for r in rows if r["split"] == "test"})},
        },
        "train_unique_captions": len(caption_counts),
        "train_pool_sizes": {"min": min(caption_counts.values()) if caption_counts else 0,
                             "max": max(caption_counts.values()) if caption_counts else 0,
                             "mean": float(np.mean(list(caption_counts.values()))) if caption_counts else 0.0,
                             "n_multi_voice": int(sum(v > 1 for v in caption_counts.values()))},
        "eval_caption_ids": EVAL_CAPTION_IDS,
        "primary_caption_id": PRIMARY_CAPTION_ID,
        "attribute_thresholds": THRESHOLDS,
        "attribute_measurement": ATTRIBUTE_MEASUREMENT,
        "families": {"train": TRAIN_FAMILIES, "heldout": HELDOUT_FAMILIES},
        "synthetic_caption_warning": (
            "All descriptions are synthetic template captions generated from measured acoustic attributes; "
            "they are not human-authored ground truth and assert no age, personality, emotion or accent realisation."),
    }
    return rows, stats


_ORDINAL = {a: {lab: i for i, lab in enumerate(ATTRIBUTE_LABELS[a])}
            for a in ["register", "range", "pace", "energy", "timbre"]}
_ATTR_WEIGHTS = {"gender": 2.0, "accent": 1.0, "register": 1.5, "range": 1.0,
                 "pace": 0.8, "energy": 1.2, "timbre": 1.2}


def _attr_similarity(attr: str, a: str, b: str) -> float:
    if attr in ("gender", "accent"):
        return 1.0 if a == b else 0.0
    d = abs(_ORDINAL[attr][a] - _ORDINAL[attr][b])
    if d == 0:
        return 1.0
    if d == 1:
        return 0.5
    return 0.0


def combo_target_weights(labels: Mapping[str, str], train_profiles: Mapping[str, dict],
                         kappa: float = 2.2, min_weight: float = 0.008) -> dict[str, float]:
    """Soft attribute-match weights over training speakers for an attribute combo.

    The target conditional distribution for a synthetic attribute composition is
    a soft mixture of *training* speaker reference features: exact attribute
    matches dominate, ordinal neighbours contribute less, and mismatched gender
    or accent is heavily down-weighted. No dev/test speaker features are used.
    """
    scores = {}
    for v, p in train_profiles.items():
        sc = sum(_ATTR_WEIGHTS[a] * _attr_similarity(a, labels[a], p["labels"][a]) for a in ATTRIBUTES)
        scores[v] = sc
    mx = max(scores.values())
    raw = {v: float(np.exp(kappa * (sc - mx))) for v, sc in scores.items()}
    tot = sum(raw.values())
    w = {v: x / tot for v, x in raw.items()}
    keep = {v: x for v, x in w.items() if x >= min_weight}
    if not keep:
        best = max(w, key=w.get)
        keep = {best: 1.0}
    tot = sum(keep.values())
    return {v: x / tot for v, x in keep.items()}


def generate_combo_captions(profiles: Mapping[str, dict], train_voices: Sequence[str],
                            templates_per_combo: int = 3, max_combos: int = 0,
                            seed: int = 20261215) -> list[dict]:
    """Synthetic full-attribute composition captions over the 7-attribute grid.

    There are 2*2*3^5 = 972 possible label combinations. Combinations realised by
    an actual training speaker are covered by that speaker's real captions; all
    other combinations get `templates_per_combo` captions drawn from the training
    template families, with target weights over training speakers from
    `combo_target_weights`. This is the compositional data augmentation that lets
    the text encoder learn attribute semantics with only 20 training speakers.
    """
    import itertools
    train_profiles = {v: profiles[v] for v in train_voices}
    realized = {tuple(profiles[v]["labels"][a] for a in ATTRIBUTES) for v in train_voices}
    combos = [dict(zip(ATTRIBUTES, vals)) for vals in itertools.product(*[ATTRIBUTE_LABELS[a] for a in ATTRIBUTES])]
    rng = random.Random(seed)
    rows: list[dict] = []
    idx = 0
    for labels in combos:
        if tuple(labels[a] for a in ATTRIBUTES) in realized:
            continue
        if max_combos and len({r["combo_idx"] for r in rows}) >= max_combos:
            break
        w = combo_target_weights(labels, train_profiles)
        fams = []
        for j in range(templates_per_combo):
            fam = TRAIN_FAMILIES[(idx + 2 * j) % len(TRAIN_FAMILIES)]
            if fam not in fams:
                fams.append(fam)
        for j, fam in enumerate(fams):
            text, asserted = render_caption(fam, 0, labels)
            rows.append({
                "id": f"combo{idx:04d}__{fam}_v0", "voice": None, "speaker_split": None,
                "split": "combo_train", "use": "train", "family": fam, "variant": 0,
                "text": text, "asserted": asserted, "labels": dict(labels),
                "target_weights": {v: float(x) for v, x in w.items()},
                "synthetic_caption": True, "synthetic_combo": True, "combo_idx": idx,
                "provenance": "synthetic attribute-grid composition caption (not human-authored); targets are soft mixtures of training speakers only",
            })
        idx += 1
    rng.shuffle(rows)
    return rows


def build_training_targets(rows: Sequence[dict], profiles: Mapping[str, dict]) -> list[dict]:
    """Group *training-split* captions into (caption -> target feature pool) examples.

    A caption asserts a subset of attributes. All training speakers matching
    those asserted attributes share that caption string, so the conditional
    target distribution p(features | caption) is the union of their reference
    features. Captions from held-out families/templates are never included.
    """
    train_rows = [r for r in rows if r["split"] == "train"]
    by_text: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        by_text[r["text"]].append(r)
    examples = []
    for text, group in sorted(by_text.items()):
        voices = sorted({r["voice"] for r in group})
        rich = np.concatenate([profiles[v]["rich_per_ref"] for v in voices], axis=0).astype(np.float32)
        desc = np.stack([profiles[v]["descriptors_mean"] for v in voices], axis=0).astype(np.float32)
        examples.append({"text": text, "voices": voices, "asserted": group[0]["asserted"],
                         "rich": rich, "weights": np.ones(len(rich), dtype=np.float32),
                         "desc_mean": desc.mean(0),
                         "family": group[0]["family"], "variant": group[0]["variant"],
                         "synthetic_combo": False})
    return examples


# ---------------------------------------------------------------------------
# Feature space: standardisation + PCA projection (fit on train refs only)
# ---------------------------------------------------------------------------


class FeatureSpace:
    """Standardise 290-d rich features and fit a PCA projection on train refs."""

    def __init__(self, feature_mean: np.ndarray, feature_std: np.ndarray,
                 components: np.ndarray, explained_variance: np.ndarray,
                 pca_mean: np.ndarray | None = None):
        self.feature_mean = np.asarray(feature_mean, dtype=np.float32)
        self.feature_std = np.asarray(feature_std, dtype=np.float32)
        self.components = np.asarray(components, dtype=np.float32)  # [d, 290] orthonormal rows
        self.explained_variance = np.asarray(explained_variance, dtype=np.float32)
        self.pca_mean = np.zeros_like(self.feature_mean) if pca_mean is None else np.asarray(pca_mean, dtype=np.float32)
        self.d = int(self.components.shape[0])

    @classmethod
    def fit(cls, rich_train: np.ndarray, z_dim: int = 32, eps: float = 1e-6) -> "FeatureSpace":
        X = np.asarray(rich_train, dtype=np.float64)
        mean = X.mean(0)
        sd = X.std(0)
        sd = np.where(sd < eps, 1.0, sd)
        Z = (X - mean) / sd
        pca_mean = Z.mean(0)  # ~0 for train refs
        Zc = Z - pca_mean
        U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
        d = int(min(z_dim, Vt.shape[0]))
        components = Vt[:d]
        ev = (S[:d] ** 2) / max(len(X) - 1, 1)
        return cls(mean, sd, components, ev, pca_mean)

    # -- standardised feature space ---------------------------------------
    def standardize(self, f: np.ndarray) -> np.ndarray:
        return (np.asarray(f, dtype=np.float32) - self.feature_mean) / self.feature_std

    def destandardize(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float32) * self.feature_std + self.feature_mean

    # -- PCA code space (unwhitened, units = std of each PC) --------------
    def pca_encode(self, f: np.ndarray) -> np.ndarray:
        z = self.standardize(f) - self.pca_mean
        return z @ self.components.T

    def pca_decode(self, code: np.ndarray) -> np.ndarray:
        z = np.asarray(code, dtype=np.float32) @ self.components + self.pca_mean
        f = self.destandardize(z)
        return postprocess_features(f)

    def reconstruct(self, f: np.ndarray) -> np.ndarray:
        return self.pca_decode(self.pca_encode(f))


def postprocess_features(f: np.ndarray) -> np.ndarray:
    """Repair projection/sampling output to a valid rich feature vector.

    The ECAPA block (first 192 dims) must remain L2-normalised; the descriptor
    block is left as projected. Works on [D] or [N,D].
    """
    f = np.asarray(f, dtype=np.float32).copy()
    single = f.ndim == 1
    if single:
        f = f[None]
    e = f[:, :192]
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
    f[:, :192] = e
    return f[0] if single else f


# ---------------------------------------------------------------------------
# Char tokenizer + design encoder model
# ---------------------------------------------------------------------------


class CharTokenizer:
    """Whitespace-preserving lowercase character tokenizer."""

    def __init__(self, vocab: Sequence[str]):
        self.itos = list(vocab)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_id = self.stoi["<pad>"]
        self.unk_id = self.stoi["<unk>"]

    @classmethod
    def fit(cls, texts: Iterable[str]) -> "CharTokenizer":
        chars = sorted({c for t in texts for c in t.lower()})
        return cls(["<pad>", "<unk>"] + chars)

    def encode(self, text: str, max_len: int = 256) -> tuple[list[int], list[bool]]:
        ids = [self.stoi.get(c, self.unk_id) for c in text.lower()[:max_len]]
        mask = [False] * len(ids)
        return ids, mask

    def batch(self, texts: Sequence[str], max_len: int = 256):
        enc = [self.encode(t, max_len) for t in texts]
        T = max(1, max(len(ids) for ids, _ in enc))
        ids = np.full((len(texts), T), self.pad_id, dtype=np.int64)
        mask = np.ones((len(texts), T), dtype=bool)
        for i, (seq, _) in enumerate(enc):
            ids[i, :len(seq)] = seq
            mask[i, :len(seq)] = False
        return ids, mask

    def state_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_state_dict(cls, d: Mapping) -> "CharTokenizer":
        return cls(d["itos"])


ATTR_CLASSES = {a: list(ATTRIBUTE_LABELS[a]) for a in ATTRIBUTES}
ATTR_SIZES = {a: len(v) for a, v in ATTR_CLASSES.items()}
ATTR_OFFSETS = {}
_off = 0
for _a in ATTRIBUTES:
    ATTR_OFFSETS[_a] = _off
    _off += ATTR_SIZES[_a]
ATTR_TOTAL_LOGITS = _off


def build_encoder(vocab_size: int, z_dim: int, d_model: int = 128, n_heads: int = 4,
                  n_layers: int = 3, max_len: int = 320, dropout: float = 0.1):
    """Compact description encoder: TextStyleEncoder variant -> Gaussian + attr logits.

    Extends `TextStyleEncoder` with a small auxiliary attribute-classification
    head (`attr_head`) on the pooled hidden state. The head is trained with the
    asserted caption attributes and is used only as training supervision and as
    a diagnostic; at inference the conditional Gaussian (mu, logvar) is what
    drives synthesis. Total parameters ~0.66M.
    """
    from .models import TextStyleEncoder
    import torch.nn as nn

    class _DesignTextEncoder(TextStyleEncoder):
        def __init__(self):
            super().__init__(vocab_size=vocab_size, z_dim=z_dim, d_model=d_model, n_heads=n_heads,
                             n_layers=n_layers, max_len=max_len, dropout=dropout)
            self.attr_head = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model, ATTR_TOTAL_LOGITS),
            )

        def forward(self, tokens, pad_mask=None):
            import torch
            B, T = tokens.shape
            pos = torch.arange(T, device=tokens.device)[None]
            x = self.tok(tokens) + self.pos(pos)
            x = self.enc(x, src_key_padding_mask=pad_mask)
            if pad_mask is not None:
                keep = (~pad_mask).float().unsqueeze(-1)
                x = (x * keep).sum(1) / keep.sum(1).clamp_min(1.0)
            else:
                x = x.mean(1)
            h = self.norm(x)
            mu, logvar = self.head(h).chunk(2, dim=-1)
            logits = self.attr_head(h)
            return mu, logvar.clamp(-8.0, 4.0), logits

    return _DesignTextEncoder()


def attr_head_to_labels(logits: np.ndarray) -> list[dict[str, str]]:
    """Decode attr_head logits [N, ATTR_TOTAL_LOGITS] to per-attribute labels."""
    out = []
    for row in np.asarray(logits):
        d = {}
        for a in ATTRIBUTES:
            o = ATTR_OFFSETS[a]
            seg = row[o:o + ATTR_SIZES[a]]
            d[a] = ATTR_CLASSES[a][int(np.argmax(seg))]
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Conditional Gaussian design model (inference-facing wrapper)
# ---------------------------------------------------------------------------


@dataclass
class DesignModel:
    """Trained description -> conditional Gaussian over a feature code.

    Two arms are supported:
      * "pca":    z in R^d (whitened PCA code of standardised 290-d features);
                  project(z) maps back to 290-d and re-normalises ECAPA.
      * "direct": z in R^290 (standardised rich feature vector); no projection.
    """

    arch: str
    tokenizer: CharTokenizer
    encoder: Any  # torch module
    feature_space: FeatureSpace | None
    z_mean: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    z_std: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.float32))
    meta: dict = field(default_factory=dict)

    def _encode_tokens(self, texts: Sequence[str], batch_size: int = 64):
        import torch
        texts = list(texts)
        mus, lvs, lgs = [], [], []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            ids, mask = self.tokenizer.batch(chunk, max_len=self.meta.get("max_len", 400))
            with torch.no_grad():
                out = self.encoder(torch.from_numpy(ids), torch.from_numpy(mask))
            mus.append(out[0].numpy())
            lvs.append(out[1].numpy())
            lgs.append(out[2].numpy())
        return np.concatenate(mus, 0), np.concatenate(lvs, 0), np.concatenate(lgs, 0)

    def attribute_logits(self, texts: Sequence[str]) -> np.ndarray:
        """Auxiliary attribute-head logits [N, ATTR_TOTAL_LOGITS] (for diagnostics)."""
        return self._encode_tokens(texts)[2]

    def predicted_attribute_labels(self, texts: Sequence[str]) -> list[dict[str, str]]:
        return attr_head_to_labels(self.attribute_logits(texts))

    def conditional(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (mu, sigma) of the *raw* code-space conditional Gaussian."""
        mu, logvar, _ = self._encode_tokens(texts)
        sigma = np.exp(0.5 * logvar)
        return mu.astype(np.float32), sigma.astype(np.float32)

    def sample_codes(self, texts: Sequence[str], seeds: Sequence[int] | int = 0,
                     deterministic: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample code vectors for each text with per-text seeds.

        Returns (codes [N,d], mu [N,d], sigma [N,d]). With deterministic=True,
        codes = mu (the point-projection arm). Seeds are applied per text in
        order: seed s for text i draws eps from numpy default_rng(seed_i).
        """
        if isinstance(seeds, int):
            seeds = [seeds] * len(texts)
        mu, sigma = self.conditional(texts)
        if deterministic:
            return mu.copy(), mu, sigma
        codes = np.empty_like(mu)
        for i, s in enumerate(seeds):
            rng = np.random.default_rng(int(s))
            eps = rng.standard_normal(mu.shape[1]).astype(np.float32)
            codes[i] = mu[i] + sigma[i] * eps
        return codes, mu, sigma

    def decode_features(self, codes: np.ndarray) -> np.ndarray:
        codes = np.asarray(codes, dtype=np.float32)
        single = codes.ndim == 1
        if single:
            codes = codes[None]
        if self.arch == "pca":
            assert self.feature_space is not None
            # codes are in whitened PCA space: unwhiten then project
            unwhitened = codes * np.sqrt(self.feature_space.explained_variance + 1e-12)
            f = np.stack([self.feature_space.pca_decode(c) for c in unwhitened], axis=0)
        else:
            assert self.feature_space is not None
            f = postprocess_features(self.feature_space.destandardize(codes))
        return f[0] if single else f

    def features_for(self, texts: Sequence[str], seeds: Sequence[int] | int = 0,
                     deterministic: bool = False) -> dict:
        codes, mu, sigma = self.sample_codes(texts, seeds=seeds, deterministic=deterministic)
        feats = self.decode_features(codes)
        mu_feats = self.decode_features(mu)
        return {"codes": codes, "mu": mu, "sigma": sigma, "features": feats,
                "mu_features": mu_feats, "texts": list(texts)}

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path, extra: dict | None = None) -> None:
        import torch
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "paradee-voice/design-model/v1",
            "arch": self.arch,
            "meta": {**self.meta, **(extra or {})},
            "tokenizer": self.tokenizer.state_dict(),
            "encoder": self.encoder.state_dict(),
            "z_mean": self.z_mean,
            "z_std": self.z_std,
        }
        if self.feature_space is not None:
            payload["feature_space"] = {
                "feature_mean": self.feature_space.feature_mean,
                "feature_std": self.feature_space.feature_std,
                "components": self.feature_space.components,
                "explained_variance": self.feature_space.explained_variance,
                "pca_mean": self.feature_space.pca_mean,
                "d": self.feature_space.d,
            }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "DesignModel":
        import torch
        payload = torch.load(path, map_location="cpu", weights_only=False)
        meta = payload["meta"]
        tokenizer = CharTokenizer.from_state_dict(payload["tokenizer"])
        encoder = build_encoder(vocab_size=len(tokenizer.itos), z_dim=int(meta["z_dim"]),
                                d_model=int(meta.get("d_model", 128)), n_heads=int(meta.get("n_heads", 4)),
                                n_layers=int(meta.get("n_layers", 3)), max_len=int(meta.get("max_len", 320)),
                                dropout=float(meta.get("dropout", 0.1)))
        encoder.load_state_dict(payload["encoder"])
        encoder.eval()
        fs = None
        if "feature_space" in payload:
            p = payload["feature_space"]
            fs = FeatureSpace(p["feature_mean"], p["feature_std"], p["components"],
                              p["explained_variance"], p.get("pca_mean"))
        return cls(arch=payload["arch"], tokenizer=tokenizer, encoder=encoder, feature_space=fs,
                   z_mean=np.asarray(payload.get("z_mean", np.zeros(0))),
                   z_std=np.asarray(payload.get("z_std", np.ones(0))), meta=meta)


# ---------------------------------------------------------------------------
# Sampling / synthesis helpers
# ---------------------------------------------------------------------------


def synthesize_onnx(session, vocab: Mapping[str, int], phonemes: str, features: np.ndarray,
                    speed: float = 1.0) -> np.ndarray:
    """Deterministic int8 ONNX synthesis given feature vector [290]."""
    ids = [0] + [vocab[c] for c in phonemes if c in vocab] + [0]
    feed = {
        "input_ids": np.array([ids], dtype=np.int64),
        "speed": np.array([speed], dtype=np.float32),
        "features": np.asarray(features, dtype=np.float32).reshape(1, -1),
    }
    return session.run(None, feed)[0][0].astype(np.float32)


def make_onnx_session(model_path: str | Path, threads: int = 4):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------------
# Baseline selection: nearest stock training voice for a set of attribute labels
# ---------------------------------------------------------------------------


def attribute_distance(profile_a: Mapping[str, dict], profile_b: Mapping[str, dict],
                       train_profiles: Mapping[str, dict], weights: Mapping[str, float] | None = None) -> float:
    """Standardised acoustic-attribute distance between two voices.

    Uses only the measured, describable attributes (not ECAPA identity):
    F0 mean, F0 std, phoneme rate, RMS, spectral tilt.
    """
    weights = weights or {"f0_mean": 1.0, "f0_std": 0.5, "phoneme_rate": 0.5, "rms": 0.5, "tilt_mean": 0.5}
    keys = list(weights)
    vals = np.array([[train_profiles[v]["values"][k] for k in keys] for v in train_profiles], dtype=np.float64)
    mu = vals.mean(0)
    sd = vals.std(0) + 1e-9
    va = np.array([profile_a["values"][k] for k in keys], dtype=np.float64)
    vb = np.array([profile_b["values"][k] for k in keys], dtype=np.float64)
    w = np.array([weights[k] for k in keys], dtype=np.float64)
    return float(np.sqrt((w * ((va - vb) / sd) ** 2).sum()))


def select_stock_baselines(profiles: Mapping[str, dict], train_voices: Sequence[str],
                           match_metadata: bool = True) -> dict[str, dict]:
    """For each voice, pick the closest training stock voice for attribute design.

    match_metadata=True restricts candidates to the same gender and accent (both
    are asserted in every caption); match_metadata=False is the unconstrained
    acoustic nearest neighbour. Returns {voice: {stock_voice, distance, ...}}.
    """
    train_profiles = {v: profiles[v] for v in train_voices}
    out = {}
    for v in sorted(profiles):
        cands = [t for t in train_voices
                 if (not match_metadata) or (profiles[t]["gender"] == profiles[v]["gender"]
                                             and profiles[t]["accent"] == profiles[v]["accent"])]
        if not cands:
            cands = list(train_voices)
        dists = {t: attribute_distance(profiles[v], profiles[t], train_profiles) for t in cands}
        best = min(dists, key=dists.get)
        out[v] = {"stock_voice": best, "distance": dists[best],
                  "candidates": sorted(cands),
                  "ranked": sorted(dists.items(), key=lambda kv: kv[1])}
    return out


# ---------------------------------------------------------------------------
# Evaluation helpers (calibrated thresholds, clusters, ECAPA pair summaries)
# ---------------------------------------------------------------------------


def quantile_threshold(values: Sequence[float], frac: float) -> float:
    """Linear-interpolated quantile (numpy default)."""
    return float(np.quantile(np.asarray(values, dtype=np.float64), frac, method="linear"))


def calibrate_generated_thresholds(profiles: Mapping[str, dict], oracle_values: Mapping[str, Mapping[str, float]],
                                   voices: Sequence[str]) -> dict:
    """Map reference-scale caption thresholds onto the generated-audio scale.

    For each attribute, the caption bin counts among `voices` give the fraction
    below/above each reference threshold. We take the same quantile of the
    *oracle-generated* values (synthesised from the true target features) so
    that generated outputs are judged on the generated scale without letting the
    design outputs define their own thresholds.
    """
    voices = sorted(voices)
    ref = {k: np.array([profiles[v]["values"][k] for v in voices], dtype=np.float64) for k in
           ["f0_mean", "f0_std", "phoneme_rate", "rms", "tilt_mean"]}
    gen = {k: np.array([oracle_values[v][k] for v in voices], dtype=np.float64) for k in ref}
    out: dict[str, dict] = {"note": "thresholds calibrated by matching reference-bin quantiles to oracle-generated quantiles"}

    # register: gender-specific thresholds on f0_mean
    reg = {}
    for gender in ("female", "male"):
        gv = [v for v in voices if profiles[v]["gender"] == gender]
        t = THRESHOLDS["register_f0_hz"][gender]
        frac_low = float(np.mean([profiles[v]["values"]["f0_mean"] < t["low_max"] for v in gv]))
        frac_high = float(np.mean([profiles[v]["values"]["f0_mean"] >= t["high_min"] for v in gv]))
        gvals = np.array([oracle_values[v]["f0_mean"] for v in gv], dtype=np.float64)
        low_thr = quantile_threshold(gvals, frac_low)
        high_thr = quantile_threshold(gvals, 1.0 - frac_high)
        reg[gender] = {"low_max": low_thr, "high_min": high_thr,
                       "ref_frac_low": frac_low, "ref_frac_high": frac_high}
    out["register"] = reg

    # range on f0_std
    t = THRESHOLDS["range_f0_std_hz"]
    frac_narrow = float(np.mean(ref["f0_std"] < t["narrow_max"]))
    frac_wide = float(np.mean(ref["f0_std"] >= t["wide_min"]))
    out["range"] = {"narrow_max": quantile_threshold(gen["f0_std"], frac_narrow),
                    "wide_min": quantile_threshold(gen["f0_std"], 1.0 - frac_wide),
                    "ref_frac_narrow": frac_narrow, "ref_frac_wide": frac_wide}

    # pace on phoneme_rate
    t = THRESHOLDS["pace_phonemes_per_s"]
    frac_slow = float(np.mean(ref["phoneme_rate"] < t["slow_max"]))
    frac_fast = float(np.mean(ref["phoneme_rate"] > t["fast_min"]))
    out["pace"] = {"slow_max": quantile_threshold(gen["phoneme_rate"], frac_slow),
                   "fast_min": quantile_threshold(gen["phoneme_rate"], 1.0 - frac_fast),
                   "ref_frac_slow": frac_slow, "ref_frac_fast": frac_fast}

    # energy on rms
    t = THRESHOLDS["energy_rms"]
    frac_soft = float(np.mean(ref["rms"] < t["soft_max"]))
    frac_strong = float(np.mean(ref["rms"] >= t["strong_min"]))
    out["energy"] = {"soft_max": quantile_threshold(gen["rms"], frac_soft),
                     "strong_min": quantile_threshold(gen["rms"], 1.0 - frac_strong),
                     "ref_frac_soft": frac_soft, "ref_frac_strong": frac_strong}

    # timbre on tilt_mean (warm = more negative)
    t = THRESHOLDS["timbre_tilt"]
    frac_warm = float(np.mean(ref["tilt_mean"] < t["warm_max"]))
    frac_bright = float(np.mean(ref["tilt_mean"] >= t["bright_min"]))
    out["timbre"] = {"warm_max": quantile_threshold(gen["tilt_mean"], frac_warm),
                     "bright_min": quantile_threshold(gen["tilt_mean"], 1.0 - frac_bright),
                     "ref_frac_warm": frac_warm, "ref_frac_bright": frac_bright}
    return out


def label_from_generated(value: float, attr: str, thresholds: Mapping, gender: str | None = None) -> str:
    """Apply generated-scale thresholds to one generated attribute value."""
    if attr == "register":
        t = thresholds["register"][gender]
        return "low" if value < t["low_max"] else ("high" if value >= t["high_min"] else "mid")
    if attr == "range":
        t = thresholds["range"]
        return "narrow" if value < t["narrow_max"] else ("wide" if value >= t["wide_min"] else "medium")
    if attr == "pace":
        t = thresholds["pace"]
        return "slow" if value < t["slow_max"] else ("fast" if value > t["fast_min"] else "medium")
    if attr == "energy":
        t = thresholds["energy"]
        return "soft" if value < t["soft_max"] else ("strong" if value >= t["strong_min"] else "medium")
    if attr == "timbre":
        t = thresholds["timbre"]
        return "warm" if value < t["warm_max"] else ("bright" if value >= t["bright_min"] else "neutral")
    raise ValueError(attr)


def l2_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def pairwise_cosine(X: np.ndarray) -> np.ndarray:
    Xn = l2_normalize(np.asarray(X, dtype=np.float32))
    return Xn @ Xn.T


def cluster_count(mean_embeddings: np.ndarray, threshold: float = 0.5) -> int:
    """Connected components of the graph with cosine similarity >= threshold."""
    S = pairwise_cosine(mean_embeddings)
    n = S.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    return len({find(i) for i in range(n)})


def effective_rank(X: np.ndarray) -> float:
    """Participation ratio of the covariance spectrum of rows of X (centred)."""
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(0, keepdims=True)
    if Xc.shape[0] < 2:
        return 0.0
    s = np.linalg.svd(Xc, compute_uv=False) ** 2
    s = s / max(s.sum(), 1e-12)
    return float(np.exp(-(s * np.log(np.maximum(s, 1e-12))).sum()))


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
