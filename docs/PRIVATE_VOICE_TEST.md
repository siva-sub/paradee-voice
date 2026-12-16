# Private voice test — the user's own voice (consented)

**Status:** 2026-12-16. **Private research use only; do not redistribute the
reference or cloned outputs.** Source: the user's own recording
`/home/siva/Downloads/Siva voice.mp3` (65.27 s, 48 kHz stereo, 320 kbps),
provided explicitly for testing. Converted to 24 kHz mono
(`results/private_voice/siva_voice_24k.wav`); peak 0.999, 20 speech segments,
F0 mean ~132 Hz, 54.3 s total speech.

## Protocol

- Reference: 22.55–30.00 s (7.45 s, `ref_main.wav`); alternate: 52.84–60.34 s
  (7.5 s, `ref_alt.wav`).
- Same-speaker anchors: 15 other segments (1.2–6.1 s) → real anchor ECAPA
  .612 (ref_main) / .597 (ref_alt); WavLM .942 / .934. Cross-voice floor against
  six LibriTTS-R references: ECAPA ≈.015 / −.038; WavLM .435 / .479.
- Targets: upstream `heldout_200` first 20 sentences (same as the real-speaker
  probe); phoneme strings from upstream; synthesised by the offline compact
  ONNX runtime (`ParadeeVoice(backend='continuous')`) from the single reference.
- Bundles: Phase-1 (`models/continuous_pilot`) and Phase-2 speaker-loss
  (`models/continuous_spk`); 20 clips each per reference condition (80 total).
- Metrics: ECAPA and WavLM generated-vs-reference, cross-voice floor, and a
  normalized identity `(gen_same − cross_floor)/(anchor_same − cross_floor)`.

## Result: the current system does not clone this voice

| Bundle / reference | ECAPA gen-vs-ref (per clip) | ECAPA gen-vs-LibriTTS cross | Normalized | WavLM gen-vs-ref | WavLM normalized |
|---|---:|---:|---:|---:|---:|
| Phase-1, ref_main | **−0.018** | .146 | −.056 | .567 | .262 |
| Phase-1, ref_alt | **+0.004** | .134 | +.066 | .674 | .428 |
| Phase-2, ref_main | **−0.034** | .141 | −.083 | .579 | .284 |
| Phase-2, ref_alt | **+0.014** | .119 | +.082 | .692 | .468 |
| Real same-speaker anchor | .612 (main) / .597 (alt) | — | 1.0 | .942 / .934 | 1.0 |

- ECAPA generated audio is **at or below the generic cross-voice floor** and
  nowhere near the same-speaker anchor. There is no identity transfer.
- The user's voice is the most OOD real reference tested: ECAPA z-norm 17.1,
  descriptor mean |z| 3.61 / max 8.55 (compressed dynamics; log-mel std z
  −8.55), nearest synthetic voice af_sky at ECAPA cos .109.
- WavLM is less discriminative (high cross floor); its generated clips are at
  or below the LibriTTS cross floor (cross floor .68 for WavLM), so the apparent
  normalized .26–.47 is not evidence of cloning.
- Phase-2 speaker-loss training did not help; it is slightly worse on ref_main
  and slightly better on ref_alt (both at the floor). Reference choice moves
  ECAPA by ~.05, far less than the .6 anchor gap.
- The model's **naturalness/intelligibility** remains good on the generic
  voices, which is exactly why ASR/UTMOS cannot be used as cloning gates.

## Naturalness / intelligibility on the user's voice outputs

Phase-2 bundle, ref_main, 20 heldout sentences (`scripts/private_voice_metrics.py`,
`results/private_voice_metrics.json`): UTMOS22-strong **4.347**, UTMOSv2 **3.440**,
faster-whisper large-v3 **WER 1.14%** / **CER 0.66%**. The generic outputs are
natural and intelligible — again, ASR/UTMOS do not detect the clone failure.

## Oracle capacity for this voice

Optimising only the native 32+16-d style vectors with the core frozen (200
steps; not a cloning method) reaches ECAPA **.270** (nearest init) / .245 (mean
init) against ref_main, starting from nearest-synthetic retrieval .057. So the
frozen core can partially move toward this voice, but even the oracle is far
below the .612 same-speaker anchor. Accessing that capacity from a reference
feature vector is the real-conditioning problem (see
[PHASE3_EXPERIMENTS.md](PHASE3_EXPERIMENTS.md)).

## Adaptation attempts (zero-shot only)

- **Nearest-synthetic style retrieval** (18-ish train voices; by feature
  similarity): weak for this voice (teacher-ECAPA retrieval .057; compact-bank
  retrieval reported in Phase-3 doc).
- **Real-reference residual mapper** trained on 17 other real speakers (user
  voice held out): best-val checkpoint gives ECAPA −.017 on the user's voice
  (base −.055) — still at the floor; the mapper overfit training speakers. It is
  not used.
- **Per-speaker fine-tuning / oracle style optimisation is prohibited for the
  product path**; the oracle (.270) is reported only as a capacity diagnostic.

## Retrieval, feature corrections and oracle summary

| Method (4 eval sentences unless noted) | ECAPA gen-vs-ref | WavLM |
|---|---:|---:|
| Phase-2 compact ONNX, raw reference (20 sentences) | −.034 / +.014 (main/alt) | .579 / .692 |
| Phase-2 raw feature, adapters (4-sentence baseline) | −.057 | .580 |
| + RMS normalise + descriptor clip ±2 | −.020 | .601 |
| compact-bank retrieval (ECAPA k=1/3, full k=3) | +.062 / +.062 / −.041 | — |
| trained real-reference mapper (17 other real speakers) | −.008 (best val) | .569 |
| **oracle native-style optimisation (not zero-shot)** | **.270** (nearest init) / .245 (mean init) | — |
| real same-speaker anchor | .612 / .597 | .942 / .934 |

None of the zero-shot adaptations moves the user's voice beyond the floor.
The oracle shows the frozen core can partially approach the voice, so the
bottleneck is real-reference feature→style mapping and the native style
capacity, not the vocoder alone.

## Phase-4 real-audio training attempts

The real-audio training pipeline ([PHASE4_EXPERIMENTS.md](PHASE4_EXPERIMENTS.md))
used 15 other LibriTTS-R speakers (user held out) with approximate alignment.
No variant improved the user's voice:
- real text + real decoder: user ECAPA **+0.017** (anchor .612), WER **123%**,
  UTMOS22 **1.29** — audio garbage;
- base text + real decoder: user ECAPA **−0.009**, WER 85%, UTMOS22 1.49;
- real text + base decoder: user ECAPA **−0.021**, WER 14.9%, UTMOS22 2.35;
- real text + student-consistent decoder: user ECAPA +0.027, WER 153%, UTMOS22 1.24;
- base-cond/frozen-core decoders: equal or worse.
The **Phase-2 base bundle remains the only intelligible system**; it still does
not clone this voice. Real-trained checkpoints are experimental on the volume
and are **not** shipped. A usable personal clone will require the larger-data /
exact-alignment / real-teacher path outlined in Phase 4, not small fine-tuning.

## Phase-5 LCV real-training attempts (449 readers / 2.32 h)

Using the CC0 subset of `RPGForgeAI/librivox-character-voices` (449 training
readers, reader-disjoint; [PHASE5_LCV.md](PHASE5_LCV.md)), the user's voice was
still not cloned:
- LCV text-only (full, step1000) + base decoder: user ECAPA **−0.015**
  (normalized −.111; anchor .612), WER **7.14%**, UTMOS22 **3.611** — worse
  than base (WER 0.86%, UTMOS22 4.361) and still near chance identity;
- LCV text frozen-core + base decoder: user ECAPA **−0.004** (normalized −.092),
  WER **8.57%**, UTMOS22 **3.162**;
- LCV real-trained decoders (teacher-real or student-consistent) collapsed on
  every voice (WER ~100%, UTMOS22 1.3); user not evaluated separately as the
  pipeline is unusable.
The base Phase-2 model remains the best usable system for this voice and still
does **not** clone it. LCV-trained checkpoints are experimental and not shipped;
LCV raw audio and real-reader clones are not published.

## Phase-6: first working partial clone (external Pocket TTS)

The user's own voice is now **partially cloned** by the external Kyutai Pocket
TTS small models (in-context reference prompt, no fine-tuning; private test only;
[PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md)):

| Model | Reference | ECAPA gen-vs-ref | normalized | WavLM gen / norm | WER | UTMOS22 |
|---|---|---:|---:|---:|---:|---:|
| Phase-2 base (private before) | 7.45 s | −.038 | −.152 | .579 / .309 | 0.86% | 4.361 |
| Pocket TTS 2m | 7.45 s | .135 | .154 | .757 / .647 | 8.00% | 3.708 |
| Pocket TTS 7m | 7.45 s | .282 | .415 | .812 / .752 | 5.43% | 4.215 |
| Pocket TTS larger-baseline | 7.45 s | .336 | **.510** | .899 / .918 | 5.14% | 4.042 |
| Pocket TTS 7m | 15.15 s concat | .326 | ≈**.493** | .896 / — | — | — |
| Pocket TTS larger-baseline | 15.15 s concat | .366 | ≈**.563** | .945 / — | — | — |

Anchor same = .612 (ECAPA); user real-diff floor .048. A 10–20 s clean reference
helps; larger-baseline + 15.15 s (`ref_main + ref_alt`) is the best private clone so far.
It is still **partial** (anchor .612; normalized ≈.563), not identity-grade,
and quality is lower (WER 5.1%, UTMOS22 4.04 vs base 0.86%/4.36). No per-speaker
fine-tuning or inference-time optimisation was used.

Private listening clips (NOT published; keep local/private, delete on request):
`samples/private_voice/pocket_larger-baseline/`, `pocket_7m/`, `pocket_2m/` (7.45 s ref)
and `pocket_larger-baseline_15sref/`, `pocket_7m_15sref/` (15.15 s concat ref); generated
with `scripts/gen_pocket_eval.py` and the concat test. Public demo uses a **CC0
LibriVox reference** (`samples/pocket_tts/`), not the user's voice.

## Phase-7: our own fine-tuned 7m-LCV on the private voice

Fine-tuning official Pocket TTS 7m on LCV train readers (628 voices / 2.32 h;
no user voice) produced our own checkpoint with user ECAPA **.277** / normalized
**.406**, WavLM .838, WER **5.14%**, UTMOS22 **4.187** — essentially matching
official 7m (.282/.415; WER 5.43%; UTMOS 4.215) and better WER, not better
identity. Larger Pocket baseline (historical) + 15.15 s reference remains the best private clone
(ECAPA .366, ≈.563 normalized; WER 5.14%, UTMOS 4.042). Private clips:
`samples/private_voice/ours7m_s250/` (not published); checkpoint private.

## Listening samples (private)

`samples/private_voice/`: `reference_7p45s.wav`,
`{p1,p2}_{ref_main,ref_alt}_held_{000,001,004}.wav`, plus
`oracle_nearest_held_000..003.wav` (oracle diagnostic),
`mapper_held_000..003.wav` (mapper) and `norm_clip_held_000..003.wav`
(feature correction). Objective metrics say the zero-shot clips are generic
voices, not the user's timbre; the oracle sample is closer but still far from
the reference. Listen as a sanity check, not as a successful clone.

## Files

- Input/processed audio: `results/private_voice/` (not for release).
- Generated clips: `results/private_voice/audio_{p1,p2}_{ref_main,ref_alt}/`.
- Evaluation: `results/private_voice/report.json`, `scripts/private_voice_eval.py`.
- Feature OOD: `results/real_feature_ood.json`; oracle:
  `results/real_oracle_probe_report.json`, `scripts/real_oracle_probe.py`.
- Privacy: raw audio and clones were uploaded only to the private Modal volume
  `/data/runs/private_voice` and kept locally; remove them if the user requests.
