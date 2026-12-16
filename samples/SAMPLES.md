# Working samples

This folder now includes synthetic voices, our own trained language models,
consented own-voice comparisons, and **reference-only** external samples
(Breeze TTS 2, OmniVoice, Pocket TTS). Reference-only models are not shipped.

## New (16 Dec 2026)

- [`compact_control/`](compact_control/) — **our compact voice direction/design
  prototype**: 8M English base + 0.54M from-scratch controller (8.43M params /
  10.56 MB), held-out descriptions; Breeze reference vs base vs ours. Report:
  `docs/COMPACT_VOICE_CONTROL.md`.
- [`breeze_tts/`](breeze_tts/) — **Breeze TTS 2 reference samples** (voice
  design/direction/vocal events; 3.5B research/non-commercial; not shipped; not
  our model).
- [`multilingual/`](multilingual/) — our own 8M models for English/Tamil/
  Hokkien/Malay + reference-only samples for Mandarin/Cantonese/Singlish/
  Manglish; from-scratch plan in `docs/MULTILINGUAL_TRAINING_PLAN.md`.
- [`user_voice/`](user_voice/) — consented own-voice reference + clone
  comparison (full raw recording private; do not impersonate/reuse).

## Earlier samples (synthetic voices only)

All phase1/phase2/pocket clips are **synthetic Kokoro voice identities** or a
CC0 LibriVox character reference, not private speakers. They demonstrate
natural, intelligible English speech and **partial** timbre transfer on unseen
synthetic speakers — not a real-person cloner via our 8M package.

## Baseline (upstream Paradee-8M v1.3 int8, fixed voice)

| File | What it is |
|---|---|
| [`phase1/baseline_af_heart_held000.wav`](phase1/baseline_af_heart_held000.wav) | upstream fixed `af_heart`, held-out sentence `held_000` (24 kHz) |

## Phase-2 continuous conditioning (compact ONNX encoder + synthesis int8)

Single reference clip (3–10 s) → conditional style → held-out sentence
`held_000` (different from the reference). ECAPA is target-vs-reference on the
4 test voices; teacher anchor ≈.916, cross-voice floor ≈.211. Partial transfer.

| Voice | Reference | Generated | ECAPA per-clip |
|---|---|---|---:|
| `af_bella` | [`phase2/ref_af_bella.wav`](phase2/ref_af_bella.wav) | [`phase2/spk_onnx_clone_af_bella_held000.wav`](phase2/spk_onnx_clone_af_bella_held000.wav) | .478 |
| `am_fenrir` | [`phase2/ref_am_fenrir.wav`](phase2/ref_am_fenrir.wav) | [`phase2/spk_onnx_clone_am_fenrir_held000.wav`](phase2/spk_onnx_clone_am_fenrir_held000.wav) | .687 |
| `bf_emma` | [`phase2/ref_bf_emma.wav`](phase2/ref_bf_emma.wav) | [`phase2/spk_onnx_clone_bf_emma_held000.wav`](phase2/spk_onnx_clone_bf_emma_held000.wav) | .257 |
| `bm_george` | [`phase2/ref_bm_george.wav`](phase2/ref_bm_george.wav) | [`phase2/spk_onnx_clone_bm_george_held000.wav`](phase2/spk_onnx_clone_bm_george_held000.wav) | .363 |

## Controls and Phase-1 comparison

- [`phase1/runtime_clone_af_bella_hello.wav`](phase1/runtime_clone_af_bella_hello.wav) —
  local offline runtime, "Hello, how are you today?"
- [`phase1/runtime_clone_af_bella_speed_pause.wav`](phase1/runtime_clone_af_bella_speed_pause.wav) —
  deterministic `[speed=slow]` and `[pause=500ms]` controls.
- `phase1/onnx_compact_clone_*_held000.wav` — Phase-1 compact ONNX on the same
  test voices (lower identity than Phase-2).

## Listening expectations

- Naturalness/intelligibility on synthetic test voices: UTMOS22 4.392,
  UTMOSv2 3.451, large-v3 WER 1.04% (20 held-out sentences/voice).
- Identity: partial and speaker-dependent; not sufficient for a usable cloner.
  Real-speaker anchors are far above the generated similarity
  (`docs/REAL_SPEAKER_PROBE.md`).
- No human MOS/listening study has been performed; no real-speaker or user
  voice samples are published. Reference audio in this folder is synthetic
  Kokoro output (Apache-2.0 teacher; research use only).
