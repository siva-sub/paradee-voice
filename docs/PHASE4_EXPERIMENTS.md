# Phase-4 experiments — real-audio training pipeline and negative result

**Status:** 2026-12-16. Companion docs: [PHASE3_EXPERIMENTS.md](PHASE3_EXPERIMENTS.md),
[PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md), [BENCHMARKS.md](BENCHMARKS.md),
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

Phase 3 showed the real-speaker gap is not the compact encoder: real identity
was near chance (.199 ECAPA per clip vs anchor .676), while per-speaker oracle
styles with the frozen core reached .31–.62 (user .270). Conditioning-only
adaptation (residual mapper on 17 real speakers, retrieval, feature corrections)
did not generalise. Phase 4 therefore built the next logical step: an
**end-to-end real-audio training pipeline** on LibriTTS-R + extra dev.clean
speakers, with the user's own voice held out as a private test.

## 1. Real-audio corpus (`/data/corpus/real_pilot`)

- Speakers: **15 train + 3 dev**, all LibriTTS-R dev.clean (CC BY 4.0):
  - train: `3752, 2803, 2035, 5895, 1988` (5 original probe speakers, 20 anchor
    utterances each) + `1462, 174, 1993, 2277, 2428, 3853, 5338, 5694, 6241,
    8297` (10 extra speakers extracted from shards 2/3, 10 clips each);
  - dev: `2086, 251, 6345`; user `siva` remains external/private.
  - **240 target utterances** (200 train / 40 dev), 2 reference clips per
    speaker; source and transcript provenance in
    `results/real_extra/manifest.json` and `results/real_speaker_probe/data/`.
- Targets per utterance (`scripts/prepare_real_corpus.py`):
  - phoneme IDs from Kokoro/misaki G2P tokens;
  - **approximate word timings** from Whisper large-v3 word timestamps
    (resampled to 16 kHz correctly), with per-token frame allocation at the
    decoder's 40 fps (600 samples/frame; F0/N at 80 Hz) and ≥1 frame per token;
  - **F0** from pyin (65–500 Hz) on the trimmed real audio; unvoiced frames 0;
  - **N** (energy) from frame log-RMS, per-utterance z-scored and mapped to the
    teacher N mean/std (3.16 / 5.16), clipped [-9.5, 8.5];
  - **content target `t_en`** from the Kokoro text encoder for the aligned
    phoneme sequence (text-only, so available for real audio);
  - audio target int16 24 kHz cropped to exactly `600 * F` samples.
- Reference features use the **compact encoder + 98 descriptors** (not teacher
  ECAPA), so training and the offline runtime share the same feature path.
- Known limits: Whisper word timestamps + uniform per-word phoneme allocation
  are **not** a phoneme-level forced aligner; N is a heuristic mapping; recording
  conditions vary; only ~20 min of target audio across 15 speakers.

Training code is the existing `train_continuous_text.py` /
`train_continuous_vhead.py` with `--corpus /data/corpus/real_pilot
--feature-kind rich --init-from <Phase-2 checkpoint> --reset-feature-stats`.
All real-trained checkpoints are experimental under `/data/runs/real_*`; the
shipped `models/continuous_spk` (Phase-2) was **not** replaced.

## 2. Text-side real fine-tuning (dev = 3 held-out speakers)

Base = Phase-2 text model evaluated on real dev rows; all variants fine-tuned
from Phase-2 (1500–3000 steps, 16 batch).

| Text model | dev loss | dur MAE (frames) | F0 RMSE (Hz) | N loss | notes |
|---|---:|---:|---:|---:|---|
| Phase-2 base (no real training) | 5.85 | 1.66 | 96.8 | 4.29 | zero-shot on real |
| Real full (v1, 3000 steps) | 5.32 | **0.71** | 85.8 | 4.17 | best durations; adapter/core overfit |
| Frozen core + adapter only | **5.09** | 1.12 | **67.2** | **3.71** | best F0/N, weaker durations |
| Full core + f0-ref loss .5 | 6.00 | 0.71 | 67.1 | 3.97 | F0-ref term stuck at 1.69 |

Real training clearly moves the text model toward real durations/F0 on held-out
speakers, but N error stays high (~3.7–4.2) and the base model was already poor
on real N/F0 (base F0 RMSE 96.8 vs real-trained 67–86). **Text-side adaptation
alone is not sufficient and can degrade intelligibility when paired with the
base decoder** (below).

## 3. Decoder-side real fine-tuning and full-pipeline evaluation

The decoder was fine-tuned from Phase-2 on real audio. Three conditioning
regimes were tried:
1. **Teacher-forced real** (`real_vhead`, v1): F0/N/asr from real audio — but the
   text side at inference cannot reproduce them.
2. **Student-consistent** (`real_vhead_cond`, v2): conditioning precomputed from
   the real text side at the real alignment (`scripts/build_real_cond.py`), so
   decoder training matches the inference conditioning distribution.
3. **Base-text-consistent** (`real_vhead_basecond`): conditioning from the
   frozen Phase-2 text side; also a **frozen-core adapter-only** variant.

All evaluated with the same compact mean-reference features on 9 speakers
(6 original + dev 251/6345 + user `siva`) and 20 heldout sentences; WER/UTMOS
measured on 2086 and `siva` with faster-whisper large-v3 / UTMOS22 / UTMOSv2.

| Model (text + decoder) | Dev mel | Full dev mel | ECAPA macro | WavLM macro | WER 2086 / siva | UTMOS22 2086 / siva |
|---|---:|---:|---:|---:|---:|---:|
| **Phase-2 base** (no real training) | — | — | **.133** | **.780** | **1.14% / 0.86%** | **4.418 / 4.361** |
| v1 real text + real vhead (teacher cond) | 2.175 | 1.855 | **.178** | .705 | 132.6% / 123.1% | 1.27 / 1.29 |
| A: base text + real vhead | — | — | .149 | .724 | 56.9% / 85.1% | 1.60 / 1.49 |
| B: real text + base vhead | — | — | .152 | .780 | 11.7% / 14.9% | 2.64 / 2.35 |
| v2: real text + student-cond vhead | 3.466 | 2.150 | .151 | .693 | 145.1% / 152.9% | 1.23 / 1.24 |
| basecond: base text + base-cond vhead | 3.221 | 2.053 | .079 | .650 | 153.4% / 152.9% | 1.24 / 1.25 |
| frozen-core adapter-only (base-cond) | 3.451 | 2.680 | .012 | .512 | 46.0% / 20.6% | 1.30 / 1.31 |

**The Phase-4 training is a negative result.** Every real-decoder variant
**destroys intelligibility** (WER 46–153%, UTMOS22 1.2–1.6). The v1 ECAPA macro
rose to .178 and several individual speakers improved (2035 .194→.364, 5895
.226→.314, 251 .004→.160), but that number is meaningless: the generated audio is
not intelligible; the independent WavLM macro fell from .780 to .512–.724.
Teacher-forced v1 decoder samples (saved in `/data/runs/real_vhead/samples`)
transcribe as unrelated speech ("Okay, thanks both…" vs the target "If he think
fit…"), showing that the real-audio-trained decoder did not learn content
reconstruction. Text-only adaptation (B) preserves some speech but drops WER to
11.7–14.9% and UTMOS to 2.3–2.6; its ECAPA macro moves only .133→.152
(marginal and unusable given the WER collapse). Base text + real decoder (A) is
worse. The user's own voice is still not cloned: ECAPA generated-vs-ref
−.04…+.03 (anchor .612); WER/UTMOS on base outputs remain 0.86% / 4.361.

**Why it failed (current reading).**
1. **Decoder capacity/data mismatch.** A source-filter decoder trained on the
   Kokoro manifold cannot learn to reconstruct arbitrary real speech from ~20
   min / 15 speakers with the current architecture and losses. Base decoder
   initialization + real targets overfits (train mel ~1.2 vs dev 2.2).
2. **Approximate alignment and heuristic F0/N.** Word-level Whisper times plus
   uniform per-word phoneme allocation are too coarse for frame-level content
   conditioning; the real text side still has high N error and F0 RMSE 67–86 Hz
   on held-out speakers, so decoder inputs at inference do not match the
   teacher-forced signal.
3. **Train/inference conditioning mismatch.** Teacher-forced real F0/N/asr
   (v1) are not what the text side produces; student-consistent conditioning
   (v2) exposes the text side's errors; frozen-core adapter-only cannot move
   the timbre enough. The base model remains the only intelligible system.
4. **Metrics mislead.** ECAPA identity can improve while audio is garbage;
   WER/UTMOS and listening are mandatory gates. A single metric is not enough.

## 4. What would be needed

- **Much more real data** (hours, hundreds of speakers) and/or a stronger
  real-speaker teacher (e.g. a permitted Qwen3-TTS/CosyVoice3 teacher) to provide
  matched content/prosody/audio targets.
- **Phoneme-level forced alignment** (MFA or CTC forced aligner) instead of
  Whisper word timestamps; better F0/energy targets (e.g. model-based energy).
- **Joint/consistent training** with the text side in the loop or synthetic
  replay to preserve intelligibility, plus WER/UTMOS gates every checkpoint.
- Consider a **larger decoder / more capacity** or a different waveform head
  that can fit real speech; the current 3.65 M decoder was distilled on Kokoro
  audio only.
- Keep real-speaker evaluation (anchors, WER, UTMOS, and the user's consenting
  voice) as the gate; do not ship any Phase-4 real-trained checkpoint.

## 5. Artifacts

- Corpus: `/data/corpus/real_pilot` (meta, voices, refs, ref_features,
  ref_descriptors; cond fields added by `build_real_cond`).
- Prep: `scripts/prepare_real_corpus.py`, `scripts/build_real_cond.py`,
  `scripts/extract_real_extra.py`; corpus from `results/real_extra/` and
  `results/real_speaker_probe/data/`.
- Training logs: `results/train_text_real.log`,
  `results/train_text_frozen_real.log`,
  `results/train_text_regf0_real.log`, `results/train_vhead_real.log`,
  `results/train_vhead_cond.log`, `results/train_vhead_basecond.log`,
  `results/train_vhead_frozen.log`.
- Evaluations: `/data/runs/eval_real_base`, `eval_real_v1`, `eval_real_A`,
  `eval_real_B`, `eval_real_v2`, `eval_real_basecond`, `eval_real_frozen`;
  reports in `results/eval_real_*_report.json` and
  `results/real_audio_metrics*.json`.
- All real-trained checkpoints remain experimental on the volume; no shipped
  model was changed.
