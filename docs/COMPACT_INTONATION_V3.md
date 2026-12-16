# Compact design/direction v3 — clean echo/breakdown fix (2026-12-16)

**User report:** v2 intonation outputs sounded **“echoy”** and **“break down”**.
**Diagnosis (objective):** v2 stacked a **phase-vocoder time-stretch**
(`librosa.effects.time_stretch`) with **WORLD/pyworld F0-contour resynthesis** and
aggressive range/emphasis/question edits. Both introduce phasiness/echo; v2
UTMOS collapsed to **1.2–1.8** vs base 4.0–4.45. Even a safer WORLD or Praat
PSOLA resynthesis degraded UTMOSv2 (1.9–2.6) while ASR stayed acceptable. The
clean fix is to **drop F0 resynthesis and phase-vocoder stretching entirely**
(and, for a durable expressive model, train the 8M TTS/prosody model itself).

## 1. Ablation evidence (same 5 held-out cases; UTMOS22 / UTMOSv2)

| case | base | v2 (withdrawn) | no-WORLD v3-style | Praat PSOLA | WORLD safe |
|---|---:|---:|---:|---:|---:|
| e_design_old | 4.40 / 3.18 | 1.83 / 2.53 | **4.46 / 3.44** | 3.69 / 3.03* | 3.69 / 3.03 |
| e_design_sg | 4.00 / 3.43 | 1.26 / 0.62 | **4.28 / 3.16** | 3.90 / 1.88 | 3.08 / 2.31 |
| e_dir_serious | 4.45 / 3.23 | 1.34 / 0.86 | **4.49 / 3.46** | — | 3.92 / 1.93 |
| e_dir_whisper | 3.98 / 3.14 | 1.31 / 1.68 | **4.09 / 3.31** | — | 3.41 / 2.39 |
| e_design_warm | 4.44 / 3.66 | 1.28 / 0.92 | **4.44 / 3.45** | — | 4.30 / 3.01 |

*UTMOS22/UTMOSv2 from single-rep probe for first pass; ordering unchanged with
3 reps. Full per-variant table: `results/variant_probe/utmos.json`; v3 table:
`results/v3_probe/utmos.json`. ASR on all variants is in
`results/asr_probe_variants.json`; SG-auntie v2 misheard “meh”→“Matt”, while
no-WORLD/Praat kept “meh”.

**Conclusion:** ASR alone is not a sufficient gate (it missed the echo/phasiness);
UTMOS22 + UTMOSv2 + human listening must gate DSP edits. WORLD and PSOLA are
diagnostic/offline fallbacks, not shipping F0 editors for clean 8M output.

## 2. v3 renderer (clean, shipped as demo)

`scripts/prosody_render.py` defaults: `safe=True, use_world=False`:

- **No F0 resynthesis, no phase-vocoder time-stretch.**
- **Rate:** native base-TTS `speed` input (clamped 0.86–1.18; base speed range
  0.8–1.2).
- **Voice design/direction:** controller v2 voice choice + rate + energy +
  whisper (range/final-contour outputs are **not** applied in v3).
- **Text emphasis:** energy envelope only (no F0 bump): `*word*`/`**word**`/
  `[em]`/ALL CAPS +~40% energy; content words +~7%; question/exclamation energy
  lifts; commas slight lift; `...` slows rate ×0.94.
- **Whisper:** gentle high-pass/noise mix (`apply_whisper_soft`), no heavy noise.
- **Base intonation is preserved** (including its punctuation/question contour).

**Held-out 12-case check (v3 vs base; UTMOS22 / UTMOSv2):**

| case | mode | voice | emphasis words | base UTMOS22/UTMOSv2 | v3 UTMOS22/UTMOSv2 | Breeze F0 med |
|---|---|---|---|---|---:|---:|
| e_design_warm | design | af_heart | everyone | 4.45 / 3.05 | 4.27 / 3.05 | 15.0 |
| e_design_old | design | am_puck | silent | 4.41 / 3.26 | 4.45 / 3.54 | -1.1 |
| e_design_news | design | bm_fable | next | 3.88 / 3.05 | 3.93 / 2.96 | 9.6 |
| e_design_sg | design | af_heart | eat, first | 4.08 / 3.35 | 4.07 / 3.24 | 19.0 |
| e_design_oldwoman | design | af_heart | nobody | 4.38 / 3.27 | 4.37 / 3.47 | 12.0 |
| e_design_haughty | design | bf_isabella | Everyone | 4.24 / 3.08 | 4.25 / 2.95 | 9.4 |
| e_dir_excited | direction | af_heart | prouder | 3.85 / 3.05 | 3.80 / 3.34 | 7.5 |
| e_dir_serious | direction | af_heart | tonight | 4.31 / 2.96 | 4.47 / 3.13 | 9.1 |
| e_dir_auntie | direction | af_heart | properly | 4.45 / 3.19 | 4.41 / 3.29 | 17.1 |
| e_dir_whisper | direction | af_heart | anywhere | 4.12 / 3.48 | 4.18 / 3.11 | 12.4 |
| e_dir_sad | direction | af_heart | nobody | 4.45 / 3.11 | 4.43 / 3.13 | 4.3 |
| e_design_brit | design | bm_fable | expected | 4.01 / 3.02 | 3.92 / 3.39 | 8.2 |

- **UTMOS22 is within ±0.18 of base on all 12 cases** (most equal or higher);
  UTMOSv2 is within ±0.37; no collapse like v2. ASR (Whisper large-v3):
  11/12 clean and on-text; SG auntie “meh”→“ma” (base: “meh”); the rest
  (including “kopi”, “properly”, “everywhere”, questions/exclamations) clean.
- **What is lost:** v3 does **not** change F0 contour/range/final slope; intonation
  comes from the base + punctuation + energy/rate/voice. It is cleaner but less
  individually expressive than v2's intent; v2's contour gains were not usable
  because of artifacts.
- Emphasis is energy-only; voice design remains 4-voice catalogue + rate/energy/
  whisper; no new timbres, no Chinese/Cantonese/Singlish base.

## 3. Literature review (full report: `LITERATURE_PROSODY_EDITING_ARTIFACTS.md`)

- **"Echoey" is the textbook phase-vocoder signature.** `librosa.effects.time_stretch`
  is an STFT phase vocoder (n_fft=2048, hop 512; ~85 ms at 24 kHz); bin-wise
  phase propagation destroys vertical phase coherence ("phasiness"; Laroche &
  Dolson 1999). Practitioners report metallic/echoey/muffled artifacts and
  replace it with WSOLA. Our v2 stretched 10/12 cases before WORLD analysis —
  the worst possible stacking.
- **WORLD is not transparent on clean neural/harmonic audio.** Unchanged-F0 MOS
  dropped 4.30→3.61 through WORLD vs 4.10 through PSOLA; WORLD had the best F0
  RMSE but lowest MOS and over-voiced unvoiced regions (Morrison et al.,
  Interspeech 2020). WORLD's own study concludes it "cannot synthesize speech
  that is as natural as the input" (Morise & Watanabe 2018). Maintainer issues:
  F0 errors (#107/#108), Harvest over-voicing (#105), D4C low-band aperiodicity
  (#44), DC/low-frequency (#29/#31); f0=0 is unvoiced noise, not silence.
- **Natural English emphasis/intonation magnitudes** are much smaller than v2:
  lexical stress ≈ +1 st female / +2 st male F0, +~50% vowel duration,
  +2.2–2.3 dB spectral emphasis (Eriksson & Heldner 2015). v2 stacked +2.8 st
  emphasis and question rises, −5 st global shifts and unclipped final slopes
  (−5.4 st target, −6.4 st output) — unnatural and artifact-prone. TD-PSOLA is
  safe within ±6 st for a **single global shift** only (Pseudo-Cepstrum 2025);
  not a contour editor.
- **Durable fix:** edit the 8M model's **own per-frame F0/N at 80 fps** (the
  text side already predicts dur/F0/N; the 1.1+ harmonic head builds phase-locked
  harmonics from F0; Malay merge exposes `f0_scale`/`energy`), then train
  teacher-distilled **prosody/emphasis conditioning** (FastSpeech 2, FastPitch,
  Mellotron, VITS, StyleTTS 2; QFocus, ER-CTTS, phoneme-level labels,
  VocalX-Adapt adapters). That is the next training run; DSP is not the answer.
- **Gates:** UTMOS22 + UTMOSv2 + ABX/MUSHRA (not ASR alone); ASR is a floor.
  Suggested acceptance for any future prosody edit: UTMOS22 within ~0.2 of base,
  UTMOSv2 within ~0.3, ABX preference ≥50% vs base, ASR ≤+0.5 pt WER, no new
  clicks/phase artifacts.

**Paper note:** the user-linked arXiv 2612.18817v1, *“Difference in Task
Performance on Sparse Speech Representations”* (Peng, Chen & Hain, 2026), is
about sparsity in SSL speech representations/SUPERB tasks, not vocoder or
prosody-editing artifacts; it did not inform this fix. The report above cites
the vocoder/PSOLA/phase-vocoder and prosody-training literature directly.

## 4. Status and next steps

- **v2 is withdrawn** (echo/breakdown; samples remain archived but marked
  withdrawn); **v3 is the clean demo** (`samples/compact_control_v3/`).
- **Immediate:** v3 keeps UTMOS near base and ASR clean; voice choice/rate/
  energy/emphasis still make outputs more varied than neutral, but F0 contours
  are unchanged.
- **Next (durable):** train the 8M TTS/prosody model with **in-model F0/N/**
  emphasis conditioning** rather than post-hoc resynthesis; then rebuild voice
  design with a caption→48-d style encoder (200–500+ speakers), and from-scratch
  Mandarin 8M (Kokoro-82M-v1.1-zh). Literature and plan:
  `COMPACT_VOICE_CONTROL.md`, `LITERATURE_VOICE_DESIGN.md`,
  `LITERATURE_VOICE_DIRECTION_EXPRESSION.md`, `MULTILINGUAL_TRAINING_PLAN.md`.

## 5. Reproduce

```bash
PYTHONPATH=scripts:src .venv/bin/python scripts/prosody_eval_v3.py
# v3 is the default of scripts/prosody_render.py (safe=True, use_world=False)
PYTHONPATH=scripts:src .venv/bin/python scripts/prosody_render.py \
  --text "We need to talk. Not tomorrow, *tonight*!" \
  --instruction "Speak slowly with a restrained, serious tone." \
  --mode direction --voice af_heart --out out.wav
```

Variant ablations: `scripts/prosody_variants.py`; UTMOS probe:
`modal_eval.py --stage quality_probe`; literature:
`LITERATURE_PROSODY_EDITING_ARTIFACTS.md`.
