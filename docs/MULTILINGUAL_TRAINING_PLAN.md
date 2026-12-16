# Multilingual status and from-scratch training plan (2026-12-16)

**Decision (per user):** OmniVoice (0.6B / ~2.7 GB) is too big to ship; no
OmniVoice LoRA or other big-model fine-tune is on the shipping path. Big models
(Breeze TTS 2, OmniVoice, Qwen3-TTS, CosyVoice3, MERaLiON OmniVoice) are
**reference teachers/data generators only**. The target remains **8–12M
parameters, ≤12 MB ONNX, fully offline**.

## 1. What we have today (our own compact models)

| Language | Our compact model | Voices | ONNX | Status | Licence |
|---|---|---|---:|---|---|
| English | Paradee 8M v1.3 + our Pocket TTS 7m-LCV clone fine-tune | 4 en (+hi/fr/es); Pocket clones | 8.46 MB; 64 MB | working; cloning via Pocket | Apache-2.0 / Pocket CC-BY-4.0 derivative |
| Tamil | Paradee Tamil MV4 (prior run) | 4 (`ta_female`, `ta_male`, Maya) | 8.49 MB | working; v1 CER ~5.8–6.4% FLEURS | Apache-2.0 after front-end cleanup |
| Hokkien | Paradee Hokkien MV3 (prior run) | 3 | 8.49 MB | working; overall CER 0.234 (MERaLiON judge) | CC-BY-NC-4.0 research |
| Malay | Paradee Malay compact (prior run) | 14 | 8.49 MB | working; median CER 2.08% | CC-BY-4.0 |
| Mandarin | **none yet** | — | — | **next from-scratch run** | planned |
| Cantonese | **none yet** | — | — | teacher chain next | planned |
| Singlish/Manglish | **none yet** | — | — | teacher/consent next | planned |

English/Tamil/Hokkien/Malay are our trained compact models (English base is
upstream v1.3; Tamil/Hokkien/Malay students were trained from scratch in prior
runs). English/Tamil/Malay samples: `samples/multilingual/own/`.

## 2. Why big models are reference-only

- **OmniVoice** (600+ languages, incl. `yue`, `nan`, `ta`, `ms`, `zh`, `en`):
  CC-BY-NC weights; 0.6B/~2.7 GB; too big for 8–12M/≤12 MB. It was used only to
  generate comparison samples (`samples/multilingual/reference/`); no OmniVoice
  LoRA was trained. Its samples confirm target language coverage/pronunciation
  (Cantonese, Hokkien, Tamil, Malay, Singlish/Manglish, Chinese) and show that
  **zero-shot prompting flattens Singlish/Manglish accent**; fine-tuning is
  required for accent.
- **Breeze TTS 2** (en/zh; voice design/direction; 3.5B, ~7 GB; research/NC):
  user's preferred direction/design reference; used as reference data for the
  compact controller and samples in `samples/breeze_tts/`; not shipped.
- **Qwen3-TTS** (Apache-2.0; 0.6B/1.7B; 10 languages, voice design/clone; no
  open Cantonese) and **CosyVoice3** (Apache-2.0; 0.5B; 9 languages + Guangdong/
  Minnan dialects; instruct emotion/dialect) are the best clean teachers for
  Mandarin/Cantonese/English direction; **MERaLiON OmniVoice Hokkien** remains
  the Hokkien teacher; **Tiny-TTS** (Scicom, 48–76M, `en-my`/`ms`, styles/tags)
  is reference only: no licence, no code, no `tinytts` package.
- **Kokoro-82M-v1.1-zh** (Apache-2.0, 178-token, 100 Chinese voices) is the clean
  teacher for the first from-scratch Mandarin 8M student.

See `docs/MULTILINGUAL_MODELS_DATASETS.md`, `docs/MULTILINGUAL_ASSETS.md`,
`docs/LITERATURE_VOICE_DIRECTION_EXPRESSION.md`, `docs/LITERATURE_VOICE_DESIGN.md`.

## 3. From-scratch compact TTS plan (languages)

### P1 — Mandarin 8M (clean, ready)
1. Prompt corpus: AISHELL-3 text (Apache-2.0) or cached AISHELL-1/WenetSpeech
   after licence review; 8–10 h across 3–4 Kokoro-zh voices.
2. Teacher: `Kokoro-82M-v1.1-zh` (Kokoro-shaped; pinyin/`misaki[zh]` G2P → 178
   tokens; tone ids 169–173 already in vocab). Dump teacher durations/F0/energy/
   text features; CPU-canonical regen; ASR-QC.
3. Student: Paradee 8M from scratch — text student → decoder A → GAN mel×10 →
   GAN mel×3 → harmonic vhead → int8 multi-voice ONNX (~8.5 MB).
4. Eval: held-100 CER (Whisper + MERaLiON-3-ASR), UTMOS22, tone/minimal-pair
   checks; compare to teacher; publish only with per-language metrics.
5. Direction/design: add typed emotion/style rows to the Mandarin student in a
   later run using Kokoro-zh style variation/CosyVoice3-generated expressive
   rows; do not ship Breeze/OmniVoice.

### P2 — Singlish / Manglish
- The 710 h `sivasub987/kiku-singlish-mnsc-shards` are **ASR data** (two-speaker
  mixed, TTS/cloning consent unverified); do not train TTS on them without
  consent/diarisation. The paper route is a Kokoro-en teacher fine-tuned on
  20–50 consented NSC speakers (55.5 h reference), then Paradee 8M; preserve
  Singlish particles (*lah/leh/lor/meh*) in G2P; eval SASRBench-v1 + MERaLiON-3.
- Manglish: no dedicated corpus; Malaysian-Emilia (CC-BY-NC) + Tiny-TTS `en-my`
  are references only. Defer until Singlish teacher exists.

### P3 — Cantonese
- No Kokoro-format Cantonese teacher. Two-stage: CC0 Common Voice `yue`/zh-HK +
  jmtl Qwen3-TTS-Cantonese/CosyVoice3 + Jyutping G2P (tone-before-nucleus) →
  kikiri teacher → Paradee 8M; serve jmtl Qwen3-TTS-Cantonese or Kitten-TTS 2
  Cantonese QAT as reference meanwhile (not compact; licences differ).

### Improvements to existing
- Tamil: Vaani Tamil (848 h, CC-BY-4.0) to fine-tune Kokoro-Tamil then re-distil;
  replace GPL eSpeak front end.
- Malay: keep 14-voice compact; add Malaysian-Emilia voices only if licence/need
  allows.
- Hokkien: keep; fix known `C+ng`/palatal G2P bugs before any retrain.
- English: keep base + Pocket clone; add our compact controller for direction/
  design (prototype, `docs/COMPACT_VOICE_CONTROL.md`).

## 4. Voice direction/design on the compact target

- **Now (prototype)**: compact 8M base + 0.54M from-scratch controller; prosody
  direction (pace/pitch/energy/whisper) + 4-voice catalogue design;
  `samples/compact_control/`, `docs/COMPACT_VOICE_CONTROL.md`.
- **Next (P1)**: 1–3M caption encoder → 48-d style on the 8M student, 200–500+
  speakers with natural captions; typed intrinsic/situational heads; audio gates
  (≥70% attribute match, ≥40 clusters/100, WER +≤1 pt); events as per-voice rows
  + tag tokens with acoustic gating; CFG dropout; ≤10M total.
- **Reference**: Breeze TTS 2 design/direction samples
  (`samples/breeze_tts/`) show the quality target; not shipped.
- Literature: `docs/LITERATURE_VOICE_DESIGN.md`,
  `docs/LITERATURE_VOICE_DIRECTION_EXPRESSION.md`.

## 5. What was trained vs referenced this session

- **Trained**: 0.54M compact direction/design controller (from scratch; 32
  Breeze reference clips; 17 design + 15 direction rows); exported ONNX; 8.43M
  total with the 8M base.
- **Referenced, not trained/shipped**: Breeze TTS 2 (design/direction reference),
  OmniVoice (language references), Tiny-TTS (reference only), Qwen3-TTS/
  CosyVoice3/MERaLiON (literature/plan).
- **Not done yet**: from-scratch Mandarin/Cantonese/Singlish 8M TTS; compact
  learned voice-design encoder; neural emotion/event training; human MOS.
