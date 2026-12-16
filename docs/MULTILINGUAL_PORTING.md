# Paradee Voice — Multilingual and Cross-Lingual Porting

Status: design only in Phase 1. English must pass the E2–E8 gates before any
language port. This document records the porting strategy, the prior-project
lessons, and the additional constraints for Tamil and Singapore Hokkien (and
later Malay, Mandarin and Cantonese).

## 1. Why language porting is a separate phase

Paradee's architecture is phoneme-based and language-blind: the same text side,
prosody predictor and source-filter head can read any phoneme inventory the
vocabulary covers. What changes per language is:

1. **G2P / phonology**: grapheme-to-phoneme rules, lexicon, numerals, names,
   code-switching and (for tonal languages) lexical tone and sandhi.
2. **Teacher and data**: a matched teacher that exposes durations, F0, energy
   and phoneme features; a corpus with sufficient speaker and style diversity.
3. **Evaluation**: language-appropriate ASR/CER, native listening, phoneme
   minimal pairs, tone checks and cross-lingual speaker similarity.
4. **Style and identity transfer**: the speaker latent must remain independent
   of the language while the G2P and phone inventory change. For tonal
   languages, expressive F0 control must never override lexical tone.

The Paradee Voice architecture deliberately keeps the speaker latent, style
adapters and synthesis core language-independent. Language-specific front ends
and phoneme vocabularies are versioned artefacts, not baked into the voice
latent.

## 2. Prior-project lessons (Tamil and Hokkien)

From [research/PRIOR_PROJECT_LESSONS.md](research/PRIOR_PROJECT_LESSONS.md) and
`HOKKIEN_LEARNINGS.md` in the parent workspace:

### Tamil
- Kokoro-82M-Tamil (full StyleTTS2 fine-tune on 49.67 h Rasa) was the usable
  teacher; it exposes the exact Kokoro intermediates.
- The original teacher aliased `ɭ→l` and `ʉ→u` during training, so fixed
  pronounciation requires retraining the teacher with an extended vocabulary
  (or keeping the aliases consistent end to end). Editing the student vocab
  alone does not fix it.
- Multi-voice style-table expansion worked only after per-voice teacher data
  and mixed fine-tuning; row copying alone did not clone Maya voices.
- The withdrawn MV4 used mismatched pseudo-intermediates (Rasa teacher features
  + student durations + Maya audio + autocorrelation F0); audio was
  unrecognisable. A real per-voice kikiri teacher and matched intermediates fixed
  it.
- ASR judging short minimal pairs is noisy; use acoustic F0/tone/duration checks
  plus longer utterances.

### Singapore Hokkien
- OmniVoice Hokkien is a 2.7 GB diffusion-LM without aligned intermediates; the
  working route was OmniVoice → corpus → Kokoro-shaped kikiri teacher → Paradee.
- Tone **placement** matters: a tone token after the rhyme produced byte-identical
  F0 for tones 3/5/7; placing it before the nucleus made them differ. Causal
  predictors must see suprasegmental tokens before the frames they colour.
- Gap-id tokens start untrained; initialise from a trained model and raise the
  BERT LR.
- Weight-norm naming conventions (`weight_g/weight_v` vs `parametrizations`)
  silently break loading; assert strict remapping and sanity-render.
- Patch ordering: a wrong teacher patcher re-rendered the whole corpus with the
  wrong teacher; DTW looked acceptable while CER was 0.93. Verify the teacher
  identity inside the regen step.
- Common spaces are tokens; removing them moved held CER from 0.20 to 0.88.
- Tone-sandhi rules were not hard-coded; the contextual predictor learned them
  from ~8 h, but tone tokens and evaluation must be checked carefully.
- No clean commercial Hokkien data/teacher currently exists (CV nan-tw 24 h
  noisy; TAT non-commercial; MERaLiON/OmniVoice NC-tainted); treat Hokkien as a
  research preview until clean recordings or a licensed teacher exist.

### General porting rules earned
1. One provenance per row; matched teacher forward pass for every training row.
2. Teacher first: benchmark teacher CER/naturalness/tone before distilling.
3. Version G2P, phoneme vocabulary and token order with the weights; never
   silently alias unknown symbols.
4. Keep training and inference tokenisation identical; test the shipped quick
   start.
5. Evaluate with language-specific ASR and native listeners; do not compare
   published card numbers across languages/datasets.

## 3. Porting workflow (per language)

```
English architecture passes E2–E8
  → choose/benchmark teacher for target language (matched intermediates)
  → build/version G2P + phoneme inventory (+ tone tokens, sandhi policy)
  → build multi-speaker corpus (consented; matched teacher or extracted targets)
  → port text side vocabulary/embeddings + retrain adapters/core
  → evaluate language quality + cross-lingual identity
  → decide on release / research preview
```

### 3.1 Teacher choice

- **Tamil**: Kokoro-82M-Tamil (Apache-2.0) for matched intermediates; Rasa
  (CC BY 4.0, written consent for AI voice synthesis) is the best data source.
  Maya 2 Native (Apache-2.0, synthetic personas) is an alternative cloning/
  design teacher; clean G2P is required for any new teacher.
- **Hokkien**: no commercial-clean native teacher exists. Research-only options
  include MERaLiON-OmniVoice-Hokkien or a future clean kikiri teacher; clean data
  would require commissioned Singapore Hokkien recordings (with consent) or
  permissively licensed material verified individually.
- **Malay / Mandarin / Cantonese**: later; Mandarin has strong permissive
  teachers/data but requires tone handling; Malay has existing community voices
  (see parent workspace `malay_mv/`) and permissive ASR; Cantonese needs a
  teacher and tone-aware G2P.

### 3.2 G2P and token design

- Use a versioned, auditable G2P (learned model + exception lexicon) and freeze
  it with the weights. Avoid GPL eSpeak in the shipping path; it can be used at
  training time only if licensing is respected.
- Add phoneme rows to the embedding tables when the inventory must be extended;
  initialise new rows from a related model and train the teacher (and student)
  with the corrected inventory. Do not silently merge minimal-pair phonemes.
- For tonal languages, emit tone tokens **before** the nucleus/rhyme frames
  that they condition, and let the contextual predictor learn sandhi from data
  (with explicit evaluation); keep citation-tone tokens as the canonical form
  unless evidence supports hard-coded sandhi.
- Keep space/punctuation tokens consistent with training; verify that removing
  them does not change intelligibility.
- Normalise numerals, dates, currency, abbreviations and code-switching before
  G2P; evaluate these categories explicitly.

### 3.3 Data

- Reuse English architecture/weights and adapters; train on target-language
  multi-speaker data with matched teacher intermediates. For a controlled pilot,
  20–50 target-language speakers; scale speaker count first.
- Keep the speaker latent language-independent: reference clips may be in any
  language; the encoder maps acoustic identity, while G2P/text side handles the
  target language. Test cross-lingual cloning (reference in language A, target
  text in language B) and report speaker similarity separately from accent
  preservation.
- For Tamil, include retroflex/geminate/vowel-length minimal pairs, Grantha
  loans, code-mix, numbers and long agglutinative compounds in evaluation.
- For Hokkien, include tone minimal pairs, sandhi contexts, nasal vowels,
  checked syllables, code-switching and SG-specific lexicon; a LangID gate is
  needed because short clips can be misclassified.
- Preserve speaker/author consent; Rasa is the only reviewed dataset with
  explicit written consent for AI voice synthesis. Treat Hokkien data as
  research-only unless provenance is clean.

### 3.4 Training objective for multilingual/expressive transfer

- Text-side target losses are unchanged; phoneme vocabulary and G2P differ.
- Speaker adapter/core fine-tuning: initialise from the English continuous
  model; train on target-language matched data, replaying English to avoid
  catastrophic forgetting. Monitor base-voice regression and cross-lingual
  identity.
- For tonal languages, expressive F0 residuals must be applied in a
  tone-preserving manner: either (a) predict F0 contour residuals constrained by
  the lexical tone token, (b) gate direction intensity for tone-critical spans,
  or (c) separate lexical-tone F0 from expressive F0 and recombine with
  bounded modulation. Evaluate tone-pair F0 separation and tone-classifier
  accuracy alongside MOS/SECS.
- Do not reuse English-trained UTMOS as the primary naturalness metric for
  Tamil/Hokkien; use native listening and language-appropriate proxies.

### 3.5 Evaluation and readiness gates

| Language | Text metric | Naturalness | Identity | Tone / phonology | Readiness |
|---|---|---|---|---|---|
| Tamil | CER/WER with IndicConformer + Whisper; teacher-relative; minimal pairs | native MOS/AB; label UTMOS only as reference | ECAPA/CAM++ teacher/student anchors; cross-lingual SECS | retroflex/geminate/vowel length, Grantha, code-mix | commercial-clean possible with Rasa + Apache teacher + clean G2P |
| Singapore Hokkien | MERaLiON-3-ASR + LangID + CER; teacher-relative | native MOS/AB; no English-only UTMOS claims | SECS + corpus F0 | 7 tones, sandhi, checked syllables, nasal vowels, `C+ng`/palatal issues | research preview until clean licensed data/teacher |
| Malay | local ASR + CER/WER | native AB | SECS | standard Malay; code-mix | later; reuse existing community TTS insights |
| Mandarin | ASR CER + tone accuracy | native AB | SECS | 4 tones + neutral; tone-before-nucleus | later |
| Cantonese | ASR CER + tone accuracy | native AB | SECS | 6–9 tones | later; needs teacher/data |

## 4. Cross-lingual voice transfer experiments

1. **Same-speaker cross-lingual anchors**: obtain paired recordings of the same
   speaker in two languages (consented; or synthetic teacher-designed persona).
   Compute ECAPA similarity across languages as an upper reference.
2. **Reference language A → target language B**: enrol a speaker in language A
   and synthesize B; measure speaker similarity, accent preservation and
   intelligibility. Use references in B as a control.
3. **Direction across languages**: verify that emotion/intensity controls and
   lexical tones do not fight; evaluate tone-pair separability and identity.
4. **Design across languages**: descriptions may mention accent; ensure the
   model does not collapse to a stock accent; evaluate with native listeners.
5. **Caching**: voice representations are language-independent; a cached voice
   should be reusable across languages without drift. Version the cache with
   the encoder, adapter and G2P hashes.

## 5. Release constraints

- Keep research (NC teachers/data) and commercial-clean models in separate
  namespaces; propagate licences to weights, data manifests and documentation.
- Do not publish clones of real speakers without consent; synthetic teacher
  voices are not real people but may still resemble them.
- Publish language-specific config/vocab/G2P, teacher revision, data manifest,
  evaluation results and known limitations.
- Do not claim Hokkien/Tamil capabilities before the target-language gates run;
  current status is English pilot only.
