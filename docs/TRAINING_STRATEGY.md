# Paradee Voice — Training Strategy

This document describes the data, supervision, losses, schedules and controls
used in Phase 1, and the path to real-speaker, voice-design, direction and
event training. It assumes [ARCHITECTURE.md](ARCHITECTURE.md) and complements
[research/DATASETS_TEACHERS_EVAL_LICENSING.md](research/DATASETS_TEACHERS_EVAL_LICENSING.md).

## 1. Principles earned from prior work

1. **One provenance per row.** Durations, F0, N, phoneme features and audio in
   a training row come from the same forward pass of the same teacher on the
   same text. The withdrawn Maya MV4 used three different sources and produced
   unrecognisable audio; a wrong-teacher Hokkien re-render had acceptable DTW
   but CER 0.93. We do not borrow features across models or targets.
2. **A style row is not a speaker.** Extra voices in prior projects required a
   real teacher, thousands of sentences and mixed fine-tuning; row copying alone
   was only usable as initialisation. Zero-shot cloning must be learned through a
   reference-conditioning path and evaluated on held-out speakers.
3. **Keep what made Paradee clean.** Harmonicity and modulation statistic
   losses, fine-STFT, GAN stages and the frame-rate source-filter head are
   retained. Speaker/emotion adaptation must not remove them.
4. **Evaluate with the things that caught failures.** DTW, UTMOS and voicing
   probes missed buzz and gibberish. The minimum suite includes text-matched
   ASR, speaker similarity with anchors, F0/prosody, signal diagnostics,
   provenance assertions and (at release) blind listening.
5. **Pin and record everything.** Teacher revision, prompt manifest hash, G2P
   version, split hash, checkpoint run ID, seed and export hashes.

## 2. Phase-1a: matched 28-voice Kokoro pilot

### 2.1 Why this corpus

Kokoro-82M is Apache-2.0 and exposes all intermediates Paradee needs. Its 28
English voicepacks provide controlled speaker diversity (US/UK, female/male,
quality grades) and a teacher ceiling for speaker similarity. Crucially, the
speaker identity is synthetic and the voicepacks are public model artefacts, so
we can test architecture without cloning real people or storing real human
recordings. This is a controlled architecture test, **not** evidence of
generalisation to unseen real speakers.

### 2.2 Split (frozen before training)

| Split | Voices | Role |
|---|---|---|
| Train (20) | `af_heart, af_alloy, af_aoede, af_jessica, af_kore, af_nova, af_river, af_sarah, af_sky, am_adam, am_echo, am_eric, am_liam, am_onyx, am_santa, am_puck, bf_isabella, bf_lily, bm_daniel, bm_fable` | conditioning training |
| Dev (4) | `af_nicole, am_michael, bf_alice, bm_lewis` | checkpoint selection, calibration |
| Test (4) | `af_bella, am_fenrir, bf_emma, bm_george` | final only |

**Split revision (v2).** The initial split accidentally placed three of Paradee
1.3's own English voices (`bf_isabella`, `am_puck`, `bm_fable`) in dev/test. The
v2 split keeps all four base voices in train and uses only truly unseen voices
for dev/test; the three base voices moved to train received 120 fresh targets
(not the shared heldout eval sentences), and all dev/test voices read the same
20 heldout sentences. Original voice files are preserved in `voices_v1/`.
Files: `corpus/kokoro28/split_v2.json`, `meta_v2.json`. Old-split runs are
labelled v1 diagnostics only.

Held-out voices never generate training audio. Reference and target text are
disjoint (exact and 8-gram checking for refs/eval; train targets drawn from a
separate pool). The split and prompt assignment are deterministic from seed
`20261215`; the manifest hash is stored with the corpus.

### 2.3 Composition

- **Train targets**: 120 unique sentences per train voice, allocated without
  replacement from a shared pool (2,400 sentences; no sentence is read by two
  train voices, reducing text memorisation and encouraging reference use).
- **Dev/test targets**: 20 fixed sentences read by all eight held-out voices
  (paired comparisons across speakers; text unseen in train).
- **Reference clips**: 5 per voice (rotate through a 40-sentence reference
  pool; 3–10 s each). At training, one reference clip is sampled per target
  utterance and injected as the speaker condition. At evaluation, references
  are averaged in ECAPA space (and reference-length sensitivity can be measured
  with 1/3/5 clips).
- **Audio**: 24 kHz mono, 16-bit PCM in the corpus, rendered with Kokoro's
  harmonic-source STFT on CPU and a fixed seed per utterance, matching
  upstream's CPU-canonical target trick. Without this, teacher phase flips
  between CPU and GPU and the student learns a noisy target.
- **Targets**: 2,400 train rows, 80 dev rows, 80 test rows, 140 reference clips
  (~4.5 h of audio). Corpus generation runs in minutes on one L4.

The prompt text in Phase 1a comes from upstream's WikiText-103-derived lists
and `heldout_200`; it is **research-only** (CC BY-SA 3.0 / GFDL obligations).
A release model must regenerate prompts from public-domain/CC0 or own text.

### 2.4 Provenance row schema

```
{
  "target_id": "af_heart_train_000",
  "voice": "af_heart", "split": "train",
  "text": "...", "ps": "...", "seed": 200000,
  "ids": LongTensor[T],          # [0, phonemes..., 0]
  "dur": FloatTensor[T],         # pre-round sigmoid duration sums
  "pred_dur": LongTensor[T],     # teacher rounded frame durations
  "d": Float16Tensor[T,192],     # DurationEncoder output (optional diagnostics)
  "t_en": Float16Tensor[512,T],  # teacher phoneme features
  "F0": FloatTensor[2F],         # 80 fps
  "N": FloatTensor[2F],          # 80 fps
  "audio": Int16Tensor[600F],    # 24 kHz
  "duration_s": ...
}
```
`asr` at frame rate is computed as `t_en @ alignment(pred_dur)` in the data
loader; it is not stored separately. This prevents accidentally pairing an
`asr` tensor from a different alignment.

### 2.5 Reference features

For each reference clip we compute a 196-d condition vector:
- 192-d L2-normalised SpeechBrain ECAPA-TDNN embedding (research encoder),
- 4 explicit statistics: mean F0 (Hz), F0 std (Hz), RMS, duration (s).

`feature_mean` and `feature_std` are fitted on the **train voices only** and
stored for reuse. The pilot uses ECAPA as an oracle encoder to isolate the
conditioning architecture; it is 20.8M and trained on VoxCeleb, so it is not
shippable. The compact encoder (0.58M) is distilled in E4 and swapped in after
the interface is validated.

### 2.6 Anti-leakage checks (must pass before a run)

- Speaker sets are disjoint; held-out voices absent from train targets/refs and
  from adapter/encoder training (the reference encoder may be trained on train
  voices only; test voices are never used).
- Reference/target text disjoint; eval/ref 8-grams excluded from train pool.
- Test rows are never used for early stopping, calibration, threshold selection
  or prompt engineering; dev only.
- The original upstream `heldout_200` is used for baseline parity only; its
  texts are excluded from our train targets.
- Teacher identity, revision, seed, prompt list and config hashes are recorded
  in `corpus/kokoro28/meta.json`.

### 2.7 Known limitations of Phase 1a

- 20 train speakers is below the 30–50 target for a generalisation claim; the
  pilot is designed to detect a large failure, not prove broad generalisation.
- Kokoro voices are synthetic and not a substitute for real speakers; some
  voices have low teacher-quality grades.
- The corpus is English-only and ~4.5 h, far below upstream's 23.9 h.
- Text prompts are research-licence only.
- No emotional/directional variation exists in the corpus; E5–E8 need separate
  data.

## 3. Phase-1b: real-speaker external validity (planned)

Real audio has no matched Kokoro intermediates because Kokoro cannot clone
arbitrary voices. Options considered in the data review:

**(a) Zero-shot external evaluation only.** Train on Phase-1a synthetic
speakers; evaluate on held-out LibriTTS-R/VCTK speakers with real reference
audio and target text. Measures real domain gap but cannot test fine-tuning.

**(b) Real-speaker adaptation with extracted targets.** For 40 consented
LibriTTS-R speakers, extract durations (MFA/WhisperX), F0, energy and phoneme
features, or fine-tune a Kokoro-shaped teacher per speaker. This changes the
supervision source; must be validated against the matched-teacher recipe.

**(c) Real identity, synthetic targets via a licensed zero-shot teacher.** Use
Qwen3-TTS-Base or Maya 2 to clone consented LibriTTS speakers with matched
teacher intermediates. Real identity, synthetic acoustics; acceptable as a
bridge if licence/consent and provenance are recorded.

Recommended order: (a) as an immediate external gate, (b) for the 40-speaker
claim, (c) only if (b) is blocked. Any real-speaker training uses only
consented/permissive data; VoxCeleb/CN-Celeb-trained encoders and NC teacher
lineages stay out of redistributable checkpoints.

Data targets: 40 train speakers (20F/20M), 5 dev, 5 test, +10 external unseen
speakers; 3 references × 5–10 s; 30–60 min targets per speaker. More speakers
matter more than more hours per speaker; measure the speaker-count curve
(30 → 100 → 300 → 1,000) before scaling hours.

## 4. Training objectives and schedules

### 4.1 Text side

Initialise `TextStudent` from v1.3; replace the voice-index lookup with
`StyleAdapter(z) → s_text [32]`. Train adapter and (in E3) selected core
parameters.

Losses (upstream-aligned):
- `L_dur = L1(log(pred_dur), log(teacher_dur))` over tokens,
- `L_F0 = L1(pred_F0, teacher_F0) / 100` over 80-fps frames,
- `L_N = L1(pred_N, teacher_N)`,
- `L_asr = L1(pred_asr, teacher_t_en) / 512`.

Optional extras (ablate, do not stack blindly): through-decoder mel loss on a
random segment; speaker classification/consistency on predicted F0/prosody;
duration/energy consistency with reference statistics.

Schedule: batch 32 full utterances; AdamW; core lr 1e-4 (when unfrozen) and
adapter lr 5e-4; cosine decay; gradient clip 1.0; style dropout 5%; feature
noise 1% of train std; 4–8k steps; checkpoint every 500, dev eval every 1k.
Frozen-core arm uses adapter lr 1e-3 for the same steps.

### 4.2 Decoder / source-filter head

Initialise `VDecoder` from v1.3; condition on `StyleAdapter(z) → s_dec [16]`.
Teacher features (asr, F0, N) and teacher audio are used, as upstream, so the
decoder learns timbre/style mapping independently of text-side errors.

Stage 1 (clean): log-mel L1 + multi-resolution STFT (`512/1024/2048`,
plus fine `64/128` windows), harmonicity weight 2, modulation weight 5,
batch 16, 64-frame (1.6 s) segments, AdamW lr 1e-4 core / 5e-4 adapter,
cosine schedule, clip 5.0, 6–10k steps. Skip non-finite/explosive batches.
Stage 2 (GAN): MPD/MRD discriminator, mel weight 3, GAN weight 1, feature
matching 2, batch 8, 2–4k steps, starting from stage 1.

We intentionally do **not** train the decoder from scratch: v1.3 already
contains a high-quality harmonic head. The question is whether a 16-d continuous
style can preserve/transfer timbre, not whether the head can render.

### 4.3 Joint/end-to-end fine-tuning (conditional)

If staged training leaves a text/decoder mismatch (predicted durations differ
from teacher alignment, causing phase/timbre drift), unfreeze both halves and
train with full end-to-end mel/STFT loss, teacher-forced features optional,
plus speaker consistency and base-voice replay. This is E3 "both/full" arm;
keep it behind a gate because full fine-tuning risks regressions.

### 4.4 Speaker identity losses

Use a frozen verifier for identity:
- **Training/diagnostics**: SpeechBrain ECAPA (Apache-2.0) on 16 kHz; cosine
  between generated target audio and reference audio of the same speaker.
- **Independent evaluation**: second encoder (e.g., CAM++/WeSpeaker; note their
  VoxCeleb training data are not shippable, evaluation-only) and report both;
  calibration anchors are frozen from E0.
- Add same-speaker consistency across multiple target sentences, not only one.
- Avoid rewarding only the training encoder; report encoder agreement.

Identity loss should be added after the reconstruction objective is stable
(otherwise the model can satisfy it with degenerate audio). Ablate with/without.

### 4.5 Compact encoder distillation (E4)

- Teacher: ECAPA embeddings for reference clips and random target clips of
  train speakers.
- Student: `CompactSpeakerEncoder` (0.58M, 192-d) on 16 kHz 80-mel; random
  crops 2–6 s, gain/noise/speed augmentation limited to realistic ranges;
  MSE + cosine to L2-normalised ECAPA + optional train-speaker classification
  head (for representation), with speaker-held-out validation.
- Evaluate on dev/test voices: embedding cosine, verification EER, end-to-end
  SECS; compare with oracle ECAPA adapter. If output geometry differs, fit the
  adapter on compact features too (cheap) rather than assuming transfer.
- Target: ≤1.5M, enrolment p95 ≤100 ms desktop; keep fp16 embedding; test int8
  sensitivity because small embeddings can be fragile.

### 4.6 Voice design (E5)

Training-time data generation (LLM allowed offline, not at inference):
- For each speaker latent `z`, generate multiple accurate natural-language
  paraphrases from measurable attributes (gender, accent/region, F0 register,
  F0 range, pace, energy, breathiness/tilt, age proxy, recording quality) and
  voice metadata. Templates are only a scaffold; paraphrases should vary
  syntax and wording and be checked against measurements.
- Add compositional/contrasting examples and attribute combinations; avoid
  false descriptions and unverifiable claims (e.g., exact age).
- Scale beyond 28 speakers via synthetic blends/selected teacher design voices
  with paired latents; measure description–audio adherence held out.

Models: `TextStyleEncoder` (char-level 3-layer transformer, 0.64M) outputs
(μ, logσ) over the speaker latent; sample `z = μ + σ⊙ε` with user seed. Compare
deterministic point projection, conditional Gaussian, mixture, small flow.
Losses: Gaussian NLL/KL + cosine to target latent + attribute/role classifier
+ paraphrase consistency + diversity regularisation. Evaluate on unseen
descriptions, paraphrases, negation/conflict prompts, 4 seeds, attribute
accuracy, diversity clusters and transcript pass. If voices collapse, fall back
to attribute presets + design-then-clone; never claim free-form design without
held-out evidence.

### 4.7 Direction, emotion and inline expressions (E6/E7)

- Data: same speaker, multiple deliveries. Commercial-safe teacher stack:
  Qwen3-TTS, CosyVoice3, VoxCPM2, Chatterbox (licence review before use);
  Rasa (Tamil, CC-BY-4.0) for later; Breeze/IndexTTS2/F5/OmniVoice/Spark/Fish
  research-only. Generate paired neutral/directed speech for the same target
  sentences, or use in-the-wild emotional corpora where allowed.
- Representation: identity latent `z` fixed; direction encoder produces Δz and
  explicit text-side residual curves (Δlog F0, Δlog energy, Δlog duration,
  pause) and decoder quality residual. Train identity-preserving losses
  (ΔSECS penalty, same-speaker consistency) and evaluate identity drift.
- Emotion classes/intensity: discrete tags first, continuous intensity later;
  intensity Spearman and SER UAR. Do not confuse post-hoc F0/energy scaling with
  learned emotion.
- Inline spans: parser yields span list; clause-level conditioning first, then
  token/frame if boundary continuity is acceptable. Speed/pause deterministic;
  emotion/emphasis learned. Negation/conflict tests.

### 4.8 Paralinguistic events (E8)

- Event inventory: breath, whisper, sigh, laugh, cough, clears_throat, gasp,
  hesitation; add one at a time.
- Data: tagged corpora with acoustic events (NVVSpeech, NVV-SuperBench; licence
  review), teacher-generated tags (Orpheus/CosyVoice3/Chatterbox; commercial
  stack), consented recordings; position labels before/mid/end.
- Supervision: event tokens → duration/F0/energy envelopes and decoder head
  gains (harmonic/noise/pulsed-noise/burst); event-embedding conditioning in
  AdaIN; optional <0.5M residual head. Train event detection/recall gates and
  tagged-transcript ASR. A parser accepting a tag is not evidence.
- Do not claim events until acoustic event classification and human listening
  pass; keep parser strict (reject unsupported tags).

## 5. Evaluation and reporting

Every run reports:
- **Identity**: ECAPA (and second encoder) same/different anchors; generated vs
  reference, teacher vs reference, nearest-voice baseline, same-speaker
  consistency across target sentences, reference-length breakdown.
- **Intelligibility**: text-matched ASR (Whisper large-v3/base; language-
  appropriate judges later), WER/CER with paired bootstrap, teacher-relative.
- **Naturalness**: UTMOSv2/UTMOS22, signal diagnostics (HNR, periodicity, HF
  energy, flatness, clipping), and listening when available.
- **Prosody**: F0 mean/std, duration/rate, energy; teacher/predicted targets.
- **Efficiency**: actual deployed bytes, enrolment latency, synthesis RTF,
  TTFA, peak RAM, CPU model and thread count.
- **Failure examples**: inspect worst sentences/speakers; keep negative results.
- **Provenance/licence**: teacher, data, prompts, seeds, config hashes.

Phase-1 results and exact numbers are in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)
and [BENCHMARKS.md](BENCHMARKS.md); limitations are in
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## 6. Reproducibility checklist

- [ ] Environment lock (torch, kokoro, transformers, speechbrain versions).
- [ ] Corpus manifest hash + split hash + prompt licence note.
- [ ] Teacher revision (Kokoro-82M), voicepack hashes.
- [ ] G2P version and vocab; no silent phoneme aliasing.
- [ ] Training config, seed, step, checkpoint/sha, dev metrics.
- [ ] Export script version and ONNX-vs-PyTorch checks.
- [ ] Error analysis and negative results recorded.
- [ ] No test-speaker selection; final test run declared once.

## 7. Scaling path

1. 28-voice pilot (20 train): architecture sanity + gates.
2. Add 20 synthetic blend speakers from train voices (40 train speakers) and/or
   teacher-designed voices; verify gain from speaker diversity.
3. Phase-1b real speakers: 40 → 100 → 300; test speaker-count vs hours curve.
4. Add emotion/direction/events data from commercial-safe teachers + consented
   corpora; keep separate data manifests and licence namespaces.
5. Only then consider a 10–20M variant, identifying which component (encoder,
   style dims, multi-vector, residual head, decoder capacity) produces the gain.
