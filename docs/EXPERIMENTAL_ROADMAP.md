# Paradee Voice — Experimental Roadmap

This roadmap follows the user's canonical Experiment 0–10 sequence. It is
paired with the detailed acceptance gates in
[research/DATASETS_TEACHERS_EVAL_LICENSING.md](research/DATASETS_TEACHERS_EVAL_LICENSING.md)
§3 and the architecture in [ARCHITECTURE.md](ARCHITECTURE.md). Phase-1 execution
and results are recorded in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) and
[ABLATION_RESULTS.md](ABLATION_RESULTS.md).

## 0. Competing hypotheses

| ID | Hypothesis | Falsifier |
|---|---|---|
| **H1 (capacity)** | Paradee's native 32-d text + 16-d decoder style space can represent unseen speakers after style optimisation, without changing shared weights. | Oracle-style synthesis on unseen Kokoro voices fails to approach teacher speaker similarity (e.g., <0.55 ECAPA) while seen voices succeed. |
| **H2 (regressability)** | A compact mapping from reference audio to native style generalises to unseen speakers (zero-shot). | Oracle styles exist, but a reference→style adapter trained on 20 train speakers fails on dev/test (near nearest-voice or chance). |
| **H3 (identity split)** | Speaker identity is split between prosody/pitch (text style) and timbre (decoder style); identity-preserving direction needs both anchored. | Swapping one half leaves the other unaffected, or identity is localised in one half only. |
| **H4 (compactness)** | A 0.4–0.8M mel speaker encoder can distil the ECAPA geometry within a small SECS loss and drive the same adapters. | Compact encoder fails to preserve unseen-speaker geometry or costs >0.05 SECS end-to-end. |
| **H5 (design)** | A 0.5–0.8M text encoder can map free-form descriptions to a sampled speaker latent, giving paraphrase consistency and seed diversity beyond stock voices. | Descriptions collapse to a single voice, attribute/role accuracy is near chance, or paraphrase consistency is poor. |
| **H6 (direction/events)** | Explicit residual conditioning on the text side (F0/energy/duration) and decoder side (AdaIN/source-filter gains) yields controllable direction/emotion/events while preserving identity. | Emotion changes identity (ΔSECS >0.08), event tags do not produce acoustic events, or quality collapses. |

We do not assume H1–H6. The Phase-1 pilot is designed to test H1–H3 cheaply
before committing to a large training run; H4–H6 follow only if the conditioning
interface proves viable.

## 1. Phase-1a controlled pilot (28 Kokoro English voices)

**Why synthetic?** It is the only setting where every row can carry matched
teacher intermediates (durations, F0, energy, 512-d phoneme features, audio)
from a single teacher forward pass with a licence-clean teacher. It isolates
the architecture question from real-data teacher-alignment problems. It is
**not** evidence for real human speakers.

- Teacher: `hexgrad/Kokoro-82M` (Apache-2.0), CPU/device-canonical source STFT.
- Speakers: 28 English voicepacks; **20 train / 4 dev / 4 test**, speaker
  disjoint. After the v2 correction, base-1.3 voices stay in train and only
  truly unseen voices are held out:
  - Test: `af_bella`, `am_fenrir`, `bf_emma`, `bm_george`.
  - Dev: `af_nicole`, `am_michael`, `bf_alice`, `bm_lewis`.
  - Train: `af_heart, af_alloy, af_aoede, af_jessica, af_kore, af_nova, af_river,
    af_sarah, af_sky, am_adam, am_echo, am_eric, am_liam, am_onyx, am_santa,
    am_puck, bf_isabella, bf_lily, bm_daniel, bm_fable`.
  - See `corpus/kokoro28/split_v2.json`; held-out voices never generate training
    audio; dev/test targets are generated only after split lock.
- Utterances: 120 unique target sentences per train voice; 20 fixed dev/test
  targets; 5 reference clips per voice; reference and target text disjoint.
- Corpus: ~4.5 h, ~0.5 GB, matched teacher forward pass per row.
- Encoders: SpeechBrain ECAPA (oracle, research-only) + compact 0.58M student.
- Adapters: 124.8k text, 120.7k decoder (residual around mean 1.3 voice).
- Evaluation: teacher anchor, fixed 1.3 voices, nearest train voice, oracle
  style upper bound, continuous reference-conditioned model, compact encoder.

**Decision gates (Phase 1a):**
- H1 passes if oracle unseen-speaker ECAPA similarity (generated target vs
  reference) is close to teacher (e.g., ≥0.70; teacher same-voice cross-sentence
  ≈0.96) and substantially above cross-speaker anchor (≈0.23).
- H2 passes if continuous model with ECAPA features reaches ≥0.60 ECAPA on
  test speakers (vs nearest-voice baseline) and beats fixed/nearest baselines;
  WER ≤ base + 1.5 pt; UTMOS within 0.25 of base.
- If H1 fails → widen style dims or unfreeze core (E3); if H2 fails with H1
  passing → increase speaker diversity / encoder quality / multi-vector.
- No test-speaker checkpoint selection; dev only. Freeze anchors before runs.

## 2. Experiment plan (E0–E10)

### E0 — Baseline reproduction and audit (executed)
- Upstream 1.3 ONNX int8/fp32 on 200 held-out sentences; sizes, inputs/outputs,
  cold load, 1-thread RTF, peak RSS; UTMOS/WER/CER; ECAPA anchors; F0/HNR.
- PyTorch vs ONNX equivalence; 8-voice ID anchor; style/identity probe.
- Exit: baseline manifest + anchors frozen. (See `BASELINE_EVALUATION.md`.)

### E1 — Existing cloning comparison (partly executed / literature)
- Compare Kokoro, Inno, KokoClone, Paradee 1.3, Pocket TTS on held-out voices
  and (where possible) unseen real speakers; report SECS, gen-EER, UTMOS, WER,
  RTF, size, licence. Much of this is source-level from
  [research/KOKORO_CLONING_ECOSYSTEM.md](research/KOKORO_CLONING_ECOSYSTEM.md);
  only systems we can run cheaply are benchmarked directly.
- Exit: establish whether any compact method truly clones unseen speakers and
  what representation it uses; narrow claims accordingly.

### E2 — Adapter-only continuous conditioning (Phase-1 probe)
- Frozen 1.3 core; per-speaker oracle style optimisation (capacity boundary);
  ridge/MLP adapter from ECAPA→style; eval on dev/test unseen voices; compact
  encoder variant.
- Metrics: oracle vs teacher ECAPA, adapter vs nearest-voice, F0/duration error,
  mel loss.
- Exit: decide H1/H2; if adapter-only fails, move to E3.

### E3 — Conditional Paradee fine-tuning
- Arms: text-only, decoder-only, both, full; style dims {32+16, 64+32, 128+64};
  continuous adapters vs shared adapter; optional length basis; base voice
  replay. Initialize from 1.3; freeze/unfreeze schedules.
- Data: Phase-1a, then Phase-1b real speakers.
- Metrics: dev/test SECS, gen-EER, WER/CER, UTMOS, F0/duration, base-voice
  regression, sample quality; listening on a small set when possible.
- Exit: choose minimal adaptation that passes gates; preserve fallback.

### E4 — Compact reference encoder
- Distil ECAPA (192-d) into 0.58M encoder; sweep sizes 0.2–1.5M and embedding
  dims 16/32/64/96/128/192; train on train speakers with augmentations; evaluate
  verification/probe EER, embedding cosine, end-to-end SECS, enrolment latency,
  quantisation sensitivity. Candidate encoders: compact Conv2D/ECAPA-lite/
  ReDimNet-B0-class; licences for training data (VoxCeleb not shippable).
- Exit: encoder within +0.03 SECS of ECAPA; enrolment p95 ≤100 ms; int8 safe.

### E5 — Natural-language voice design
- Data: descriptions paired with speaker latents; LLM-generated paraphrases
  and attribute compositions during training (LLM not at inference); teacher
  design voices (Qwen3-TTS-VD, VoxCPM2; Breeze research-only).
- Arms: deterministic projection, conditional Gaussian, mixture, small flow;
  VAE/attribute/contrastive losses; seed diversity; prompt paraphrase.
- Evaluation: role/attribute adherence, transcript pass, diversity clusters,
  seed reproducibility, unseen/negation/conflict prompts; human preference if
  possible. Breeze-style benchmark as reference only (unlicensed data).
- Exit: beat stock-voice selection/blending; if design collapses, roll back to
  attribute presets + design-then-clone.

### E6 — Voice direction / emotion / identity preservation
- Data: same speaker, multiple styles; teacher pairs (CosyVoice3, Qwen3-TTS,
  Chatterbox; Breeze/IndexTTS2 research-only); Rasa Tamil for later; express
  reference data where permitted.
- Conditioners: instruction encoder → Δz + text-side residual curves +
  decoder quality residual; same-speaker consistency loss; identity anchor;
  optional GRL/classifier.
- Metrics: adherence (LLM rubric/human), SER UAR, intensity Spearman, ΔSECS,
  gen-EER, UTMOS, WER, F0/energy/rate changes.
- Exit: direction changes prosody/affect without identity drift; rollback to
  smaller direction set if ΔSECS exceeds threshold.

### E7 — Inline expression spans
- Parser + span-level conditioners; sentence vs clause vs token/frame control;
  boundary continuity; tags: emotion, speed, pause, emphasis, mixed spans.
- Metrics: tag/position following, boundary clicks, WER, UTMOS, ΔSECS, speaker
  consistency across transitions.
- Exit: phrase-level control works without identity drift; unsupported tags are
  explicitly rejected.

### E8 — Paralinguistic events
- Data: NVVSpeech/NVV-SuperBench (licence review), Orpheus/CosyVoice3/Chatterbox
  generated tags (commercial-safe stack), consented recordings; event set
  breath/whisper/sigh/laugh/cough/throat-clear/gasp/hesitation.
- Architecture: event tokens into text-side envelopes + decoder head gain
  conditioning; optional <0.5M residual head.
- Metrics: event F1/recall/FP, position, tagged-transcript CER/WER, UTMOS,
  ΔSECS, human rating. Do not claim support from parser acceptance alone.
- Exit: genuine acoustic events with acceptable intelligibility and identity.

### E9 — Compression and deployment
- Export fp32/int8 ONNX; investigate int4 weight-only/mixed precision, operator
  fusion, shared DFT bases, vocabulary/lexicon compression, runtime memory.
- Measure actual installed bytes (core, encoder, design, G2P, lexicons,
  runtime), cold start, enrolment latency, TTFA, RTF, peak RAM on desktop and
  ARM; browser feasibility. Validate int8/int4 against PyTorch and against
  speaker/emotion metrics.
- Exit: ≤12 MB quantised core, ≤15 MB package; no significant identity or
  naturalness damage; offline inference verified.

### E10 — Language transfer
- First English must pass E2–E8 gates. Then port to Tamil, then Singapore
  Hokkien; later Malay/Mandarin/Cantonese as data permits.
- Reuse matched teacher strategy: Kokoro-Tamil/Rasa (consented, CC-BY-4.0),
  Maya 2 (Apache, synthetic personas), clean G2P; Hokkien needs clean
  licensed data/teacher (MERaLiON/OmniVoice are NC → research-only).
- Keep speaker identity independent of language via the shared latent/style
  interface; for tonal languages, direction must not override lexical tone
  (tone-token placement before nucleus; F0 residuals gated by tone).
- Exit: language-specific metrics (CER/CER, native listener AB, tone pairs,
  cross-lingual SECS) relative to teacher; no commercial claim for NC lineage.

## 3. Compute, data and checkpoint policy

- **Phase-1a compute**: corpus generation ~10–15 min on one L4; oracle probe
  ~20–30 min on L4; text fine-tune ~0.5–1 h; decoder clean + GAN ~1–3 h on
  A10G/L4; encoder distillation ~0.5–1 h; evaluation ~0.5 h. Total well under
  10 GPU-hours.
- **Phase-1b**: 40 consented LibriTTS-R speakers + 5 dev + 5 test; 0.5–1 h per
  speaker; teacher adaptation per speaker is the dominant cost (weeks, not
  days). Start with zero-shot external eval of the synthetic-trained model,
  then speaker adaptation, then matched cloned intermediates only if licence
  allows.
- **Scale**: prefer more speakers first (100 → 300 → 1,000), not more sentences
  per speaker; report speaker count vs data-volume curves. Our 28-voice pilot
  is far below the 30–50 training-speaker target for a claim of generalisation;
  blends/extra teacher-designed speakers are the cheapest next step.
- **Checkpoint selection**: dev speakers only; fixed step grid; final test once
  per declared run. Save all checkpoints every 500 steps; resume-safe. Record
  git commits, teacher revision, vocab, manifest hash, config, seed, sample
  hashes. Roll back to last green checkpoint on regression.
- **Decision gates**: use the quantitative gates in
  `research/DATASETS_TEACHERS_EVAL_LICENSING.md` §3; do not waive identity or
  leakage gates for demos. Human listening remains the release gate.

## 4. Rollback strategy

1. Keep upstream 1.3 and all prior stable models untouched; baseline is always
   runnable.
2. If continuous conditioning fails, fall back to the fixed voice table and
   document the negative result.
3. If compact encoder fails, keep cached style vectors / ECAPA prototype
   research-only and do not claim compact cloning.
4. If design fails, ship direction + fixed voices and call design "planned".
5. If direction drifts identity, reduce to discrete emotion tokens or speed/pause
   only and re-evaluate.
6. If events fail acoustic gates, remove tag claims and ship parser as
   unsupported-tag rejection.

## 5. What would change the plan

- A teacher with genuinely open zero-shot cloning, design and emotion (e.g.,
  Apache-2.0 Qwen3-TTS) could supply matched multi-style data and shorten E5–E8.
- A compact open system with in-context latents (Pocket-style) that supports
  Tamil could shift the architecture bet from A to B; it has not yet been
  demonstrated in Phase 1.
- If a 10–20M variant yields a large identity/design gain and stays deployable,
  the roadmap allows it; we will identify which component/mechanism is
  responsible rather than just increasing parameter count.

---

## Phase-2 outcome update (2026-12-15)

Executed since the plan was written; details in
[PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md):

- **E3b per-block/multi-vector style bank:** implemented with exact Phase-1
  parity; **negative** on dev at 20 speakers (dev losses worse; overfit).
  Deferred until ≥100 real speakers/stronger regularisation.
- **E3c ECAPA speaker-consistency loss:** **positive on synthetic test** (ECAPA
  .443 → .495 per clip; WavLM/UTMOS/WER unchanged or better). **Did not transfer
  to real speakers** (ECAPA normalized .076 → .073 on 6 LibriTTS-R speakers).
- **E4c reference-F0 consistency loss:** **negative** (dev loss 2.56 vs 1.54).
- **E5 voice design:** feature-level prototype only; template/grid captions,
  seen-template .65 vs held-out phrasing .32, audio eval cut at timebox.
- **E6 real-speaker probe:** the Phase-1 compact ONNX prototype is
  intelligible/natural on real unseen speakers (WER 0.95%, UTMOS22 4.365) but
  **does not clone them** (ECAPA normalized .076). Synthetic results overstate
  real identity.
- **Next gate (revised):** real-speaker training/adaptation first; use
  synthetic-only runs for architecture screening, never as cloning evidence.
  Re-test speaker loss + per-block bank on ≥100 real speakers with
  gender-matched anchored evaluation and blind listening.

---

## Phase-3 outcome update (2026-12-16)

- Encoder-vs-conditioning diagnostic: teacher ECAPA features do not fix real
  identity (.184 vs .199 compact); compact encoder is not the main cause.
- Real reference features are 16–17 ECAPA std OOD.
- Oracle native-style capacity on real speakers: .31–.62 (6 speakers), .270
  for the user's own voice; current .04–.35 / ≈0. Mapping is the bottleneck.
- Real-reference residual mapper (17 real speakers) overfit; compact-bank
  retrieval, RMS/descriptor corrections did not generalise. User's voice:
  current ≈0, retrieval .062, mapper −.008, norm+clip −.020, oracle .270.
- **Revised next gate:** real-audio teacher/target extraction and real-speaker
  training (text + decoder), with gender-matched real anchors, the user's
  consented voice as a held-out test, and real-speaker listening.

---

## Phase-4 outcome update (2026-12-16)

- Built a 15-train/3-dev real LibriTTS-R corpus (240 targets, ~20 min) with
  Whisper+G2P approximate alignment, audio F0/N, teacher text `t_en` and
  compact reference features; fine-tuned text and decoder from Phase-2.
- Text adaptation improved real dev durations (dur MAE 1.66 → 0.71) and F0
  (RMSE 96.8 → 67–86 Hz) but N loss stayed 3.7–4.2; adapter/core overfit.
- Every real-decoder variant collapsed intelligibility (WER 46–153%, UTMOS22
  1.2–1.6 vs base 1.14%/4.42); text-only adaptation degraded WER to 11.7–14.9%
  with no identity gain. The user's voice was not improved.
- **Revised next gate:** hours of real speech + hundreds of speakers +
  phoneme-level forced alignment + real teacher/stronger decoder + joint
  consistent training, with WER/UTMOS/listening gates. Phase-2 remains the
  best usable model; no Phase-4 checkpoint is shipped.

---

## Phase-5 outcome update (2026-12-16)

- Assessed and used `RPGForgeAI/librivox-character-voices`: 3,713 voices /
  18.8 h, 3,300 CC0 + 413 CC-BY; selected 926 CC0 clips/642 readers;
  reader-disjoint corpus 888 prepared voices (449 train readers / 2.32 h;
  96 dev; 97 test), reference = first 6 s, target = disjoint remaining speech.
- Baseline on 60 unseen LCV readers: ECAPA .095, normalized **.015** vs real
  anchor .791; UTMOS22 4.335; WER 1.38% → natural generic TTS, not cloning.
- Text-only LCV adaptation: best real identity movement so far (normalized
  .035; cross-dataset .059; user −.015) but WER 5.86%/UTMOS22 3.465; frozen-core
  WER 4.43%/UTMOS22 2.829, no LCV identity gain.
- Real decoder fine-tuning at 30× Phase-4 speakers still collapses: WER
  100–102%, UTMOS22 1.27–1.31; student-consistent also WER 100%/UTMOS 1.30.
- **Next gate:** exact phoneme-level forced alignment, better F0/energy targets,
  a real-speech-capable decoder/head or permitted real-cloning teacher, joint
  consistent training with synthetic replay, and WER/UTMOS/listening gates.
  Phase-2 remains the best usable model; no LCV checkpoint is shipped.

---

## Phase-6 outcome update (2026-12-16)

- Literature review found no 8–12M system cloning real speakers with our style
  interface; only sub-20M evidence is Kyutai Pocket TTS small models.
- Benchmarked official Pocket TTS larger-baseline/7m/2m on our harness: **real cloning
  achieved** — LCV ECAPA normalized .570/.531/.377 (base .015), real macro
  .852/.821/.665 (base .002), user .510/.415/.154 (base −.038; ≈.563/.493 with
  15.15 s reference), WER ~4–6%, UTMOS22 ~4.0–4.3.
- Our 8M ONNX package remains best for generic TTS (WER 1–2%, UTMOS 4.3–4.4)
  but does not clone; Pocket TTS is external (MIT code, CC-BY-4.0 gated weights,
  45–107 MB fp32, PyTorch CPU, not redistributed).
- **Next:** adopt 7m/larger-baseline as research cloning backend; quantize/ONNX-compress 2m
  or distill larger-baseline into 8–12M; port in-context flow-matching recipe and train on
  LibriTTS-R/HiFiTTS-2; improve user clone with 10–20 s clean reference/default
  100M model; keep private voice private.

---

## Phase-7 outcome update (2026-12-16)

- Trained our own fine-tune: official Pocket TTS 7m on 628 LCV train voices /
  2.32 h, 1000 steps (best step 250) on one L4.
- Our 7m-LCV checkpoint clones real speakers: LCV ECAPA .451/.521, real macro
  .520/.768, user .277/.406, WER 4.0–6.0%, UTMOS22 4.12–4.22 — comparable to
  official 7m but not better; larger Pocket baseline (historical) best identity; our 8M ONNX still
  does not clone.
- Checkpoint private (gated CC-BY-4.0 derivative); next: fine-tune on
  HiFiTTS-2/LibriTTS-R 200 h+ (5–20k steps), or from-scratch/distill to 8–12M
  ONNX; license review before releasing derivative weights.
