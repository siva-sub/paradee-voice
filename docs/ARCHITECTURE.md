# Paradee Voice — Architecture Design

Status: Phase-1 design and pilot implementation. Upstream Paradee-8M v1.3 is
unchanged and remains the baseline/fallback. Everything below marks what is
**implemented and tested**, what is **prototype-only**, and what is **planned**.

Companion documents: [RESEARCH.md](RESEARCH.md), [TRAINING_STRATEGY.md](TRAINING_STRATEGY.md),
[EXPERIMENTAL_ROADMAP.md](EXPERIMENTAL_ROADMAP.md), [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md),
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md), [LICENSING.md](LICENSING.md).

---

## 1. What upstream Paradee actually is

Paradee-8M v1.3 is a half-wise, sequence-level distillation of Kokoro-82M
(StyleTTS 2 + iSTFTNet). It is a single ONNX graph, `input_ids → waveform`, with
one 8-row voice table per half. Measured from the released PyTorch files
(`paradee_voice/assets/paradee_v13/`, `modal_app.py --stage inspect`):

| Component | Params | Notes |
|---|---:|---|
| Text side — **total** | **4,232,052** | 8 voices × 32-d text style included |
| · CustomAlbert (256-d, 6 layers, 4 heads, interleaved 768) | 846,080 | phoneme context |
| · `bert_encoder` Linear 256→192 | 49,344 | |
| · ProsodyPredictor (DurationEncoder + LSTM + F0/N AdaIN stacks) | 2,162,740 | duration, F0, energy |
| · TextEncoder (conv stack + BiLSTM 192→192) | 812,160 | phoneme features |
| · `asr_proj` 192→512→512 | 361,472 | teacher 512-d feature space |
| · `style` table [8,32] | 256 | text-side style |
| Decoder side — **total** | **3,652,734** | 8 voices × 16-d decoder style included |
| · `encode` AdaIN block 514→256 | 751,944 | |
| · `decode` 4 AdaIN blocks | 1,877,738 | last block upsamples ×2 |
| · `F0_conv`, `N_conv` | 10 | stride-2 downsampling |
| · `asr_res` 512→64 | 32,896 | residual phoneme features |
| · `head` SourceFilterHead2 (v2) | 990,018 | frame-rate harmonic source-filter |
| · `style` table [8,16] | 128 | decoder-side style |
| **Total** | **7,884,786** | int8 ONNX 8.463 MB; fp32 34.78 MB |

(Upstream's README quotes 7,884,594; that is the 4-voice v1.1/v1.2 count. v1.3
adds 8×32 + 8×16 instead of 4×32 + 4×16, i.e. +192 parameters → 7,884,786.)

**Graph interface (v1.3):** `input_ids` int64 `[1,T]` (phoneme ids, pad 0 at both
ends, T ≤ 512), `speed` float32 `[1]`, `voice` int64 `[1]` (0–7) → `waveform`
float32 `[1,S]` at 24 kHz. Frame grid: 600 samples = 25 ms = 40 fps; F0/N are at
300-sample = 80 fps, so 2F values for F frames. The frame-rate head renders
80 fps trunk features into a 160 fps STFT grid (600-sample window, 150 hop) and
never upsamples an audio generator.

### 1.1 Where everything enters

```
phoneme ids [1,T]
   └─ CustomAlbert → bert_encoder → d_en [1,192,T]
          │
          ├─ + s_text (32-d, concat + AdaLN) → DurationEncoder → BiLSTM
          │        → duration_proj (50 bins) → sigmoid sum → dur [1,T] frames
          │        → round → alignment A [T,F]
          │        → en = d @ A → shared BiLSTM
          │             ├─ F0 AdaIN stack (s_text) → F0 [1,2F]  (80 fps)
          │             └─ N  AdaIN stack (s_text) → N  [1,2F]  (80 fps)
          └─ TextEncoder → asr_proj → phoneme features [1,512,T]
                   └─ @ A → asr [1,512,F]
asr, F0, N, s_dec (16-d)
   → decoder encode/decode AdaIN trunk (80 fps, 2F frames)
   → SourceFilterHead2:
        sine bank from F0 (64 harmonics, phase-locked, >11 kHz muted)
        + plain noise + pitch-pulsed noise (m=1,2) + short-window burst noise
        predicted harmonic gain/phase (G=80 mel-spaced points, 2 frames/trunk frame)
        predicted noise/burst gains + pulse shift
   → 24 kHz waveform
```

**Speaker identity is split across two 16/32-d vectors and the shared weights**
— not stored in a speaker embedding. The text-side vector sets pitch register,
duration/rhythm and some timbre through the prosody path; the decoder-side
vector sets spectral envelope/timbre through AdaIN in the decoder trunk. Our
style-swap probe (§3 of [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)) confirms both
matter: fixing text style and interpolating decoder style moves ECAPA identity
smoothly while F0 stays fixed; interpolating text style moves F0 smoothly while
decoder timbre stays fixed.

### 1.2 Kokoro's length-indexed style and what Paradee dropped

Kokoro's voicepack is `[510,1,256]`; row `r` corresponds to `r+1` phonemes
(`pack[T-3]` with pads). `[0:128]` is decoder timbre, `[128:256]` is predictor
prosody. Across 54 stock voices, timbre is nearly length-invariant after ~50
phonemes (95.0% voice / 3.5% length variance for rows ≥ 50), while prosody is
length-dependent (66.3% / 21.1% / 12.6% voice/length/interaction; row 0 is an
outlier). Paradee replaces this with one constant vector per voice per half,
so it relies on text context to infer length-dependent prosody. Our 28-voice
measurement including short rows (10–500 phonemes) shows the same trend:
timbre 67.0% between-voice / 33.0% within-voice-length; prosody 14.2% / 85.8%.
A constant 16-d decoder vector is defensible for timbre; a constant 32-d text
vector gives up explicit length conditioning and is a plausible cause of
short-utterance prosody mismatch.

---

## 2. Design goals and constraints

1. Genuine zero-shot reference conditioning on unseen speakers, with no
   per-speaker fine-tuning and no inference-time optimisation.
2. Offline natural-language voice design with seed-controlled one-to-many
   sampling and reusable voice latents.
3. Natural-language direction and emotion that preserve identity.
4. Inline expressive/paralinguistic controls that are backed by acoustic
   supervision, never tag-only claims.
5. ~8–12M parameters core, ≤12 MB quantised core, ≤15 MB English package
   including front end, CPU inference near upstream speed.
6. Backward compatibility with released voices where feasible; no regression of
   baseline quality; all original checkpoints preserved.

---

## 3. Recommended architecture: A + compact front ends

The Phase-1 recommendation is **Hypothesis A (continuous reference-conditioned
source-filter)** with explicit, testable extensions for length, multi-vector
conditioning and events (**B/C**). We do **not** replace the source-filter
synthesis path: the bottleneck for the requested capabilities is conditioning,
not waveform rendering.

```
                    ┌──────────────────────────────┐
 reference audio ──►│ compact speaker encoder E    │──► z_id [128-d]  (offline, cached)
 (3–10 s, 24 kHz)   │ 0.58M params (mel → emb)     │        │
                    └──────────────────────────────┘        │ + explicit prosody stats [8–16]
                                                            ▼
 voice description ─► compact description encoder T ─► (μ, log σ) over z ──► sample z
 (optional / design)  0.64M params, char transformer          │
                                                              ├─► z (196-d pilot / 140-d target)
 direction text ────► direction encoder D ─► Δs_text, Δs_dec, ΔF0/ΔE/Δdur  │
                                                              ▼
                    ┌─────────────────────────────────────────────┐
                    │ style adapters  A_text: z→s_text [32]       │
                    │                 A_dec : z→s_dec  [16]       │
                    │ (+ optional length basis / multi-vector)    │
                    └───────────────┬─────────────────────────────┘
                                    │ s_text, s_dec
          ┌─────────────────────────┴──────────────────────────┐
          ▼                                                    ▼
   Paradee text side (4.23M)                     Paradee decoder side (3.65M)
   dur / F0 / N / asr features                    AdaIN trunk + SourceFilterHead2
          └─────────────────────────┬──────────────────────────┘
                                    ▼
                              24 kHz waveform
```

**Implemented in this phase:**
- Explicit-style wrappers for both halves (`src/paradee_voice/models.py`).
- `StyleAdapter(z → s_text / s_dec)` (residual around released mean voice;
  124,840 text params, 120,728 decoder params for 196-d input).
- `CompactSpeakerEncoder` (mel → 192-d, 578,273 params), intended to distil the
  SpeechBrain ECAPA teacher used in the pilot.
- `TextStyleEncoder` (char-level 3-layer transformer → Gaussian latent,
  644,352 params) for design; latent shared with the same adapters.
- Continuous text/decoder trainers initialized from v1.3
  (`scripts/train_continuous_text.py`, `scripts/train_continuous_vhead.py`).
- Matched 28-voice Kokoro pilot corpus and reference-feature pipeline.

**Pilot choice:** because a compact speaker encoder trained on only 20
synthetic speakers may itself be the bottleneck, the first controlled
experiment uses a frozen **ECAPA-TDNN** reference encoder (SpeechBrain,
20.8M, 192-d) plus four explicit statistics (mean F0, F0 std, RMS, duration)
→ `z` of 196-d. This is an *oracle encoder* for architecture testing only; it
is not shippable (size and VoxCeleb training provenance). Once the conditioning
interface is validated, the 0.58M compact encoder is distilled and swapped in
(E4). The adapters are deliberately separate for text and decoder sides so that
staged training mirrors upstream; a shared adapter is a later simplification.

---

## 4. Tensor shapes and parameter budget

### 4.1 Conditioning tensors (pilot)

| Tensor | Shape | Meaning |
|---|---|---|
| reference WAV | `[S]`, 24 kHz, 3–10 s | enrolment input |
| reference log-mel (compact encoder) | `[1,80,T]`, 16 kHz, 10 ms hop | encoder input |
| ECAPA embedding | `[192]` | teacher speaker representation |
| prosody stats | `[4]` | mean F0, F0 std, RMS, duration |
| `z` | `[196]` | `[ECAPA; stats]`, standardized for the adapter |
| `s_text` | `[32]` | text-side style |
| `s_dec` | `[16]` | decoder-side style |
| predicted latency (optional) | `[8]` | length-basis index from phoneme count |
| description tokens | `[T_d]`, T_d ≤ 128 | char ids |
| description latent | `μ, logσ` `[196]` | design output (or `[64]` + flow) |

### 4.2 Parameter budget

| Component | Pilot (ECAPA, research-only) | Target (compact encoder) |
|---|---:|---:|
| Paradee core (text + decoder) | 7,884,786 | 7,884,786 |
| Text adapter | 124,840 | 124,840 |
| Decoder adapter | 120,728 | 120,728 |
| Compact speaker encoder | — | 578,273 |
| Description encoder | 644,352 | 644,352 |
| Length basis / direction / tags (optional) | +0–0.3M | +0–0.5M |
| **Total core + front ends** | **~8.8M** (+20.8M research ECAPA) | **~9.35M** |
| Quantised core (core + adapters + encoder) | ~8.7 MB + ECAPA excluded | ~9.2–9.8 MB |
| Complete English package incl. G2P (~0.9 MB), lexicons, runtime glue | — | ~11–13 MB (target ≤15 MB) |

Parameter counts are from `modal_app.py --stage inspect` on the released 1.3
weights and from instantiating the new modules. Deployed sizes are measured
after export, not inferred from parameter counts.

---

## 5. Conditioning mechanisms

### 5.1 Global speaker latent (implemented)

`z = [ECAPA(reference mean); prosody stats]`; adapters map `z` to native
styles. Reference clips are averaged in ECAPA space (L2-normalized) and stats
averaged; training samples one reference clip per target utterance and adds
small feature noise, so the system sees single-clip conditions, while
evaluation can use 3–5 clips. `StyleAdapter` output is `base + MLP(z)` with
`base` the mean of the four English 1.3 rows, initialising the model near its
pretrained average voice. Style dropout (5%) replaces `z` with the train mean,
giving a graceful average voice and regularising the adapter.

This directly tests: *does a 48-float native style interface carry unseen
speaker identity?* The oracle-style probe answers the capacity half; the
continuous trainers answer the regression half.

### 5.2 Length conditioning (planned ablation)

Kokoro's prosody style is length-indexed. A constant text style forces the
model to infer length only from tokens. Cheap fixes, in order of complexity:
1. a learned low-rank length basis `B_k[32]` indexed by `phoneme_count` bucket
   (`s_text = A_text(z) + B_k`), +32–256 params;
2. duration-conditioned bias predicted from the text-side duration estimate;
3. a sequence of 2–4 style tokens (multi-vector) fed to the predictor via
   cross-attention/FiLM.
We will ablate (1) only if short-utterance F0/duration errors remain after
continuous training.

### 5.3 Multi-vector reference conditioning (Hypothesis B, research)

A single global embedding entangles accent, cadence, channel and emotion. If
global `z` fails on unseen speakers or reference-length sensitivity, add:
- K=4–8 reference tokens `[K,64]` from a small sequence encoder over the
  reference mel;
- lightweight cross-attention / FiLM in the decoder trunk and text-side
  adapter;
- optional explicit 8–16 prosody stats (already included as 4 in pilot).
Budget: 0.1–0.4M; cache 0.5–1 KB/token set; inference cost small. Only adopt if
it beats global conditioning on held-out speakers with the same data.

### 5.4 Direction and emotion (planned, not trained in Phase 1)

Home: text-side prosody predictor plus a smaller decoder-side quality residual.
- `DirectionEncoder(direction_text)` → `Δz_direction` (or direct
  `Δs_text, Δs_dec`) and explicit residual targets `Δlog F0`, `Δlog energy`,
  `Δlog duration`, pause probability.
- Train on same-speaker multi-style data so identity is held constant; add a
  speaker-consistency loss (frozen verifier cosine between generated and
  reference audio) and an identity-preservation regularizer on `Δz`.
- At inference, `z_total = z_speaker + Δz_direction`; identity latent remains
  the anchor; all direction must be learned, not just speed/pitch multipliers.
- Inline tags are parsed into spans; each span gets its own residual. Pauses
  and speed can be applied deterministically; emotion/tag semantics require
  trained residuals (E6/E7).

### 5.5 Paralinguistic events (planned, not trained in Phase 1)

The source-filter head has exactly the controls events need: harmonic gain,
plain-noise gain, pitch-pulsed noise gains (m=1,2), short-window burst noise
gain, and pulse shift. Planned interface: event tokens in the phoneme/tag
stream → (a) text-side duration/F0/energy envelopes that insert a short event
span or modify surrounding prosody; (b) event embedding added to decoder AdaIN
and to head outputs (harmonic/noise/burst gains). Initial event set:
`[breath]`, `[whisper]`, `[sigh]`, `[laugh]`, `[cough]`, `[clears_throat]`,
`[gasp]`, `[hesitation]`; only claim after acoustic supervision and event
detection/recall gates. No event capability is claimed in Phase 1.

---

## 6. Training-time flow

### 6.1 Corpus

`scripts/gen_corpus.py` builds a matched teacher corpus:
- 28 English Kokoro voices, speaker-disjoint 20 train / 4 dev / 4 test.
- One Kokoro forward pass per row: `ids, dur, pred_dur, d, t_en, F0, N, audio`.
- Reference clips (5/voice) and targets (120/train voice, 20/dev/test voice)
  come from disjoint sentence pools; targets never overlap references.
- Audio is rendered with the harmonic-source STFT on CPU (`cpu_source_stft`) and
  a fixed seed per utterance, matching upstream's device-canonical trick.
- **Provenance is row-local.** No feature is borrowed from a different teacher
  or a different synthesis target. Prior-project failures from mismatched
  pseudo-intermediates are a hard design constraint.

### 6.2 Staged training (mirrors upstream, adds conditioning)

1. **Reference features** (`scripts/precompute_features.py`): ECAPA + stats for
   every reference clip.
2. **Text side** (`scripts/train_continuous_text.py`): initialise TextStudent
   from 1.3; train adapter (+ core depending on arm) with
   `log-dur L1 + F0 L1/100 + N L1 + asr L1`, teacher-forced alignment. Joint
   training of core and adapter is the planned default; frozen-core adapter-only
   is the E2 arm.
3. **Decoder side** (`scripts/train_continuous_vhead.py`): initialise VDecoder
   from 1.3; train decoder adapter (+ core depending on arm) with log-mel +
   multi-resolution STFT, fine-STFT, harmonicity and modulation statistic
   losses; then adversarial stage with MPD/MRD, mel weight 3. Teacher features
   are used for decoder training, as upstream does, isolating timbre mapping
   from text-side errors.
4. **Joint/end-to-end fine-tune (if needed)**: unfreeze both halves with
   end-to-end mel loss and speaker-consistency loss; style conditioning dropout
   and base-voice replay protect existing voices.
5. **Compact encoder distillation (E4)**: train 0.58M mel encoder to regress
   ECAPA on train-speaker audio (MSE + cosine + speaker classification), with
   augmentation; validate on dev; swap into synthesis and fine-tune adapters.
6. **Design/description encoder (E5)**: pair descriptions with speaker latents
   (ECAPA + stats); train VAE-style (KL + cosine/attribute losses), with
   paraphrase augmentation; sample `z` for one-to-many voices.
7. **Direction/emotion (E6)** and **events (E7/E8)** are separate phases with
   teacher-generated, matched multi-style data (commercial-safe stack:
   Qwen3-TTS, CosyVoice3, VoxCPM2, Chatterbox, Orpheus after licence review;
   Breeze research-only).

### 6.3 Losses

- **Baseline-preserving**: upstream text losses, log-mel + MR-STFT + fine-STFT,
  harmonicity and modulation statistic losses, GAN/feature matching. Do not
  remove what made v1.1/v1.3 sound clean.
- **Identity**: frozen verifier cosine between generated audio and reference
  audio (same speaker), plus same-speaker consistency across target sentences;
  use SpeechBrain ECAPA for training/diagnostics and report a second independent
  encoder for evaluation. Avoid optimising only the training encoder.
- **Disentanglement (planned)**: direction residual regularisation, speaker
  classifier / gradient reversal on direction latents, paired same-speaker
  different-style data.
- **Description alignment (planned)**: audio-text contrastive or attribute
  prediction, latent likelihood, diversity regularisation (seed variance vs
  prompt consistency).

---

## 7. Inference-time flows

### 7.1 Voice enrolment / cloning

```
reference.wav (3–10 s, 16 kHz or 24 kHz)
  → resample/mono/VAD (offline preprocessing)
  → compact encoder → embedding [192] + prosody stats [4]
  → standardise → trainable adapters → s_text [32], s_dec [16]
  → cache Voice object {version, encoder hash, z, s_text, s_dec, stats, provenance}
```
Normal inference uses no gradients, no teacher, no network. `Voice` can be
saved (~1–2 KB JSON/`.paradee`) and reused without drift. We report enrolment
latency separately from synthesis latency.

### 7.2 Synthesis (cloning / fixed voices)

```
text → offline G2P → phoneme ids → [style s_text, s_dec] + optional direction
  → text side: durations → alignment → F0, N, phoneme features
  → decoder: AdaIN trunk + source-filter head → 24 kHz audio
```
One graph can accept `input_ids`, `speed`, and a 48-float `style` vector (with
`voice` index kept as a legacy path mapping to table rows). Voice style caching
means reference encoding is paid once per voice, not per request. Streaming is
possible at the 25 ms frame level if the text side is run first; initial
implementation is non-streaming.

### 7.3 Voice design

```
description → char tokenizer → TextStyleEncoder → (μ, logσ)
  → z = μ + σ ⊙ ε, ε ~ N(0,I) seeded by user seed
  → same adapters → s_text, s_dec → synthesis
```
Same description + seed reproduces the voice; different seeds sample a family
of voices. A designed voice can be saved/reused; no reference audio needed.
The pilot will test whether a small text encoder can generalise semantics and
composition; if 28 synthetic speakers are too few, scale to teacher-designed
voices / synthetic attribute combinations before making claims. "Design then
clone" (generate a reference, enrol through the compact encoder) is a fallback
that keeps one code path.

### 7.4 Direction and expressive spans

```
z_speaker + direction text → Δz / residual curves (+ identity constraints)
```
Instruction is converted once per request (or per span). Inline tags are parsed
into spans; deterministic controls (`[speed=...]`, `[pause=...]`) are applied by
the runtime; learned controls (emotion, emphasis, events) require the trained
conditioners. The parser must reject or clearly mark unsupported tags rather
than silently reading them aloud or pretending they worked.

### 7.5 Inline tags and events

Grammar (planned): `[emotion=happy intensity=0.7] ... [/emotion]`,
`[speed=slow]`, `[pause=500ms]`, `[emphasis] ... [/emphasis]`, and event tags
`[laugh]`, `[breath]`, etc. Parser output is a flat span list with positions,
which the runtime maps to conditioning segments/events. Linguistic text is
passed to G2P; control tags are never spoken.

---

## 8. Backward compatibility and export

- **Keep released voices**: the 8 learned rows remain in the checkpoint. The
  continuous model conditions on style vectors; a legacy `voice` index maps to
  the same rows through the same graph. Base-voice replay and a low fine-tune
  LR protect them; E3 must report UTMOS/WER regression on the eight voices.
- **Export**: core graph takes `input_ids [1,T]`, `speed [1]`, `style [1,48]`
  (and optional direction/events later), plus legacy `voice` path. Enrolment
  encoder exported separately; design encoder exported separately. int8
  per-output-channel weights + fp16 vectors + generated DFT bases as upstream;
  verify graph vs PyTorch on identical noise and report int8 deltas.
- **Deferred modules**: compact encoder and description encoder are not in the
  synthesis graph; failure or removal degrades gracefully to cached style
  vectors / fixed voices. This keeps the synthesis latency and size unchanged.
- **Offline contract**: eSpeak is avoided in the English path via Paradee's
  learned G2P; all models, lexicons and voices are local. Teacher models and
  training-time LLMs are never required at inference.

---

## 9. Alternatives and decision criteria

| Hypothesis | What changes | Added params | Why consider | Gate to adopt |
|---|---|---|---|---|
| **A. Continuous style + compact encoder** (recommended) | adapters predict native 32+16 styles from reference/description | ~0.25M adapters + 0.58M encoder + 0.64M design | smallest change, reuses 7.88M core, cache ~1–2 KB | held-out SECS ≥0.60, gen-EER ≤8%, WER ≤base+1.5 pt, E2/E3 gates |
| **A+ length basis** | add low-rank style bias keyed by phoneme count | <10k | fixes short-utterance prosody loss from length-indexed teacher | only if short-ref/short-text F0/dur error materially drops |
| **B. Multi-vector / in-context latents** | sequence encoder tokens + cross-attention or Pocket-style prefix | 0.3–1.5M | better accent/cadence/channel; sequence conditioning | adopt if global z plateaus >0.05 SECS below teacher or reference-length sensitivity fails |
| **C. Compact latent residual head** | one-step flow/MLP residual on F0/energy/gains at 12.5–25 Hz | <0.5M | expressive/event capacity; decouples prosody from identity | adopt if direction/event gates fail with residual curves alone |
| **Full replacement (Pocket/Phonon)** | new codec/latent LM backbone | 10–100M | modern in-context voice prompting | only if A/B fail and a measurable quality gain justifies size; not first |

**Why not simply copy Breeze/Qwen3?** Their capabilities come from 0.6–3.5B
autoregressive token models with large in-context audio token streams. An 8–12M
model cannot reproduce that capacity; the credible path is to distil the
*conditioning semantics* (which axes matter and how they map to acoustic
controls) into a compact, explicit interface, then let the source-filter core
render. Breeze's dual-CFG direction is a useful identity-preserving idea, but
the inference cost (multiple forward branches per frame) is incompatible with
Paradee's efficiency target; we prefer training-time conditioning over
test-time guidance.

---

## 10. Known architecture risks

1. **Frozen-core capacity**: 32+16 style dims may not span unseen speakers.
   Oracle-style probe tests this before any large training.
2. **Identity split across two adapters/halves**: text style controls pitch and
   decoder style controls timbre; changing one can drift identity. Direction
   must be trained with identity constraints, not assumed independent.
3. **Small-speaker bias**: 28 synthetic Kokoro voices (20 train) are a
   controlled architecture test, not evidence for real human speakers. Real
   external validity requires LibriTTS-R/VCTK + teacher adaptation; a compact
   encoder trained on VoxCeleb is not shippable (licence/consent).
4. **Reference leakage**: a reference encoder might copy content, noise or
   channel instead of identity. Enrolment evaluation must use different
   sentences and include noisy/short references; compare against content-swap
   controls.
5. **Design collapse**: with few speakers, a description encoder may memorise
   voices or collapse to the mean. Evaluate unseen descriptions, paraphrase
   consistency, diversity clusters and seed reproducibility.
6. **Emotion/event entanglement**: emotion changes pitch/energy/timbre, so a
   naive direction vector can alter identity. Use paired same-speaker data,
   identity-preserving losses and reference-length/emotion breakdowns.
7. **Quantisation sensitivity**: encoder embeddings are low-dimensional and
   sensitive to quantization; keep embeddings fp16 (or int8 with validation) and
   regenerate DFT bases as upstream.
8. **Teacher provenance/licence**: the pilot uses Kokoro (Apache-2.0) and
   WikiText-derived prompts (research-only); expressive/event teachers like
   Breeze/OmniVoice/F5/IndexTTS2 are non-commercial. Keep research and
   redistributable trees separate.

---

## 11. Mermaid overview

```mermaid
flowchart TD
  R[Reference audio 3-10s] --> E[Compact speaker encoder 0.58M]
  E --> Z[Speaker latent z + prosody stats]
  D[Voice description] --> T[Description encoder 0.64M]
  T --> S[Sample z with seed]
  S --> Z
  Z --> AT[Text adapter -> s_text 32d]
  Z --> AD[Decoder adapter -> s_dec 16d]
  AT --> TS[Paradee text side 4.23M: dur, F0, E, features]
  AD --> DEC[Paradee decoder 3.65M: AdaIN + source-filter head]
  TS --> DEC
  DEC --> A[24 kHz speech]
  DIR[Direction / emotion / tags] --> R1[Residual conditioning]
  R1 -.-> TS
  R1 -.-> DEC
```

---

## 12. Reproduction pointers

- Upstream source: `vendor/paradee/` (v1.3 release), `assets/paradee_v13/`.
- Inspection: `modal_app.py --stage inspect` via Modal `--stage inspect`.
- Style/identity probe: `scripts/probe_style.py` → `results/probe_style_report.json`.
- Oracle capacity + adapter probe: `scripts/probe_oracle.py`.
- Corpus: `scripts/gen_corpus.py`; features: `scripts/precompute_features.py`.
- Trainers: `scripts/train_continuous_text.py`, `scripts/train_continuous_vhead.py`.
- Module code: `src/paradee_voice/models.py`, `src/paradee_voice/data.py`.
- Experiment narrative: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md); feature matrix:
  [ABLATION_RESULTS.md](ABLATION_RESULTS.md).

---

## 14. Phase-2 revision (2026-12-15)

The Phase-2 experiments ([PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md))
change the recommended next architecture steps:

1. **Do not widen the native style interface first.** A per-block style bank
   (10 text slots ×32 + 5 decoder slots ×16 = 400 style dims, 223k/161k adapter
   params, exact Phase-1 parity at init) overfit the 20 training speakers: dev
   text loss 1.88 vs 1.54 and dev mel 1.32 vs 1.21. The implementation is kept
   (`MultiStyleAdapter`, `text_forward_with_bank`, `decode_with_bank`) for a
   ≥100-speaker re-test, but it is not in the current bundle.
2. **Speaker-consistency supervision belongs in the decoder objective.** A
   frozen ECAPA cosine loss on generated 1.6 s segments vs mean reference
   embedding (weight 0.2, every 4 steps) improved synthetic test target-vs-ref
   from .443 to .495 per clip and independent-harness ECAPA same .326→.369,
   WavLM .833→.842, with UTMOS/WER unchanged. Keep an **independent** held-out
   encoder (WavLM/CAM++) as a gate; never ship ECAPA/VoxCeleb models.
3. **The real-speaker domain gap dominates.** On 6 LibriTTS-R speakers the
   compact ONNX prototype had ECAPA normalized identity .076 (synthetic control
   .235), and the Phase-2 speaker-loss bundle did not improve it (.073) despite
   synthetic gains. The next architecture priority is real-speaker training /
   adaptation (or a real-speaker conditioning prior), evaluated on real unseen
   speakers with gender-matched anchors, not further synthetic-only tuning.
4. **Intelligibility/naturalness are not the bottleneck.** WER 0.95–1.07% and
   UTMOS22 4.37–4.39 are already at/above real anchors; speaker fidelity is the
   missing capability. Keep the source-filter core and 8.8 MB int8 budget;
   spend new capacity on identity representation and real data.

---

## 15. Phase-3 revision (2026-12-16)

The real-speaker diagnosis ([PHASE3_EXPERIMENTS.md](PHASE3_EXPERIMENTS.md),
[PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md)) further constrains the design:

1. **Real-audio training is now the primary gate.** The compact encoder is not
   the main cause (teacher ECAPA features give .184 vs .199); real reference
   features are 16–17 ECAPA std out of distribution. Oracle style optimisation
   shows the frozen core can reach .31–.62 on real speakers (.27 on the user's
   voice), so capacity exists but is not accessible from reference features.
   A residual mapper over 17 real speakers overfit; retrieval/feature fixes did
   not close it.
2. **Do not ship VoxCeleb encoders or per-speaker optimisation.** The only
   permitted real-world gains must come from real-speaker training data or a
   real-domain reference encoder/mapper learned across many speakers.
3. **Keep the user's own voice as a private held-out test.** Current bundles do
   not clone it; any future real-audio-trained model must be checked on this
   recording (with consent) and on gender-matched real anchors, not on
   synthetic Kokoro metrics.
4. **Next architecture work:** real-audio teacher/target extraction (alignment,
   F0/energy/content targets), real-speaker decoder/text fine-tuning, and a
   speaker encoder trained on real speech. The 32+16-d style space ceiling
   (.469 real oracle, anchors .676) may still require wider/multi-vector
   conditioning once real training data is available.

---

## 16. Phase-4 revision (2026-12-16)

The real-audio training attempt ([PHASE4_EXPERIMENTS.md](PHASE4_EXPERIMENTS.md))
does **not** justify changing the architecture yet; it changes the data and
training plan:

1. **Do not ship or deploy Phase-4 checkpoints.** Fine-tuning the source-filter
   decoder on ~20 min from 15 real speakers destroyed intelligibility (WER
   46–153%, UTMOS22 1.2–1.6) even when ECAPA identity rose; text-only
   adaptation degraded WER to 11.7–14.9% with no identity gain. Phase-2
   `models/continuous_spk` remains the best usable model.
2. **Data and alignment are now the critical path.** A usable real-audio
   pipeline needs hours of real speech and hundreds of speakers, phoneme-level
   forced alignment (MFA/CTC), better F0/energy targets, and likely a larger
   decoder or a real-cloning teacher. Word-level Whisper timestamps + per-word
   uniform allocation are too coarse; text-side N error stays high (loss 3.7–4.2)
   and F0 RMSE 67–86 Hz on held-out real speakers.
3. **Train/inference consistency is mandatory.** Decoder training must see the
   same text-side conditioning that inference will produce, or text and decoder
   must be trained jointly; teacher-forced real F0/N/asr and student-conditioned
   variants both failed when mismatch remained.
4. **Gates:** every future real adaptation must be checked with WER, UTMOS,
   real anchors and the user's consented voice in the same run. ECAPA alone can
   improve while audio becomes unintelligible.

---

## 17. Phase-5 revision (2026-12-16)

The LCV scale test ([PHASE5_LCV.md](PHASE5_LCV.md)) used 449 reader-disjoint
real speakers / 2.32 h and still failed: every real-audio decoder variant
collapsed intelligibility (WER 100–102%, UTMOS22 1.27–1.31), while text-only
adaptation moved real identity slightly (LCV ECAPA normalized .015→.035;
cross-dataset .002→.059) at a heavy quality cost (WER 5.86%, UTMOS22 3.465).
Frozen-core adapters did not preserve quality. This rules out a simple
data-volume story: the bottleneck is the real-audio conditioning/alignment/
decoder path and the 32+16-d style interface, not training-speaker count.
The Phase-2 architecture remains the best usable model; the next credible
architecture change is exact forced alignment + a real-speech-capable decoder
or permitted real-cloning teacher, not further fine-tuning of the current
source-filter decoder.

---

## 18. Phase-6 architecture verdict (2026-12-16)

A working real-speaker cloning path was found outside our 8M ONNX architecture:
Kyutai Pocket TTS small models (larger-baseline/7m/2m; in-context reference audio prompt +
continuous-latent flow matching + Mimi codec) clone real speakers on our
harness (LCV ECAPA normalized .570/.531/.377; real macro .852/.821/.665; user
.510/.415/.154; larger-baseline + 15 s ref ≈.563) at WER ~4–6% and UTMOS22 ~4.0–4.3.
Our architecture's 32+16-d style interface + source-filter decoder + teacher-
forced F0/N/asr is the binding constraint; further mapper/real fine-tuning of it
is not the path. Next architectural options: (i) adopt/package Pocket TTS small
(7m/larger-baseline, or quantized 2m) as the cloning backend; (ii) port the in-context
flow-matching recipe to an 8–12M ONNX runtime and train on LibriTTS-R/HiFiTTS-2;
(iii) distill larger Pocket baseline (historical)/7m into our runtime. See
[PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md).

---

## 19. Phase-7 own fine-tune (2026-12-16)

We fine-tuned the official Pocket TTS 7m (in-context flow matching + Mimi) on
628 LCV train voices / 2.32 h for 1000 steps and selected step 250. Our own
checkpoint clones real speakers at near-official 7m quality (LCV ECAPA .451 /
normalized .521; real .520/.768; user .277/.406) but does not beat official 7m;
the 8M ONNX architecture remains non-cloning. Checkpoint private/experimental;
next: larger fine-tune on HiFiTTS-2/LibriTTS-R or from-scratch/distillation to
an 8–12M ONNX runtime. See [PHASE7_OWN_FINETUNE.md](PHASE7_OWN_FINETUNE.md).
