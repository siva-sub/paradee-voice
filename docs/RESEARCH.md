# Paradee Voice — Research Report (Phase 1)

This report synthesises the literature, source-code and implementation review
carried out for the Paradee Voice project, and connects it to the architecture
and Phase-1 experiments. Detailed evidence, file/line references and licence
verification live in the companion research documents:

- [research/KOKORO_CLONING_ECOSYSTEM.md](research/KOKORO_CLONING_ECOSYSTEM.md)
- [research/COMPACT_TTS_AND_SPEAKER_ENCODERS.md](research/COMPACT_TTS_AND_SPEAKER_ENCODERS.md)
- [research/EXPRESSIVE_VOICE_DESIGN_TTS.md](research/EXPRESSIVE_VOICE_DESIGN_TTS.md)
- [research/DATASETS_TEACHERS_EVAL_LICENSING.md](research/DATASETS_TEACHERS_EVAL_LICENSING.md)
- [research/PRIOR_PROJECT_LESSONS.md](research/PRIOR_PROJECT_LESSONS.md)
- [LICENSING.md](LICENSING.md), [ARCHITECTURE.md](ARCHITECTURE.md),
  [EXPERIMENTAL_ROADMAP.md](EXPERIMENTAL_ROADMAP.md)

## 1. Executive summary

1. **Paradee's bottleneck is conditioning, not rendering.** The source-filter
   head and half-wise distillation already deliver clean 24 kHz speech at 7.88M
   parameters. What is missing is a way to *produce* speaker/prosody/style
   vectors from reference audio or natural language rather than selecting one of
   eight learned table rows. Identity and prosody are split across two small
   vectors (32-d text-side, 16-d decoder-side) inside shared weights.
2. **No reviewed compact system offers both offline zero-shot cloning and
   offline natural-language voice design.** The systems that do (Breeze TTS 2,
   Qwen3-TTS, VoxCPM2, Fish Speech S2, etc.) are 0.6B–3.5B in-context audio
   token models. Compact systems either (a) do local synthesis with precomputed
   voice latents but require an external encoder/API to create them (Phonon,
   most Pocket TTS shipped voices), or (b) do genuine offline voice creation
   with a separate encoder but lack design/direction (Pocket TTS, Inno Kokoro's
   partial timbre encoder).
3. **Free-text design, direction and emotion are learned conditioning problems,
   not front-end parsing problems.** Breeze places instructions in the text
   prompt, uses in-context reference audio tokens and classifier-free guidance;
   Qwen3-TTS/VoxCPM2/CosyVoice train instruction-following; StyleTTS2/PromptTTS2/
   Parler learn description→style mappings; event tags are trained acoustic
   targets. No system exposes a fully disentangled editable timbre latent.
4. **A credible ~9–10M architecture is "continuous style + compact encoder +
   compact description encoder" on top of the 7.88M core.** Use a global speaker
   latent (ECAPA-style during research, distilled to ~0.3–0.6M), two style
   adapters into native text/decoder style spaces, explicit prosody statistics,
   and a small conditional latent generator for design. Add residuals for
   direction/events and only then consider multi-vector or flow-matching
   extensions.
5. **The evidence bar is high because prior projects failed in ways standard
   metrics missed.** Mismatched pseudo-intermediates produced unrecognisable
   audio while DTW/voicing probes looked normal; a wrong teacher re-render
   produced CER 0.93. This project therefore uses matched teacher rows, frozen
   speaker-disjoint splits, provenance assertions, text-matched ASR, calibrated
   speaker similarity, waveform diagnostics and honest negative results.

## 2. Source-code analysis of Paradee and Kokoro

### 2.1 Paradee

Upstream Paradee-8M v1.3 is a half-wise distillation of Kokoro-82M:
- **Text side (4,232,052 params)**: ALBERT-style phoneme encoder (256-d, 6
  layers), predictor (duration LSTM + AdaIN F0/N stacks, style 32-d), text
  encoder (192-d conv + BiLSTM), 2-layer projection to the teacher's 512-d
  phoneme feature space, and an 8×32 learned style table.
- **Decoder side (3,652,734 params)**: AdaIN trunk (style 16-d), `asr_res`,
  weight-normed convs, and SourceFilterHead2 (frame-rate head) which renders 80
  fps trunk features into 24 kHz audio using a 64-harmonic phase-locked sine
  bank plus predicted harmonic gain/phase at 80 mel-spaced points, plain noise,
  pitch-pulsed noise (m=1,2), short-window burst noise and pulse shift.
- **Conditioning**: each voice is one row in each table. Text style conditions
  the predictor (duration/F0/energy); decoder style conditions decoder AdaIN.
  There is no reference encoder, no utterance-level prosody embedding, no
  length-indexed style and no emotion/events input.
- **Length-indexed teacher style**: Kokoro's 256-d voicepacks are indexed by
  phoneme count. Our 28-voice measurement finds timbre largely length-invariant
  (67% between-voice / 33% within-length across 9 lengths from 10–500; rows ≥50
  are tighter) while prosody is mostly length-dependent (14% / 86%). Paradee's
  constant text style therefore drops explicit length conditioning; this is a
  plausible source of short-utterance prosody mismatch and a candidate ablation.
- **Training losses**: text log-duration/F0/N/feature regression; decoder
  log-mel + multi-resolution STFT; fine 64/128-sample STFT; harmonicity and
  modulation statistic losses; MPD/MRD GAN with feature matching. The v1.1
  head was audibly cleaner than v1.0 because phase is correct by construction
  and upper-band pulsing is matched statistically. These must be preserved.
- **Export**: one ONNX graph, int8 weights (per output channel) + fp16 vectors
  + DFT bases generated at load, 8.463 MB int8 / 34.78 MB fp32.

### 2.2 Kokoro cloning and design ecosystem

Source-level findings from
[KOKORO_CLONING_ECOSYSTEM.md](research/KOKORO_CLONING_ECOSYSTEM.md):

| Project | What it actually does | Offline voice creation? | Key limitation |
|---|---|---|---|
| **Inno Kokoro** | 7.43M distilled encoder predicts new 128-d timbre; prosody is NNLS blend of 28 stock voices' predictor rows + ridge delta; style head 256-d but only first 128 used | Yes for timbre, partial prosody | Not a full cloner; SIM-o 0.288 vs GT 0.695; 23.8 MB fp16; prosody mostly stock |
| RayCodes KokoroVoiceCloner | Wrapper around Inno; no licence/metrics; statically broken against Inno 0.4 | via Inno | Not independent |
| KokoClone + Kanade | Stock Kokoro TTS then 120M Kanade voice-conversion model (480 MB, >1 GB total) | Separate VC, not style prediction | Not Paradee-like; no similarity/naturalness benchmarks |
| Kokoro Voice Designer | 28 sliders + presets; analytic projections from 54-voice mean; rows tiled | No free-text model; no reference | Not free-form design |
| `kokoro_hack` | PSO over prosody 128-d to target wav2vec2 emotion centroid + MR-STFT vs baseline; timbre fixed | Offline optimisation (slow, CUDA-only) | Prosody only; per-text; 48×80 PSO, up to 3,840 forwards |
| Inverse-opt paper | Gradient optimisation of Kokoro style; SIME 0.046→0.327, SIMW 0.730→0.855; UTMOS 4.38→3.74; ~14 min/speaker | Offline non-realtime | Naturalness cost; code unavailable |
| AkinVox | LoRA + restored style encoders + WavLM x-vector + mapper + memory + constant 256-d style | Claims offline | No training code or quantitative benchmarks; 202 MB |
| KVoiceWalk | Random walk on style vectors with Resemblyzer score; 0.709→0.917 on one example | Offline, slow | ~4 h GPU / 26 h CPU; no naturalness/WER |

**Lessons:** most "Kokoro cloning" projects either (a) blend/select stock voices,
(b) use a separate voice-conversion model, or (c) run per-speaker optimisation.
Only Inno genuinely predicts new timbre, and even it keeps prosody mostly stock.
Paradee's independently learned 32+16 style vectors are **not interchangeable**
with Kokoro's 256-d length-indexed voicepacks; any mapping must be learned
through the student or from oracle styles.

### 2.3 Compact / on-device TTS and speaker encoders

From [COMPACT_TTS_AND_SPEAKER_ENCODERS.md](research/COMPACT_TTS_AND_SPEAKER_ENCODERS.md):

- **Pocket TTS** is a continuous-latent CALM model, not a discrete-token LM:
  32-d latent at 12.5 Hz, 24 kHz, transformer backbone + one-step flow head +
  codec decoder. Released ~100M; small variants 18.2M, 6.9M, 1.9M (plus a 9.75M
  codec encoder used only for enrolment). Voice prompt = cached KV cache built
  from reference audio through the codec encoder; offline voice creation is real
  (`export-voice`). SIM claims 0.91–0.92; 1.9M ~25× RT. No text-description
  design. (English only; code MIT, weights CC-BY-4.0, cloning gated.)
- **Phonon** (Gradium) is a distilled Pocket-like system: ~31M flow LM + codec
  decoder (41.1M total; 102.8 MB). Voices are precomputed 25 Hz/512-d latents;
  the speaker encoder is configured but absent from released weights. Cloning
  and design are API services. So open Phonon is **local synthesis with
  precomputed voices, not offline voice creation**.
- **Speaker encoders**: verification EER reaches a knee around 64-d (≈0.98%
  Vox1-O vs 0.81% at 128-d, 0.80% at 256-d; 16-d ≈2.58%, 32-d ≈1.33% in a
  Matryoshka study). Global embeddings carry gender/accent well but pitch, pace
  and tone poorly (ProPS), so explicit prosody statistics are needed. Enrolment
  length matters: EER ~2.4% at 3 s, ~5.2% at 2 s, ~18% at 1 s. Compact candidates:
  ReDimNet-B0 (~1.0M, 1.16% EER), ECAPA512 (~6.2M), CAM++ (~7.2M), SpeechBrain
  ECAPA (~20.8M). VoxCeleb/CN-Celeb training data are not shippable for a
  commercial encoder; distil on permissive/consented/synthetic data.
- **No open ≤100M system does both offline cloning and offline NL design.**
  Qwen3-TTS 0.6B/1.7B VoiceDesign is the strongest Apache-2.0 design teacher;
  Maya 2 Native (2.5B) is the only released Tamil-capable system; Parler-TTS
  designs but does not clone; Kitten/Kokoro/Supertonic are fixed-voice.

**Architecture implication:** a continuous global latent + explicit stats,
with the option of a few sequence tokens, is the right first bet. In-context
34-d/12.5-Hz latents are a viable research bet if global conditioning plateaus,
but they add a codec/encoder and an autoregressive or flow decoder, moving away
from Paradee's source-filter efficiency.

### 2.4 Expressive, design and direction systems

From [EXPRESSIVE_VOICE_DESIGN_TTS.md](research/EXPRESSIVE_VOICE_DESIGN_TTS.md):

- **Breeze TTS 2** (~3.48B) is an in-context audio LM: ~1.0B T5Gemma2 text
  encoder + 1.41B Qwen3-style backbone + 434M depth decoder + 171M tokenizer.
  Cloning is reference audio tokens in the prompt (reference transcript
  required); design puts instructions in the text encoder; direction adds
  instruction tokens with a dual-CFG mechanism (reference and instruction
  branches) implemented but not exposed in the default CLI; events are inline
  text tags (`(laugh)`, `(cough)`, `(clears throat)`, `(sigh)`). Streaming is
  ~80 ms/frame. Voice Direction Benchmark: 700 cases, 25 synthetic voices,
  9 axes; Breeze VDS 4.25, SIM 0.67. Voice Design Benchmark: 1,000 prompts;
  role fit 78.02, 708 diversity clusters. Both benchmarks are vendor-authored;
  weights/outputs are research/non-commercial and forbid distilling other models.
- **Other systems**: Qwen3-TTS (in-context or x-vector clone, design model with
  thinking; Apache-2.0), VoxCPM2 (description prefix, Apache-2.0), CosyVoice
  (instruct2, emotion/dialect/speed; Apache-2.0), F5 (in-context, CC-BY-NC),
  StyleTTS2 (style diffusion, no NL interface), YourTTS (speaker embedding +
  consistency loss), PromptTTS2 (prompt encoder + diffusion variation network),
  Parler-TTS (synthetic captions → T5 → DAC LM), FlexiVoice (DPO/GRPO with
  SER/SV rewards; no release), IndexTTS2 (emotion embeddings + GRL; restrictive
  licence), Chatterbox (emotion exaggeration, MIT), Orpheus (8 inline tags,
  Llama-3.2 base/AUP), Fish S2, Spark-TTS, GPT-SoVITS, OpenVoice, VoxCPM,
  Sesame CSM, MegaTTS3.
- **Design mechanisms**: in-context generation; description→style latent with
  diffusion/flow; attribute/CoT tokens; synthetic caption training. Evidence
  for novelty is mostly indirect (role fit, diversity clusters, transcript
  pass); "house-voice collapse" is documented (Qwen3-VD 83 clusters vs Breeze
  708). No system exposes a disentangled editable timbre latent; negation and
  conflicting instructions are under-tested.
- **Direction/emotion**: utterance instructions, inline positional tags,
  audio-referenced style, learned continuous variables. Identity preservation
  approaches: speaker embedding conditioning + consistency loss, in-context
  tokens, GRL/speaker classifier, CFG separation, residual style. Evaluation is
  increasingly SIM + SER/emotion similarity + instruction rubric + human MOS.
- **Events**: plain-text tags in the prompt; training data/event supervision is
  largely undisclosed. NVVSpeech (16 categories) and NVV-SuperBench define
  event type/count/position and quality; breath/whisper are easiest, laugh/cough
  hardest for non-LM models. Paradee's source-filter head already exposes the
  right controls (harmonic/noise/pulsed/burst gains); supervision is the missing
  ingredient.

## 3. Architecture comparison and feasibility

| Capability | Best larger references | Mechanism | Feasible in ~9–10M Paradee-derived? |
|---|---|---|---|
| Zero-shot cloning | Breeze (in-context), Qwen3-TTS, VoxCPM2, CosyVoice, F5, Pocket (latents) | speaker encoder or in-context latents | **Yes for a global/sequence latent**; compact encoder + adapters is the least-risk path. In-context token generation is a bigger rewrite. |
| Voice design | Breeze, Qwen3-VD, VoxCPM2, VoiceSculptor, PromptTTS2, Parler | instruction tokens or description→style sampling | **Partially**: description→48-d native style (or 64-d latent) is plausible; Breeze-level role-play is not credible at 8–12M without extensive data and evaluation. |
| Voice direction | Breeze, Qwen3, CosyVoice, IndexTTS2, FlexiVoice, Chatterbox | instruction conditioning + CFG/GRL/rewards | **Yes at the prosody level** (F0/energy/duration/pause/emphasis) and partially quality; identity-preserving learned emotion needs paired data and losses. |
| Emotion | IndexTTS2, CosyVoice3, Chatterbox, ESD/RAVDESS-trained models | discrete/continuous emotion embeddings, intensity | **Yes with data**; discrete 6–8 classes + scalar intensity is realistic; continuous valence/arousal is harder. |
| Inline tags | Breeze/Orpheus/CosyVoice3 | tags in prompt; event tokens | **Parser + span conditioning** feasible; learned emotion spans need E6; events need E8 data. |
| Paralinguistic events | Orpheus, CosyVoice3, Breeze, NVVSpeech systems | token/event embeddings in acoustic decoder | **Architecturally plausible** (head has noise/burst/pulse controls), not validated; breath/whisper first, laugh/cough last. |
| Multilingual | Kokoro, Qwen3, CosyVoice, Maya | language-specific G2P/front end, shared style space | English first; Tamil/Hokkien port depends on teachers/data and G2P; identity latent can be language-independent. |

**Feasibility judgement.** Zero-shot cloning and prosodic direction are the
most credible near-term wins. Free-text voice design is feasible as a
style-latent generator, but claims must be bounded by data-scale and evaluation;
it is not credible to promise Breeze/Qwen-level role-play from 28 speakers.
Genuine vocal events are feasible only with targeted data and event-level
supervision. A full in-context token model would be a different project.

## 4. Teacher candidates and licensing

| Role | Recommended commercial-safe | Research-only / restricted | Notes |
|---|---|---|---|
| A. Base phonetics/prosody | Kokoro-82M (Apache-2.0), Kokoro-Tamil | F5, Spark, Fish, StyleTTS2 pretrained (restrictions vary) | Kokoro gives matched durations/F0/N/features and 28 English voices; best Phase-1 teacher. |
| B. Speaker identity/verification | SpeechBrain ECAPA (Apache-2.0), CAM++/WeSpeaker (Apache code; VoxCeleb data not shippable) | WavLM-Large ECAPA (WavLM CC BY-SA 3.0; benchmark checkpoint licence unclear) | Use only as training/eval teachers, not shipped; report multiple encoders. |
| C. Zero-shot TTS | Qwen3-TTS-Base (Apache-2.0), CosyVoice3 (Apache), VoxCPM2 (Apache), Chatterbox (MIT) | Breeze (NC), F5 (NC), OmniVoice (NC weights), Fish/Spark (NC), IndexTTS2 (restrictive) | Teacher outputs may be used to train with Apache/MIT teachers; check data provenance. |
| D. Voice design | Qwen3-TTS-VoiceDesign (Apache), VoxCPM2 (Apache), VoiceSculptor-VD (Apache; base licence check), Parler (Apache) | Breeze (best; NC), Spark (NC) | Generate (description→audio) pairs; also synthetic attribute combinations. |
| E. Expressive/events | CosyVoice3, Chatterbox, Orpheus (Apache declared, Llama base/AUP), Qwen3, VoxCPM2 | Breeze, IndexTTS2, OmniVoice, Fish | Orpheus has inline tags but licensing is conditional; NVVSpeech data and event corpora need review. |

Critical licence traps (verified in [LICENSING.md](LICENSING.md)): Breeze weights
and outputs are research/non-commercial and bar distillation into other models
except NC derivatives; OmniVoice/F5/Spark/Fish/IndexTTS2/MERaLiON-Hokkien are
restricted; Common Voice forbids speaker-ID/re-hosting and frames use as
ASR/CALL/heritage; LibriTTS/VCTK consent for cloning is not documented (Rasa
Tamil is the notable exception with written consent for AI voice synthesis);
VoxCeleb/CN-Celeb-trained encoders are not shippable even when weights are
permissive; eSpeak GPL is training-only in Paradee's approach; upstream
WikiText prompts are CC BY-SA/GFDL. Keep research vs redistributable namespaces
separate.

## 5. Dataset candidates

From [DATASETS_TEACHERS_EVAL_LICENSING.md](research/DATASETS_TEACHERS_EVAL_LICENSING.md):

- **Commercial-clean**: Rasa Tamil (CC BY 4.0, 49.67 h, 2 voices, 6 emotions;
  explicit consent), LibriTTS-R (CC BY 4.0, 585 h, 2,456 speakers; cloning
  consent undocumented), VCTK (44 h, 110 speakers), Hi-Fi TTS, MLS, FLEURS
  (eval), Common Voice (CC0 but terms caveats), Emilia-YODAS (provenance
  caveats), CREMA-D (ODbL share-alike).
- **Research/eval-only**: EARS (NC; 7 styles/22 emotions/non-verbal),
  Expresso (NC), RAVDESS, ESD, MEAD, TESS, SAVEE, IEMCAMP, MSP-Podcast,
  VoxCeleb/CN-Celeb, IndicTTS (restrictive), Breeze benchmarks (unlicensed).
- **Tamil/Hokkien**: Tamil has Rasa + IndicVoices + CV ta + FLEURS; Hokkien has
  only limited/noisy CV nan-tw (24 h), non-commercial TAT, and NC-tainted
  MERaLiON/OmniVoice teachers → research preview until clean data/commissioned
  recordings.

Phase-1a uses Kokoro's 28 synthetic English voices for matched-teacher control.
Phase-1b should use 40 consented LibriTTS-R speakers (20F/20M) + dev/test +
external unseen speakers, with matched-teacher or extracted-target supervision
chosen explicitly before running. More speakers matter more than more hours per
speaker; scale speaker count first.

## 6. Evaluation framework

- **Speaker identity**: ECAPA (SpeechBrain) primary; second encoder (CAM++ or
  WeSpeaker) for agreement; anchors for real-real, teacher, student, and
  same/different speaker; calibration (AS-Norm, EER, minDCF) rather than a
  single cosine threshold; reference-length strata 1/2/3/5/10 s; identity across
  sentences and emotions; cross-lingual later.
- **Naturalness**: UTMOSv2/UTMOS22, signal diagnostics (HNR/buzz, periodicity,
  high-frequency energy, flatness, clipping), and human MOS/AB at release.
  UTMOS is English-biased; report teacher-relative deltas.
- **Intelligibility**: Whisper large-v3 (and base for upstream parity);
  language-specific ASR for Tamil/Hokkien (IndicConformer, MERaLiON + LangID);
  text-matched, paired bootstrap, worst-case analysis.
- **Voice design**: role/attribute adherence, transcript pass, diversity
  clusters, seed reproducibility, paraphrase consistency, unseen/negation/
  conflict prompts, human preference. Breeze/CharacterCodex-style protocols are
  references, not redistributable benchmarks.
- **Direction/emotion**: instruction adherence (rubric/human), SER UAR,
  intensity Spearman, ΔSECS, F0/energy/rate changes, WER/UTMOS.
- **Events**: event type/position/count F1 and recall, false positives,
  tagged-transcript CER/WER, human ratings.
- **Efficiency**: actual installed bytes of all components, cold start,
  enrolment latency, TTFA, RTF, peak RAM on fixed hardware; report CPU core and
  thread count. Baseline numbers in [BENCHMARKS.md](BENCHMARKS.md).

Our own style probe ([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)) illustrates why
calibration matters: teacher same-voice cross-sentence ECAPA ≈0.96, different
voices ≈0.23–0.28; Paradee 1.3 English student-vs-teacher 0.89–0.94. These
anchors are more informative than raw uncalibrated cosine.

## 7. Phase-1 findings (summary; details in EXPERIMENT_LOG.md)

1. **Upstream baseline reproduced**: 8.463 MB int8 at 19.9× real time on one
   CPU thread of this host (hardware differs from the M4 Pro 62× claim), fp32
   34.78 MB at 16.2×; cold load 0.29 s; 200 held-out utterances. Full metrics are
   in `BASELINE_EVALUATION.md` and `BENCHMARKS.md`.
2. **Identity is split across halves**: fixing text style and interpolating
   decoder style moves ECAPA identity smoothly while F0/duration stay constant;
   interpolating text style moves F0 from ~209→122 Hz while decoder style is
   fixed. Cross-swaps confirm both pitch/habits (text) and timbre (decoder)
   contribute to perceived identity. Any direction mechanism must anchor both.
3. **Style-space capacity and adapter feasibility** are measured in the oracle
   probe (20 train / 4 dev / 4 test speakers, frozen 1.3 core): see
   [ABLATION_RESULTS.md](ABLATION_RESULTS.md). This determines whether E2
   (adapter-only) is sufficient or E3 (core fine-tuning) is required.
4. **Continuous conditioning pilot** (see experiment log) trains adapters and
   core on the matched 28-voice corpus with ECAPA features, then swaps in the
   compact encoder. The result is an initial, honest zero-shot prototype on
   synthetic speakers, not a claim of real-speaker cloning.

## 8. Risks and open questions

- **Capacity**: 32-d text + 16-d decoder style may be insufficient for 28+
  voices; style-dim ablation and multi-vector conditioning are planned.
- **Adapter generalisation from 20 speakers**: a compact encoder trained on
  synthetic voices may not transfer to real speakers; real external evaluation
  is mandatory before claiming zero-shot cloning.
- **Identity–emotion entanglement**: emotion changes pitch/timbre; without
  paired data and identity losses, direction will drift identity.
- **Design semantics**: 28 speakers and template captions cannot prove
  free-form understanding. Need many speakers/descriptions and held-out
  compositional prompts; LLM judges are biased and benchmarks are unlicensed.
- **Event supervision**: no event capability yet; parser must not fake it.
- **Licensing**: Breeze/OmniVoice/IndexTTS2/F5/Fish/Spark are not usable for
  commercial distillation; VoxCeleb encoders are eval-only; Common Voice terms
  need legal review; Hokkien has no clean commercial teacher/dataset.
- **Real-speaker consent**: cloning real people requires consent and safeguards;
  synthetic Kokoro voices are architecture-test devices only.
- **Efficiency**: adding encoder/design/event modules must be measured in actual
  deployed bytes and latency, not parameter counts.

## 9. Recommended next steps

1. Finish and document the Phase-1a oracle/continuous pilot; decide H1–H3.
2. Distil the compact encoder (E4) and validate end-to-end SECS/latency; export
   the style-conditioned core and encoder; measure actual sizes.
3. Real-speaker external evaluation (Phase-1b) with consented LibriTTS-R/VCTK
   speakers and a clear teacher-alignment choice; do not select on test.
4. Build the description→latent pipeline and evaluate E5 honestly; if design is
   weak, ship attribute presets + design-then-clone first.
5. Build direction/emotion data with a commercial-safe teacher stack, then
   inline spans; events last, with event-level supervision and detection gates.
6. Only if global conditioning or event control plateaus, test multi-vector
   conditioning (B) and a small residual head (C); justify added size with
   measured gains.
