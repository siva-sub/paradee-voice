# Compact/on-device TTS and speaker encoders: what an ~8–12M Paradee-derived system can borrow

**Research note for the Paradee Voice project — 2026-12-15**
Scope: source-level review of compact/on-device TTS, compact acoustic-latent generation and speaker encoders, for an ~8–12M Paradee derivative that must do **genuine offline zero-shot cloning** and **offline natural-language voice design**.

Method: repos shallow-cloned/read under `paradee_voice/vendor/research/compact/`; HF configs, cards, safetensors headers and targeted tensor bytes fetched; papers read. **Verified** = read in code/header; **card/paper** = author claim; **unverified/unknown** otherwise. No training, large-weight download, or CPU latency measured (no PyTorch here). Companion notes: [`KOKORO_CLONING_ECOSYSTEM.md`](KOKORO_CLONING_ECOSYSTEM.md), [`EXPRESSIVE_VOICE_DESIGN_TTS.md`](EXPRESSIVE_VOICE_DESIGN_TTS.md), [`PRIOR_PROJECT_LESSONS.md`](PRIOR_PROJECT_LESSONS.md).

## 0. Direct answers (1–6)

1. **Pocket TTS** is a CALM-style continuous-audio LM (not discrete Mimi tokens): Mimi-architecture VAE with quantiser bypassed (**32-d latent per 80 ms frame, 12.5 Hz**, 24 kHz), transformer backbone (released 6×1024, 75.5M), 4000-token text LUT, **one-step flow-matching MLP head** (9.76M; 0.84M in 7M/larger baseline, **0.10M in 1.9M**) and 10.3M decoder. **Voice prompt = audio → codec encoder (9.75M, once) → [T,32] latents → projection → in-context prefix**; no speaker encoder. **Offline voice creation is real**: `export-voice` runs encode+prefill locally and saves the **KV cache** (not an embedding); cached voices synthesise offline. SIM 0.923/0.918/0.914/0.910 for ~100M/18.2M/6.9M/1.9M; 1.9M runs 25× RT on one CPU thread. **No text-description design.** Code MIT; weights CC-BY-4.0; cloning checkpoint gated.
2. **Phonon** is a distilled Pocket-TTS successor: 6-layer 512-d backbone + 6-layer **LSD one-step head** on 12.5 Hz/32-d latents + 10.3M decoder; 30.8M flow-LM + 10.3M decoder = 41.1M (102.8 MB checkpoint; q8 64.5 MB; “31M excluding tokenizer”). Voices are **precomputed 25 Hz/512-d latents** (5 s = 256 KB/voice); **the speaker encoder is configured but absent**, so cloning/design are Gradium Studio/API services. Open Phonon = **local synthesis with precomputed voices**, not offline creation. 26× RT, 5–6 ms TTFB on one M5 core; 2.3×/68 ms on RPi 5; independent M1 Max 14–16×, 21–25 ms warm. 31M Apache-2.0; 40M CC-BY-NC-4.0.
3. **Speaker representation**: the verification knee is **64-d** (Vox1-O EER 0.98% vs 0.81% at 128-d, 0.80% at 256-d); 32-d borderline (1.33%), 16-d too small (2.58%). **ReDimNet-B0 1.0M / 0.43 GMACs / 1.16% EER (1.07% AS-Norm)**; ECAPA512 6.2M 0.78–1.07%; CAM++ 7.2M 0.65–0.73%. For 8–12M: **64–128-d embedding + explicit prosody stats** (ProPS: global ECAPA carries gender 99%, accent 93%, pitch/pace/tone 22–37%). Enrol on **≥3 s, ideally 5–10 s** (EER 2.39%@3 s → 5.24%@2 s → 18.44%@1 s); KD adds only ~2–9% relative EER.
4. **Latent generation**: the compact recipe is **continuous 12.5–25 Hz latents + one-step head + learned decoder**, not discrete tokens. Plausible **<0.5M extension**: a **0.2–0.5M one-step MLP head** predicting a 16–32-d residual/expressive latent at 12.5–25 Hz (MSE/pointwise first; drifting stable near 0.84M) feeding existing source-filter controls, or near-zero-param style vectors + explicit F0/energy/tilt controls.
5. **Compact systems** (§5): only Pocket (1.9–100M) and Phonon (31M) pair modern quality with open voice prompts; Kitten TTS 2 Pico/Nano (7.2/17.4M, 4–8.8 MB int4, 24 kHz, Apache-2.0) are the smallest credible fixed-voice TTS; Kokoro (82M) and Supertonic 3 (99M, 44.1 kHz, OpenRAIL-M) are fixed-voice; Qwen3-TTS, Maya 2 Native, Kani, NeuTTS, OuteTTS, VoxCPM, CSM-1B clone at 0.5–2.5B; Parler-TTS designs from text but does not clone. **No open system ≤100M does both offline cloning and offline NL design.** Tamil: only Maya 2 Native (2.5B); a community Pocket-TTS model lists it.
6. **For Paradee** (§6): recommend **A — encoder-conditioned source-filter**: keep the 7.88M core, add a 0.5–1.0M ReDimNet-B0-class encoder (128-d), widen style tables from 32+16 to ~64+32/64+64, condition prosody and source-filter gains on embedding + explicit stats, plus a 0.5–1.5M NL→voice front-end (~9–11M total, synthesis cost unchanged). **B** (Pocket-style in-context latents) is the fidelity bet; **C** (design-first controls + self-cloning) layers on A.

---

## 1. Pocket TTS (Kyutai) — source-level review

### 1.1 Architecture and parameters (verified)

`pocket_tts/models/{tts_model,flow_lm,mimi}.py`, `modules/mlp.py`, `config/english*.yaml`: Mimi-architecture codec (SEANet + 2-layer transformer) with `DummyQuantizer` replacing RVQ; `inner_dim` 32, `outer_dim` 512, **12.5 Hz/80 ms**, 24 kHz mono. `encode_to_latent()` returns unquantised latents; only the decoder (plus the 9.75M encoder for voice creation) runs in production. Text is a SentencePiece/BPE lookup table (4000 bins, 1024-d), no G2P. A causal streaming transformer (6×1024 released; 8 layers in 2026-10 small models) emits **z_t** per frame. The sampler head is a `SimpleMLPAdaLN` (6×512 released, 4×64 in 1.9M) mapping z_t + noise → 32-d normalised latent, with `lsd` (2 time conditions, 1-NFE; arXiv 2505.18825), `drifting` (Jacobian-free one-step, NeurIPS 2026), `pointwise` (`x0+head(x0)`), or 16-step `ot`; default 1 step, EOS head + `bos_emb`, AR loop at 12.5 Hz. This is the **CALM** design (arXiv 2509.06926): continuous VAE latents, WavLM semantic distillation over the whole latent, causal transformer, MLP sampler. The blog states an **RQ-transformer became the shrink bottleneck** in their prior token TTS.

| Component | Released | 18.2M | 6.9M | 1.9M |
|---|---:|---:|---:|---:|
| Transformer backbone | 75.52M | 12.60M | 3.10M | 0.63M |
| Text LUT (+proj) | 4.10M | 2.05M | 0.27M | 0.13M |
| Flow head | 9.76M (6×512) | 0.84M (4×192) | 0.84M | **0.10M (4×64)** |
| Codec decoder | 10.29M | 2.61M | 2.61M | 1.04M |
| **Inference total** | **99.74M** | **18.17M** | **6.86M** | **1.92M** |
| Codec encoder (enrol only) | 9.75M | 9.75M | 9.75M | 9.75M |
| **Checkpoint total** | **109.50M** | **27.92M** | **16.61M** | **11.67M** |

Released English is BF16 (219 MB); small models F32 (46.7/66.5/111.7 MB). The Jan blog’s “larger baseline encoder” conflicts with the **9.75M** encoder in headers. The 1.9M file is 46.7 MB because **9.75M of its 11.67M params are the encoder**; its synthesis graph is 1.92M (~7.7 MB fp32).

### 1.2 Voice prompt and what gets cached (verified)

`get_state_for_audio_prompt()` (`tts_model.py` ~L1027): audio → 24 kHz mono → `end_on_pause()` → optional 30 s truncation → **codec encoder → latents [B,T,32] → `F.linear(latents, speaker_proj_weight)` `[d_model,32]`** → prefix `[bos_before_voice, voice_emb]` → transformer prefill. The saved voice state is the **transformer KV cache** + offsets; `_check_model_state` rejects states from another model size — **voice states are model-specific**, and are sequence KV caches despite “embedding” wording. KV size = `layers×2×kv_heads×head_dim×4 B`/frame (fp32): released 6L **49,152 B/frame** → **6.14 MB/10 s** (public `embeddings_v3/alba.safetensors` = 6,145,272 B = 125 frames + metadata); 1.9M **4,096 B → 0.51 MB/10 s**; 6.9M 8,192 B → 1.02 MB; 18.2M 32,768 B → 4.10 MB; 24L 196,608 B → 24.58 MB. Predefined voices are per-model cached states: the public tree ships `languages/english_{2m,7m,larger baseline}_2026-10/embeddings/` whose sizes match the computed caches (2M `alba` 522,632 B ≈ 10 s); custom checkpoints/configs refuse predefined names and need a wav or exported state. Cloning weights are gated (`kyutai/pocket-tts`). The public mirror (`kyutai/pocket-tts-without-voice-cloning`, CC-BY-4.0) has the same architecture and **non-zero `speaker_proj_weight`**, but the package sets `has_voice_cloning=False` and raises on audio paths; whether public weights would clone directly is **unverified**.

| Capability | Status |
|---|---|
| Synthesise a catalog voice | **Offline** (cached state) |
| Create a voice from arbitrary audio | **Offline**, one-time encode+prefill (`export-voice`; gated weights) |
| Reuse a created voice | **Offline**, load safetensors state |
| Create a voice from text description | **Not supported** |
| Port a voice state across models | **No** (shape check) |

### 1.3 Latency, training, data, licence, and the 8–12M data point

- **Latency/CPU:** README ~**200 ms to first chunk**, ~6× RT on M4 (2 cores), streaming; small models on 1 thread: **1.9M 25×, 6.9M 12.6×, 18.2M 9.9×, released 2.8×**. Small-model TTFA unpublished; at 25× RT a frame costs ~3 ms, so cached-state 1.9M should be well under 200 ms (**estimate**). Optional int8 cuts runtime 450→234 MB, ~1.2–1.3× faster, WER delta −0.022±0.032.
- **Training** (verified `training/modules/model.py`): flow loss + EOS loss, text/voice CFG dropout, teacher→student distillation with guidance baked in, head batch multiplier, LSD→drifting; 1.9M uses a **0.10M pointwise/MSE head** (drifting unstable there; 6.9M drifting better, 4.357 vs 4.308 UTMOS). Oct 2026: projecting teacher 1024-d z to **64-d** is the sweet spot (32-d teacher UTMOS 4.12 vs 4.27; 1024-d student fails).
- **Data/licence:** Jan 2026 release used 88k h public English (AMI, Earnings22, GigaSpeech, SPGISpeech, TED-LIUM, VoxPopuli, LibriHeavy, Emilia); open recipe and 2026-10 small models used HiFiTTS-2 2,000 h (11.3M utts), 100k steps×64 utts/stage. Code MIT; weights CC-BY-4.0; cloning checkpoint gated; per-voice licences. Tamil absent officially; community `Thanushttk/pocket-tts-multilingual` lists it.

| Model | Params | WER | UTMOS | SIM | CPU 1-thread |
|---|---:|---:|---:|---:|---:|
| released | ~100M | 0.92% | 4.364 | 0.923 | 2.8× |
| 18.2M | 18.2M | 0.85% | 4.339 | 0.918 | 9.9× |
| 6.9M | 6.9M | 0.90% | 4.356 | 0.914 | 12.6× |
| **1.9M** | 1.9M | **1.72%** | 3.906 | **0.910** | **25×** |
| 1.9M + reward FT | 1.9M | 1.27% | 4.012 | 0.910 | 25× |

(LibriSpeech test-clean, 3 seeds; SIM encoder unspecified.) **A 1.9M synthesis model (11.7M with encoder) already clones with SIM 0.910 and 1.72% WER.** It lacks voice design, Tamil, and explicit duration/F0 control.

---

## 2. Phonon (Gradium)

**Architecture (verified):** 6-layer 512-d backbone (8 heads, head_dim 64, FFN 2048, RoPE, MHA) 18.89M; 6-layer 512-d LSD flow head 9.50M; conditioners+text embed 2.39M (text 4001×512 = 2.05M; `speaker_wavs.output_proj` 512×512 = 0.26M; num_speakers; duration_delta) → **30.79M flow LM**; **10.29M Mimi decoder** in the checkpoint; **41.08M** total. Config: `flow_type=lsd`, `num_flow_steps=1`, temp 0.3, EOS threshold 4.0, 12.5 Hz/32-d, `audio_prompt_min_duration=2.5`, `speaker_mimi` ratios [8,6,5,4] → **25 Hz**, dim 512, 8-layer transformer; training defaults `eos_loss_weight=0.1`, `flow_loss_num_samples=4`, `lsd_distill_probability=0.25`; **data and actual weights undisclosed**.

**What is open:** `default-voice.safetensors` is `speaker_wavs` F32 [1,512,125] (5 s × 25 Hz). `gradium/phonon-voices` holds **160 voices** (all exactly 256,136 B; 41 MB; Apache-2.0), not “~100”. HF `forward()` scatters `audio_prompt_latents` into audio-prompt token positions via `audio_prompt_proj`; the checkpoint key is `speaker_wavs.output_proj` (mapping inferred). **The speaker encoder (`speaker_mimi`) and codec encoder are absent**; cloning (`clone-voice.py`, 10 s speech, API key) and design (Studio) are cloud services; voices are downloaded precomputed. `duration_delta` is exposed as rate control. Thus **open Phonon = local synthesis with precomputed voices**; offline voice creation is impossible.

**Runtime/licence:** `xn-ptts` Rust runtime (MIT OR Apache-2.0): Python/WASM/Core ML/Android QNN/Rust/C/C++/server, GGUF. 31m/40m: MacBook Air M5 1 core **26×/20× RT, TTFB 5/7 ms**; 4 cores 41×/39×; iPhone NE 22×/20×; RPi 5 2.3×/2.2×, 68/88 ms; same core Kokoro 7.3×, 776 ms TTFB. Independent M1 Max: 21–25 ms warm. 31m weights/tokenizer/voices Apache-2.0; 40m CC-BY-NC-4.0 (gated).

**vs Paradee:** Phonon’s 10.3M decoder + 9.5M head + 18.9M backbone gives in-context acoustic/voice fidelity but costs 5× the checkpoint, an 80 ms AR loop and no open voice creation. Paradee’s 3.65M harmonic source-filter head is deterministic, 62× RT, and exposes duration/F0/energy — the right substrate for design, but lacks audio-derived conditioning. Phonon’s 9.5M head is over-provisioned relative to Pocket’s 0.10–0.84M heads.

---

## 3. Speaker representation science

### 3.1 Dimensions, global vs sequence, length, accent, quantisation

- **Dimension:** Park & Kim, *Dimension-Specific Margins and Element-Wise Gradient Scaling for Enhanced Matryoshka Speaker Embedding* (IEEE Access 2025, DOI 10.1109/ACCESS.2025.3550161), single-dimension models (baseline 256-d): **Vox1-O EER 2.58 / 1.33 / 0.98 / 0.81 / 0.80%** and **Vox1-E 2.59 / 1.47 / 1.10 / 0.99 / 0.96%** at 16/32/64/128/256-d (indexed table; IEEE PDF 418; Vox1-H incomplete — verify). **64-d is the knee** (+0.18 pt, ~22% relative EER); 32-d costs ~0.5 pt (+66%); 16-d is 3.2× worse. Recommend **64–128-d**; Matryoshka training exposes 64/128/256-d slices from one encoder.
- **Global vs sequence:** global vectors (x-vector 512, ECAPA 192, ReDimNet 256, TitaNet 192) cost 128–768 B fp16 and power ProPS, Maya 2, Kani, CosyVoice; they lose cadence and entangle channel/emotion. Sequence prompts (Pocket 32-d; Maya ICL+ECAPA; Qwen3 ICL) preserve cadence, emotion, accent, reverb, mic (Pocket blog) but need a codec encoder and 0.5–6 MB cache. Middle ground: **global 64–128-d + 8–16 explicit prosody stats (F0 mean/range/slope, energy, rate, tilt, breath/noise, pause ratio) + optional 4–8 sequence tokens**. ProPS shows embedding space carries gender/accent but not pitch/pace/tone — **timbre/gender/accent live in the embedding; pitch/pace/tone need explicit channels**, which Paradee already predicts.
- **Length:** short-utterance study (arXiv 2609.25007, WavLM+ECAPA baseline): **Vox1-O EER 2.393% @3 s, 5.242% @2 s, 18.437% @1 s**; VAM-ECAPA 3.185/4.175/8.334%. MCU ECAPA (DOI 10.3837/tiis.2026.06.023): 3 s required; training on 1–2 s segments gave EER >30%; original ~1% VoxCeleb numbers use 3–10 s clips. TTS practice: Pocket ~5 s (states 10 s, truncate 30 s), Phonon 2.5 s min/5 s default, Maya 3–10 s, NeuTTS 3–15 s, Qwen3 3 s. **Use 3–10 s, default 5 s; report 1/2/3/5/10 s.**
- **Accent/domain:** ProPS real→generated: gender 99.1→98.4%, accent 93.4→91.6%, age 59.8→65.4%, pitch 37.5→28.2%, pace 37.4→31.6%, tone 21.9→23.8%; Maya 2 warns similarity/accent vary, and OuteTTS/Chatterbox note reference-accent leakage. 3D-Speaker models score 0.65–1.05% Vox1-O but **6.14–8.01% CN-Celeb** and ~6.3–8.9% 3D-Speaker (5–12× gap). **No Tamil EER found**; assume VoxCeleb numbers do not transfer and validate on Tamil pairs.
- **Metrics:** verification EER is cross-utterance; TTS SIM is reference-vs-generated cosine (encoder-specific; Pocket 0.91–0.92 unnamed; Maya ECAPA nearest-centroid 98.1% Tamil closed-set). Use **SpeechBrain ECAPA and CAM++ (Apache-2.0)** + a named WavLM-ECAPA reference if needed (licence caveat); report F0/timbre stats alongside SIM (`PRIOR_PROJECT_LESSONS.md` §4.3).
- **Compute/quantisation:** ECAPA512 1.04G FLOPs/2 s, CAM++ ~1.15G, ResNet34 4.55G; estimated 10 s phone-CPU enrolment B0 ~0.05–0.2 s, ECAPA512 ~0.15–0.5 s (FLOP-based, not measured). WeSpeaker publishes official ONNX; pyannote wraps ResNet34 (CC-BY-4.0, 26.6 MB). MCU ECAPA (128 ch, 1 SE-Res2Block, 4 splits, INT8 TFLite, **330 KB**) reached **EER 10.5% @3 s** vs C=512 original **5.0% @3 s** (25 MB); naive INT8 first gave 30% EER because **ASP+BatchNorm statistics collapsed** — removing BN from ASP fixed it. Keep embeddings fp16; validate quantisation end-to-end.
- **KD:** Triage KD (arXiv 2601.14699; teacher ReDimNet-B5 7.65M/0.564% EER) trained 3.8–6.0M students; logit KD gains ~2–9% relative; embedding MSE/cosine KD often weak/negative. Architecture buys more than KD.

| Encoder | Params | Dim | Vox1-O EER | Licence/ONNX |
|---|---:|---:|---|---|
| **ReDimNet-B0** | **1.0M** | 256 (TRKD) | **1.16% / 1.07% AS-Norm** | paper/code; 0.43 GMACs/2 s |
| ECAPA512 (WeSpeaker) | 6.19M | 192 | 1.069% raw / 0.957 AS-Norm / **0.782 LM+AS-Norm** | Apache-2.0; official ONNX |
| ResNet34 (WeSpeaker/pyannote) | 6.63M | 256 | 0.867% raw / 0.659 LM+AS-Norm+QMF | Apache-2.0 (wrapper CC-BY-4.0); ONNX |
| CAM++ | 7.larger baseline | 512 | 0.73% (0.65 LM); 3D-Speaker 0.65% | Apache-2.0; ModelScope |
| SpeechBrain ECAPA (big) | 20.8M | 192 | 0.80% | Apache-2.0 |
| TitaNet-Large | 23M | 192 | 0.66% | CC-BY-4.0 |
| SpeechBrain x-vector | ~4.2M | 512 | 3.2% | Apache-2.0 |
| WavLM Base+/Large + ECAPA | 94M/317M | 256 | 0.84% / 0.617% (0.383% LMFT+QMF) | upstream licence to verify |
| UniSpeech-SAT Large | 316M | 256 | 0.771% fixed / 0.564% unfixed | verify |
| MCU ECAPA (INT8) | ~0.3M | 192 | 10.5% @3 s | TFLite |

**Recommendation:** a ReDimNet-B0-class 1.0M encoder, 128-d output (64-d Matryoshka slice), 16 kHz/80-mel, 3–10 s input; 0.5M distilled variant only if needed. Keep CAM++/ECAPA512 as **evaluation** teachers.

**Training recipe:** (1) data = VoxCeleb2 + VoxBlink2/3D-Speaker + **Tamil/Indic multi-speaker** (our corpus, Common Voice Ta, IndicTTS if licences allow), speed/noise/RIR/codec augmentation; (2) student 1.0M ReDimNet-B0, 128-d Matryoshka, AAM-Softmax + logit KD from WavLM-Large+ECAPA/CAM++/ReDimNet-B5; (3) auxiliary attribute heads (gender/age/accent/pitch/pace/tone); (4) TTS-side: freeze encoder; train projection/style/decoder conditioning on (reference audio, text) pairs with speaker-consistency loss (frozen verifier embedding of generated audio vs reference) + teacher KD + GAN/spectral losses; hold out **speakers**; evaluate SIM/F0/WER/listening; (5) cache 128-d fp16 (256 B) + 8–16 stats ≈1–2 KB with version hash.

---

## 4. Compact acoustic latent generation

| Family | Examples (rate) | Trade-off | Evidence <12M |
|---|---|---|---|
| **Continuous VAE latents + AR transformer + one-step head** | Pocket 12.5 Hz/32-d; Phonon 12.5 Hz/32-d; CALM; VoxCPM; MegaTTS3 | No discrete bottleneck; 400 floats/s; needs learned decoder/VAE; AR loop | **Pocket 1.9M–100M; Phonon 31M** |
| **Discrete RVQ/FSQ/single-codebook** | Mimi 12.5 Hz 8×2048 1.1 kbps; Qwen3-TTS 12.5 Hz 16 quantizers; Kitten 2 S3; Kani FSQ; NeuCodec; Breeze 16 cb | Mature; many streams; **RQ-transformer becomes shrink bottleneck** (Pocket switched); semantic trade-off | Kitten 2 tiny 7/17M fixed-voice; no 8–12M clone on discrete tokens |
| **Low-rate continuous speaker/style latents** | Phonon 25 Hz/512-d; Pocket 12.5 Hz/32-d | Compact voice prompt; captures accent/prosody/channel; needs encoder; sequence cache | Pocket 1.9M + 9.75M encoder = 11.7M offline stack |

- **One-step objectives:** LSD (arXiv 2505.18825) self-distilled flow maps, 2 time conditions, 1–few steps, Jacobian-vector cost. Drifting (NeurIPS 2026; Sep 2026 blog) is Jacobian-free: one positive + 32 negatives/frame, learned kernel temperature → ~0.055–0.057, per-frame distance normalisation, 128 rows; matches LSD at 1 NFE. Pointwise (`x0+head(x0)`) is simpler and used with MSE at 0.10M; `ot` = 16 steps.
- **Head scales:** Pocket 0.10M (4×64) at 1.9M, 0.84M (4×192) at 6.9M/larger baseline, 9.76M (6×512) at 100M; Phonon 9.50M at 31M. **0.1–0.5M heads are viable if z is small**; drifting pays off near 0.84M. Oct 2026: 1024-d teacher z projected to **64-d** is the sweet spot (32-d teacher UTMOS 4.12 vs 4.27; 1024-d student fails) — put a **64-d bottleneck** between context and expressive head. CALM distils WavLM into the whole latent; a tiny latent extension needs an SSL cosine loss.
- **Plausible <0.5M extension for Paradee (ranked):** (1) **0.2–0.5M one-step residual head at 12.5–25 Hz**: 2–3 blocks × 128–192-d adaLN MLP predicts a 16–32-d residual latent per 80–40 ms from a 64-d z; upsample to 80 fps and project to decoder FiLM, harmonic/noise/pulse gains, and small F0/energy residuals; train MSE/pointwise first, drifting only ≥0.5M; keep deterministic F0/N. (2) **0.1–0.5M style/attribute mapper** → existing/widened style vectors + explicit F0/rate/tilt/breathness controls (design workhorse). (3) **0.5–1.0M tiny continuous codec** (distil Mimi/Pocket encoder → 0.6–1M, 16–32-d at 12.5 Hz) + in-context conditioning (research; B). (4) Discrete tokens/full AR latent backbone: not recommended.

---

## 5. Compact systems: concrete comparison

“Offline VC” = arbitrary reference audio can become a usable voice **offline** with released weights; TTFA = time to first audio (published/claimed; n.p. = not published). Frame = acoustic frame rate; tok = tokenizer rate.

| System | Params / size | SR / frame | Cloning | Voice design | Offline VC | Licence / runtime / TTFA |
|---|---|---|---|---|---|---|
| **Pocket TTS released** | 99.7M infer/109.5M total; 8.5 MB int8 ONNX, 219 MB BF16 | 24 kHz/12.5 Hz | audio→codec→32-d latents in-context; KV cache | none | **Yes** (gated ckpt) | MIT code, CC-BY-4.0 weights, gated ckpt; CPU ~200 ms, 6× RT |
| **Pocket 18.2/6.9/1.9M** | 18.2/6.9/1.9M + 9.75M encoder; 46.7–111.7 MB F32 | 24 kHz/12.5 Hz | same; 0.5–4.1 MB states/10 s | none | Yes (gated) | CC-BY-4.0; 9.9×/12.6×/25× RT; TTFA n.p. |
| **Phonon 31m/40m** | 30.8M flow LM; 41.1M ckpt; 64.5 MB q8, 55.1 MB q4k (40m 74.6 MB q8, gated) | 24 kHz/12.5 Hz | precomputed 25 Hz/512-d latents; encoder absent | cloud Studio | **No** | 31m Apache-2.0, 40m CC-BY-NC-4.0; 26×/20× RT 1 core, 5/7 ms TTFB; RPi 2.3× |
| **Kitten TTS 2 Pico/Nano/Mini/Ternary** | 7.2/17.4/82M/1.7B; 4–8.8 MB int4 or 8–17 MB int8 per lang (Pico/Nano); 47.5–82.7 MB (Mini); 492–954 MB (Ternary) | 24 kHz/n.p. | Ternary: 5–30 s ref + transcript; others none | Ternary: expression tags | Ternary: yes; others no | Apache-2.0 / Stellon Community; ONNX CPU streaming; 8/16/20+ langs |
| **Kokoro-82M** | 82M; 325 MB fp32 | 24 kHz | none (54 voices; 256-float voicepack) | none | No | Apache-2.0; CPU ~7×, 776 ms TTFB |
| **Supertonic 3** | 99M; ~400 MB ONNX | **44.1 kHz** | none in open weights | cloud Voice Builder; expression tags | **No** | OpenRAIL-M; ONNX CPU/WebGPU, RTF 0.012–0.015; 31 langs |
| **Qwen3-TTS 0.6B/1.7B** | 0.6/1.7B + 0.68 GB tokenizer; 1.8–3.8 GB | 24 kHz/12.5 Hz tok | 3 s ref + transcript (ICL or x-vector) | **Yes**: 1.7B VoiceDesign; CustomVoice | Yes (local, GPU) | Apache-2.0; GPU ≥4 GB; 97 ms streaming; 10 langs |
| **Maya 2 Native** | 2.5B; ~5.0 GB BF16 | 24 kHz/80 ms | ICL + ECAPA; 3–10 s ref + transcript; 20 voices | none | Yes (local, GPU) | Apache-2.0 (Qwen3/Mimi CC-BY-4.0/ECAPA components); 224 streams/H100; 12 langs incl. **Tamil** |
| Kani 400M / NeuTTS 0.5B / OuteTTS 0.6B | 400M/0.5B/0.6B; 0.74/1.5/1.2 GB | 22/24/24 kHz | WavLM embedder / NeuCodec tokens in-context (3–15 s) / DAC speaker profile (~5 s) | none | Yes (local; NeuTTS GGUF, others GPU) | Kani LFM 1.0 (verify); NeuTTS Apache-2.0 (gated); OuteTTS Apache-2.0; English-centric |
| CSM-1B / Orpheus-3B | 1B/3B | 24 kHz/Mimi/SNAC | audio prompt/context; zero-shot claimed | Orpheus emotion/event tags | Yes (local, GPU) | Apache-2.0 (CSM gated); ~200 ms streaming |
| Parler-TTS mini v1.1 | ~0.94B; 3.75 GB | 44.1 kHz/DAC 86 Hz | **none** | **Yes**: NL description | N/A | Apache-2.0; GPU/CPU |

Notes: Qwen3-TTS tokenizer downsample is 1920× at 24 kHz = 12.5 Hz (family name “12Hz”); Kani TTS 2 licence is inconsistent between card and metadata; Chatterbox (0.5B, MIT, 23+ languages) and Piper (15.7M, 22.05 kHz, MIT, fixed-voice, 15.4× RT) are further baselines; Parler is the cleanest open NL-design reference (no cloning), Qwen3-TTS-VoiceDesign the strongest Apache-2.0 design teacher; Supertonic repo archived, Voice Builder paid cloud; MOSS-TTSD (gated dialogue) and LFM2-Audio (1.5B speech-to-speech) were not reviewed in depth.

---

## 6. Distillable ideas for Paradee Voice: hypotheses A/B/C

Per `PRIOR_PROJECT_LESSONS.md`: voice = 32+16 floats; rows do not generalise; cloning is new work; design voices needed 2,500+ sentences and still drifted; int8/Tamil G2P are tight. Any hypothesis must beat **table expansion** on **held-out speakers**.

| | Core | Speaker encoder | Style/projection | Voice design | Total |
|---|---|---|---|---|---|
| Current | 7.88M | 0 | 48 floats | 0 | 7.88M |
| **A** embedding-conditioned | 7.88M | 0.5–1.0M | 0.1–0.2M | 0.5–1.5M | **~9.0–10.6M** (+encoder at enrol) |
| **B** Pocket-style | 7.88M adapted | codec encoder 0.6–1.0M (or 9.75M) | 0.2–0.5M | separate | 8.7–10.4M (11.7M if reusing Pocket stack) |
| **C** design-first | A core | A encoder | explicit controls | 1–2M | ~10–12M |

### 6.1 A — “Encoder-conditioned source-filter” (recommended)

Keep Paradee’s text side (ALBERT + prosody predictor + text encoder → durations, F0, energy, 512-d phoneme features) and decoder/source-filter. Replace/augment the voice-indexed style tables with: (i) **1.0M ReDimNet-B0-class encoder** (16 kHz/80-mel, 5 s, 256→128-d, Matryoshka 64/128) → 128-d fp16 (256 B), optional 4 sequence tokens/8–16 stats; (ii) **style projector** (128→64/128) into text-side style and decoder AdaIN/gains; keep the 8 enrolled rows as fallback, widen style dims to ~64+32 or 64+64; (iii) **explicit offline stats** (F0 mean/range, energy, rate, tilt/breathiness, pause ratio) into prosody predictor and source-filter gains. Added ≈1.1–1.2M; only projections sit in the synthesis graph, so 62× RT survives; encoder is one-time enrolment (~0.1–0.5 s estimated).

**Training:** freeze encoder and precompute embeddings; train text side+projector on (text, embedding, teacher duration/F0/energy/features) with conditioning dropout so table rows still work; train decoder/source-filter with embedding-conditioned AdaIN/gains + **speaker-consistency loss** (frozen verifier embedding of generated audio vs reference) + GAN/spectral + teacher KD; self-generated reference augmentation; **hold out speakers**; optional residual head (+0.3M, §4). **Risks:** Tamil domain gap; consistency loss can flatten pitch/accent (measure F0); keep table path; export encoder separately or exclude from int8; listening tests mandatory.

### 6.2 C — “Voice design-first” front end (layered on A)

No compact open system does offline NL voice design. Three composable mechanisms:

1. **Explicit attribute control (near-zero params).** Parse description into gender, age band, accent/region, pitch (F0 mean/range), pace, energy, breathiness, tilt, optional emotion; map to embedding via a small mapper (or attribute-conditioned GMM as in ProPS) **and** directly bias Paradee’s F0/rate/energy/tilt/breath controls. More controllable than latent-codec systems because Paradee exposes F0/duration; label from our corpus + synthetic captions.
2. **Small NL→voice mapper.** ProPS recipe: SBERT (`all-MiniLM-L6-v2`, 384-d) → MLP (1024/2048/1024) → GMM (K=16) over 192-d ECAPA, trained on CapSpeech (31k h, 942 profiles, English) + our Tamil/Indian profiles with LLM-generated descriptions. SBERT’s 22.7M is too big for 8–12M: distil a 1–3M text encoder to 384-d, use typed slots + small attribute encoder, or run a quantised MiniLM (~20–25 MB) **outside** the TTS core. Model a distribution for diversity; cache 1–2 KB. Tamil mapper transfer unverified.
3. **Design-then-clone / self-cloning.** Map description → attributes/embedding, synthesise a short reference with explicit controls (or a teacher during research), then encode it through the same encoder/cache as real references; a pure-Paradee “voice sketch” (F0/formant/breath controls) can serve as the reference.

**Evaluation:** gender ≥95%, accent/region ≥85%, pitch/rate verified by F0/rate distributions, transcript pass, diversity, blind listening (≥20 listeners), ProPS-style SVC/SVR probes on the embedding.

### 6.3 B — Pocket-style in-context latents (research bet)

**B1:** reuse Pocket 1.9M + 9.75M encoder as a second cloning head: ~11.7M total, proven SIM 0.910/1.72% WER on English LibriSpeech, but English-only, no Tamil, 25× RT, 0.5 MB cache; needs 100–1,000+ h for Tamil and loses Paradee’s source-filter control. A hedge, not first step. **B2:** add a tiny continuous codec/sequence path: 0.6–1M SEANet encoder (distilled from Mimi/Pocket) → 16–32-d at 12.5 Hz; 0.3–0.5M sequence conditioner; optional 1M decoder. Captures accent/cadence/channel better than a global vector, but is a new representation-learning problem and risks duplicating the decoder. Decide only if A fails held-out similarity/accent transfer; a cheap intermediate is **multi-vector conditioning** (4–8 tokens/8–16 stats).

### 6.4 Decision gates

- A/C must pass held-out SIM ≥0.85–0.90 (named encoder), WER +1–2 pts, Tamil ref + English/Tamil text, accent control, 1 s vs 3 s robustness; B likely but unproven.
- A/C pass offline ≤2 KB cache and ≥30–40× RT; B uses 0.5–6 MB and 25× AR + encoder. Design control (gender/accent/pitch/rate/diversity): via C only. Cost: A = encoder 1–5 GPU-days + fine-tune (Apache encoder + own weights); B = 1000 h+, weeks; C = mapper days + captions (own + Apache teachers; avoid NC).

---

## 7. Unknowns and unverified claims

- **Pocket:** small-model TTFA unpublished; no inference run. 1.9M SIM 0.910 is a vendor/paper claim; cloning weights gated; public mirror’s non-zero speaker projection does not imply usable cloning (package refuses audio paths); SIM encoder unspecified; Jan blog’s “larger baseline encoder” conflicts with headers (9.75M); voice-state provenance version-specific.
- **Phonon:** training data, loss weights and speaker-encoder details undisclosed; `speaker_mimi` config-only; `audio_prompt_proj`↔`speaker_wavs.output_proj` mapping inferred; 160 voices vs “~100” on card; 40m NC/gated; latency vendor/third-party, not measured here.
- **Speaker encoders:** Matryoshka values from indexed snippets (IEEE 418), base architecture/Vox1-H incomplete; ReDimNet default dim to re-check; no Tamil EER; CN-Celeb gap suggests domain shift; latency FLOP-based; quantisation results are MCU verification, not TTS quality; WavLM/UniSpeech-SAT licences unverified.
- **Other systems/voice design:** table entries mostly card/docs claims, not code-verified; n.p. fields unpublished; Kani licence inconsistent; NeuTTS Air gated; OuteTTS 1B NC vs 0.6B Apache; VoxCPM 0.5B 16 kHz; Supertonic archived. ProPS is English/CapSpeech; no Tamil voice-design benchmark; SBERT >20M needs distillation/external text encoder; attribute accuracy ≠ perceptual quality; embedding/emotion/accent interaction untested. Budgets are proposals; synthesis cost after style widening must be re-measured.

## 8. Sources and local artifacts

**Local (`paradee_voice/vendor/research/compact/`):** `pocket-tts/` (v4.0.1, MIT), `phonon/`, `phonon_src/`, `pocket_tts_headers/`, `cards/`, `speaker_cards/`, `web/`, `hf_*_tree.json`. No weights >300 MB downloaded or training.

**Key URLs:** Pocket — github.com/kyutai-labs/pocket-tts; kyutai.org/blog/{2026-01-13-pocket-tts, 2026-09-28-pocket-tts-drifting, 2026-10-20-pocket-tts-small}; arXiv:2509.06926, 2505.18825; huggingface.co/kyutai/{pocket-tts, pocket-tts-without-voice-cloning}. Phonon — huggingface.co/gradium/{phonon-31m-en, phonon-voices}; huggingface.co/docs/transformers/main/model_doc/gradium_phonon_tts; github.com/gradium-ai/xn-ptts; github.com/JulianBeaulieu/voiced/blob/main/docs/decisions/0021-tts-phonon.md. Speaker encoders — github.com/{wenet-e2e/wespeaker, modelscope/3D-Speaker}; huggingface.co/{speechbrain/spkrec-ecapa-voxceleb, nvidia/speakerverification_en_titanet_large, pyannote/wespeaker-voxceleb-resnet34-LM}; ReDimNet ISCA 2024; WavLM arXiv:2110.13900; DOI 10.1109/ACCESS.2025.3550161; arXiv:2607.05276, 2609.25007, 2601.14699; DOI 10.3837/tiis.2026.06.023. Other systems: cards/repos cached under `cards/`, `speaker_cards/`, `web/`; primary repos github.com/KittenML/KittenTTS, huggingface.co/Supertone/supertonic-3, hexgrad/Kokoro-82M, Qwen/Qwen3-TTS-12Hz-{0.6B-Base,1.7B-VoiceDesign}, TechnoBaptist/maya2-native, nineninesix/kani-tts-2-en, neuphonic/neutts-air, OuteAI/OuteTTS-1.0-0.6B, openbmb/VoxCPM-0.5B, sesame/csm-1b, parler-tts/parler-tts-mini-v1.1. Paradee — local `paradee_voice/vendor/paradee` (`paradee/tts.py`, `training/scripts/{student,student_decoder,vhead,export_paradee_v1_2}.py`, `README.md`, paper).
