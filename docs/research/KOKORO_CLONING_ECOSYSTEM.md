# Kokoro cloning and voice-design ecosystem — source-level review for Paradee

**Date:** 2026-12-15 · **Author:** `kokoro-cloning` research teammate  
**Scope:** RayCodes KokoroVoiceCloner, remsky Inno Kokoro, KokoClone + Kanade, Kokoro Voice Designer, `kokoro_hack`, Kokoro-82M voicepacks, and 2026 cloning work found by search (AkinVox, KVoiceWalk, gradient inverse optimization, ONNX/WebGPU wrappers).

**Verification.** Shallow clones in `R = paradee_voice/vendor/research/kokoro`: `R/repos/{RayCodes_KokoroVoiceCloner,inno-kokoro,kokoclone,kanade-tokenizer,kokoro_hack,kokoro-src,voice-designer-space}` and `R/newer/{akinvox-repo,kvoicewalk}` (commits: RayCodes `dd5c374`; Inno `099eb04` v0.4.0; KokoClone `dd6bd3a`; Kanade `961f20b`; `kokoro_hack` `d0159c3`; kokoro `dfb907a`; Designer `529f005`; AkinVox `9f791d5`; KVR `3a38c60`). Inno's `R/inno/model.safetensors` (23.8 MB) and **all 54** Kokoro voicepacks (`R/voicepacks`, 28 MB; float32 parsed with NumPy) were inspected; the inverse-optimization paper was extracted (`R/newer/inverse_opt_paper.txt`). AkinVox weights (202 MB) were not downloaded. No model was run and no audio listened to; README claims are checked against code, and discrepancies are listed in §4.

---

## 0. Answers at a glance

| Q | Answer |
|---|---|
| **Q1. Each project: architecture, encoder, mapping, new vs selected voice, distillation, optimisation/API, data, reproducibility, licence, offline** | §2.1–§2.7. **Inno:** distilled 7.43 M encoder → new timbre; prosody = stock-voice NNLS blend + ridge delta. **RayCodes:** wrapper over Inno. **KokoClone:** stock TTS + 120 M Kanade VC; no style vector. **Designer:** 28 sliders from stock mean. **kokoro_hack:** PSO on prosody only. **AkinVox:** LoRA + encoders + mapper + memory → new style; no training code/metrics. |
| **Q2. Voicepacks, length dependence, row `T-3`, interchangeability, Paradee implications** | Row `r` = `r+1` phonemes; `pack[len(ps)-1]` = `ref[T-3]`; `[0:128]` decoder timbre, `[128:256]` duration/F0/N prosody. Timbre nearly length-invariant after ~row 50; prosody length-dependent, rows 0–~30 outliers. Not interchangeable for short texts. Constant 16-d decoder looks defensible; constant 32-d text vector drops explicit length conditioning and may bottleneck (§1.3, §3.2). |
| **Q3. Quantify Inno/KokoClone/Kanade/RayCodes; similarity vs blending vs true zero-shot** | Only Inno and the inverse-opt paper report speaker similarity. Inno: SIM-o 0.288 vs 0.167 stock (normalised 0.32; GT 0.695), UTMOS 4.45, RTF 0.07, 23.8 MB. KokoClone/Kanade/RayCodes/AkinVox report none; KokoClone = audio-domain VC (120 M Kanade, >1 GB). §2.8. |
| **Q4. `kokoro_hack` mechanism/weaknesses** | PSO (48×80, 128 dims, ±2.5, seed 1234) on second 128-d half only; `af_heart` timbre fixed. Objective = cosine to 768-d wav2vec2 emotion centroid + 0.7 MR-STFT vs baseline. ≤3,840 forwards/text; CUDA-only; gradient paths broken; prosody only. Per-text emotion targets offline, not reusable voices. §2.6. |
| **Q5. Voice Designer: free text → style?** | No: text is only synthesised. Style = 28 sliders + preset + accent from exact 54-voice mean via sequential projections (directions from "Pannyflow"); all rows tiled. No LLM/audio/optimisation. §2.5. |
| **Q6. Promising for Paradee; what cannot be inferred** | Lowest-risk: compact encoder regressing 32/16-d (Inno-style), with targets from offline optimisation through frozen Kokoro/Paradee. Higher-cost: per-length conditioning, memory (AkinVox), decoder LoRA. Capacity, short-utterance loss, naturalness/similarity, Tamil transfer and regressability need experiments (§3.4). |

---

## 1. Kokoro's length-indexed style representation (Q2)

### 1.1 One row, two halves, 510 lengths

Kokoro-82M (`hexgrad/Kokoro-82M`, Apache-2.0, 82 M params, 327 MB `kokoro-v1_0.pth`, 54 voices/8 languages) is StyleTTS 2/iSTFTNet with style encoder and diffusion removed. `config.json` sets `"style_dim": 128` per half (`R/repos/kokoro-82m/config.json:17-30`). The voicepack is `[510,1,256]` float32: 522,240 payload bytes, ~523–524 KB `.pt` (verified). `model.py:104-125`: `s = ref_s[:,128:]` conditions predictor (duration, F0/N); `ref_s[:,:128]` conditions the decoder. `KPipeline.infer` selects `pack[len(ps)-1]` (`pipeline.py:233-242`); with pads `[0,*ids,0]`, `T = len(input_ids)` and row = **`T-3`** — same as Paradee's `ref[T-3]` (`gen_teacher.py:16-17`). Row `r` = `r+1` phonemes; max 510 + 2 pads = 512. ONNX `voices-v1.0.bin` = 54×510×256×4 B = 28.2 MB. Blending is row-wise mean (`pipeline.py:161-177`). F0/N from the second half feed the decoder's excitation, so prosody shifts also change perceived voice.

**Index conventions disagree**, relevant when reproducing teacher targets or comparing tools:

| Runtime | Expression | For `L` phonemes | Evidence |
|---|---|---|---|
| torch `KPipeline` / Paradee | `pack[len(ps)-1]` = `T-3` | `L-1` | `pipeline.py:242`; `gen_teacher.py:17`, `train_decoder.py:55` |
| kokoro.js | `input_ids.length-2` = `T-2` | `L` | `kokoro.js:91-98` |
| onnx-community README | `voices[len(tokens)]` | `L` | HF ONNX README |
| KokoClone compat shim | `voice[len(tokens)]` | `L` | `R/repos/kokoclone/core/cloner.py:85` |
| AkinVox mapper | `len(ref_ids)-1` against **learned** table | `L+1` | `R/newer/akinvox-repo/kokoro_cloning/api.py:192` |

ONNX/JS examples are one row above torch; negligible for long text, but rows 0–10 are outliers. AkinVox's table is learned and does not share stock semantics.

### 1.2 What changes with length (measured)

54 packs; variance/rows ≥ 50 use `af_heart`, `bf_isabella`, `hf_alpha`; row-200 uses all 54 (`R/voicepacks/analyze_voicepacks.py`):

| Effect | Timbre `[0:128]` | Prosody `[128:256]` |
|---|---|---|
| Variance across 3 voices × 510 rows: voice / length / interaction | **95.0 / 3.5 / 1.5 %** | **66.3 / 21.1 / 12.6 %** |
| Rows ≥ 50: max pairwise cosine distance within a voice | 0.007–0.038 | 0.11–0.33 |
| `af_heart`: norm row 0 vs row 200; cos(row0,row200) | 2.28 vs 1.59; 0.631 | **7.47 vs 1.56; 0.139** |
| Row-0→200 squared distance attributable to prosody | — | 84–95 % |

Timbre converges fast (`cosT(r,200)` 0.85–0.98 by row 10–20; 0.97–0.995 by row 50); prosody converges later and row 0 is an extrapolation outlier (norm 3.6–7.5 vs ~1.6–2.2). `bf_isabella`/`hf_alpha` row-0 cosines: 0.928/0.559 (timbre), 0.553/0.364 (prosody). At fixed row 200 across 54 voices: pairwise cosine mean 0.368/0.447; nearest-neighbour mean 0.752/0.814; same-language pairs closer (0.480 vs 0.342 timbre). PCA: timbre top-16/top-32 = **80.0/96.4 %**, effective rank 23.6; prosody 85.5/97.7 %, effective rank 19.3.

### 1.3 Are rows interchangeable? Implications for constant vectors

Within a voice, **timbre** rows are effectively interchangeable after ~row 50; **prosody** rows are not, especially below ~50 phonemes, where rows 0–20 are extrapolation regions. Across voices, rows are voice-specific; blending averages identities.

Paradee replaces length-indexed style with **one learned vector per voice per half**: `TextStudent` (`style_dim=32`, `student.py:9-30`), `StudentDecoder`/`VDecoder` (`style_dim=16`, `student_decoder.py:82-100`, `vhead.py:115-129`); ONNX takes `voice` and passes `ts.style[voice]`/`vd.style[voice]` (`export_paradee_v1_2.py:94-100`). The paper replaces style with a constant vector; "in Kokoro, the style vector for a given voice also changes with the length of the utterance, so the student has to learn this dependence on length from the training data" (§4.1). Hence:

1. **16-d decoder vector:** teacher timbre is nearly length-invariant (95/3.5 %), so constant timbre is well supported; risk is capacity (16 linear dims ≈ 80 % of 54-voice timbre variance; effective rank ~24).
2. **32-d text-side vector:** the replaced half is 66 % voice, 21 % length + 13 % interaction; a constant drops explicit length conditioning and relies on text context. Short utterances and lively voices are most exposed.
3. **Teacher rows ≠ Paradee vectors:** 32/16-d live in the student's own space; a reference encoder needs a projection or end-to-end training through the student.

---

## 2. Project reviews (Q1, Q3–Q5)

### 2.1 Master comparison

| Project | Mechanism / reference encoder | New vector vs blend/VC? | Reproducibility / licence / offline |
|---|---|---|---|
| **RayCodes** (2026-09) | ~100-line wrapper; calls Inno `Tuner`, `enroll`, `KPipeline` | Same as Inno | Unpinned; **API-stale**; no licence file; offline after downloads |
| **Inno** (weights v0.2.0; code v0.4.0, 2026-11) | Distilled WeSpeaker ResNet34 **7.43 M** + style/tilt/ridge heads + 28-pack NNLS prosody blend | **Timbre: new vector. Prosody: stock blend + ridge delta** | Pinned inference/tests/ONNX parity; **training code absent**; Apache-2.0 except `enc.*` CC BY-SA 3.0; offline (disable Hub GET) |
| **KokoClone + Kanade** (2026-04) | Kokoro-ONNX stock TTS → **Kanade** VC (120 M; WavLM-base+ + trained 128-d global encoder) | **No Kokoro style vector**; audio-domain VC | Unpinned deps; no benchmark; Apache-2.0; Kanade MIT declared (no LICENSE file); eSpeak GPL dep; offline |
| **Voice Designer** (2026-12) | **No encoder**: 28 sliders + preset + accent; projections from exact 54-voice mean; rows tiled | New 256-d vector by design | Static Space; direction provenance external; Apache-2.0; espeak WASM GPL; browser-offline after 92 MB q8 ONNX |
| **kokoro_hack** (2025-12) | SpeechBrain wav2vec2-IEMOCAP 768-d emotion target; PSO on second 128 dims; timbre fixed `af_heart` | New **prosody** vector per (text, emotion) | CUDA-only; broken gradient paths; older outputs; Apache-2.0; offline |
| **AkinVox v1** (2026-10) | LoRA (199) + two restored StyleEncoders + WavLM x-vector + mapper + `[M,192]` memory | **New 256-d style + memory; constant across target lengths** | Strong inference pinning; **no training code/metrics**; Apache-2.0; offline |
| **KVoiceWalk** (2026-04) | Random walk on full `[510,1,256]`; Resemblyzer + self + feature score | Yes (full tensor) | Stochastic; ~4 h GPU/26 h CPU; Apache-2.0; offline |
| **Inverse opt.** (2026) | Adam on 256-d style through frozen Kokoro; WavLM-Large L3 loss; preset init | Yes (row handling unspecified) | Detailed paper; code repo **404**; CC BY-ND 4.0; offline |

### 2.2 RayCodes KokoroVoiceCloner

`main.py` imports Inno, reads `inputs/reference_voice.wav`, runs `enroll(..., head=True)`, saves the pack and calls `KPipeline(lang_code="a")`. No encoder, loss, data, evaluation or weights; README claims ("6.6M", "under 1 s", "zero-shot") are Inno's or aspirational; **no LICENSE file**. **Static breakage with Inno 0.4.0:** `backend` is a required keyword-only `Tuner` argument (`enroll.py:138`) and `enroll()` returns NumPy unless `return_pt=True` (`:233-236`); RayCodes calls `Tuner()` without either, so an unpinned install should fail (`pipeline.py:167-169`). It predates 0.4.0.

### 2.3 Inno Kokoro / `kokoro-inno-clone-tuner`

**Mapping.** `R/inno/model.safetensors` (23.78 MB fp16): `enc.*` 7.431 M = 6.643 M WeSpeaker ResNet34 (width 32, 256-d, mean/std pooling) + 0.788 M projection `256→1024→512`, output unit 512-d in UniSpeech-SAT-sv space (`encoder.py:1-13,22,41-86`). It is a **distillation student** of `microsoft/unispeech-sat-base-plus-sv` (1−cos on LibriTTS-R crops with synthetic channel damage + archival audio; v0.2 added VoxPopuli/Emilia). The card's "6.6M" is the backbone; true count is 7.43 M (14.86 MB fp16). `heads.style.*` is 512→512→256 (0.394 M), but `enroll()` uses **only `s[:128]`**, broadcast to all 510 rows (`enroll.py:261-266`); the second 128 outputs are discarded. `heads.tilt.weight` adds a standardised spectral-tilt direction (mean −7.8, sd 1.8, `:249-257`). `blend.rows` `[28,510,128]` (1.828 M) are predictor halves of 28 stock **English** voices; `blend.stats` holds F0 mean/spread/syllable rate; pitch gate 4 st; grade penalty. `head.W` `[3,128]` ridge weights fitted on 426 speakers through the frozen predictor for F0 mean/spread/IQR/pause/speech time.

**Enrollment** (`enroll.py:233-267`): embed first 30 s → style/tilt; measure F0 mean/spread/rate; NNLS blend of pitch-gated stock packs (nonnegative, sum-to-one, grade penalty); blend their `[510,128]` predictor rows; add ridge delta on every row; output `concat(broadcast(style[:128]), predictor_half)`. Timbre is real regression; **prosody is stock blending + 3-input linear extrapolation**, not a learned encoder. Limits: English-only; "rhythm is a best-effort match… convex blend… pins to the nearest edge"; some identity traded for quality.

**Training (no code).** Kokoro frozen; LibriTTS-R train-clean-100 (+VoxPopuli-en, Emilia-YODAS EN). v0.1: style head via speaker-embedding cycle loss (10k steps), then pitch/speed augmentation + WavLM layer-stat L1 + log-F0 + tilt (11k), freeze predictor/train decoder half (3k), distil encoder (20k), add archival audio (8k). v0.2: 426-speaker ridge head; add VoxPopuli/Emilia; retrain timbre (3k). Dev: speaker cosine 0.926→0.935 (samples), 0.956→0.959 (dev-clean); DNSMOS 3.50 both.

**Metrics.** LibriSpeech test-clean, F5-TTS cross-sentence split (1127 utterances, 39 speakers): SIM-o 0.288 (nearest stock 0.167; GT 0.695), normalised 0.32 (0.15; 1.0), ECAPA 0.288 (0.215; 0.656), UTMOS 4.45 (4.25; 4.10), RTF 0.07 RTX 4060 Ti (stock 0.06). SIM-o is undefined on the card; the v0.1/v0.2 comparison names WavLM-sv cosine. Enrollment 0.05 s/s CPU (30 s → 1.4 s), 0.1–0.3 s GPU; ONNX encoder 100/410 ms for 8/30 s; card: "about a third of the normalised identity range", "captures about 1/3 of identity", "shallow cloning".

**Offline/licence.** Pinned sha256 downloads, no API. By default `Tuner` fires a background Hub `config.json` GET that "counts usage" (`enroll.py:102-125`); disable with `HF_HUB_OFFLINE=1`/`check_update=False`. Apache-2.0 except `enc.*` CC BY-SA 3.0 (UniSpeech-SAT-sv); data LibriTTS-R CC BY 4.0, VoxPopuli CC0, Emilia CC BY 4.0; permission required; `[praat]` GPLv3 (NumPy default).

### 2.4 KokoClone + Kanade

`cloner.py:21-32` loads `frothywater/kanade-12.5hz` (**120 M**, 479.8 MB fp32) + vocoder. `generate()` (`:202-247`) runs stock Kokoro-ONNX TTS in a language-dependent stock voice (`:129-200`: `af_bella`, `hf_alpha`, `ff_siwis`, `im_nicola`, …), then `chunked_voice_conversion` on generated WAV + reference (`chunked_convert.py:65-185`). `convert()` skips TTS. **No Kokoro style vector or reference→style mapping**; "zero-shot" is true only as audio-domain VC.

- **Spanish bug:** `"es"` maps to `voice="im_nicola"` (Italian) (`cloner.py:147-149`); row off-by-one `voice[len(tokens)]` = `T-2` (`:85`).
- **Footprint:** Kokoro ONNX 92.4 MB + voices 28.2 MB + Kanade 479.8 MB + WavLM-base+ (~400 MB) + Vocos 54.4 MB ≈ **>1 GB**; "lite-weight"/"real-time" have no benchmark; no RTF/UTMOS/similarity numbers. RoPE caps the mel decoder at 1,024 frames; code chunks ≈7.4 s (`_ROPE_SAFETY_MARGIN=0.75`; docs ≈8.9 s), 0.5 s overlap, VRAM-aware (`chunked_convert.py:1-34,58,102-130`).
- **Kanade:** frozen WavLM-base+ (layers 6,9 local; 1,2 global; `config/model/12hz.yaml`) → 6-layer Transformer → downsample ×4 → FSQ 12,800 codes; ConvNeXt + attentive-stats global encoder → **128-d** embedding; mel decoder via AdaLN-Zero; 100 mels/hop 256/24 kHz; Vocos/HiFT (`README.md:34-36`, `module/global_encoder.py:33-75`). Losses (12.5 Hz GAN): mel L1 30, hinge ADV 1, FM 10 (`12hz_gan.yaml:142-166`); pretrain feature L2 30 + mel L1 30 (`12hz_pretrain.yaml:151-157`); 200k steps. VC = source content + reference global embedding (`demo.ipynb`); no speaker loss or VC metrics.
- **Licence:** KokoClone Apache-2.0; Kanade MIT declared but **no LICENSE file**; Kokoro Apache-2.0; WavLM/torchaudio own terms; `misaki[en,ja,zh]` pulls eSpeak NG GPL-3.0 (unmentioned); requirements unpinned (`git+…/kanade-tokenizer`).

Heavy offline target/evaluation baseline only.

### 2.5 Kokoro Voice Designer

Static Space (Apache-2.0), browser-only: kokoro-js + onnxruntime-web + q8 ONNX (92 MB). `voice.js:15-37`: start from `data.centroid`; each slider does `step = target - dot(v,d); v += d*step`; accent adds `a + t*(b-a) - global_centroid`; the 256-vector is tiled into all 510 rows. `app.js:6-26`: 28 sliders (9 character, 12 timbre, 7 emotion). **No LLM, no free-text-to-style, no audio input, no search**: text is only phonemised and synthesised. Stock presets load slider projections; "an approximate starting point, not the stock voice itself" (README).

Data (236 KB): 54 presets, 28 unit-norm directions, 9 accent centroids. `centroid` is **exactly** the mean of all 510 rows of all 54 packs (cos 1.0000); `global_centroid` ≈ mean accent centroid (0.9995). Directions are **not orthogonal**: mean |off-diagonal dot| 0.165, but `emo_happy`/`emo_angry` +0.970, `warmth`/`roughness` −0.964; sequential projections are order-dependent/coupled. "Pannyflow" provenance is external and **unverified**. Offline after q8 cache; phonemizer.js bundles espeak-ng WASM (GPL-3.0). No perceptual validation; labels are linear directions. Design tool, not cloning.

### 2.6 `kokoro_hack` (Q4)

`main.py:43-65` loads `KModelSteered`, SpeechBrain `emotion-recognition-wav2vec2-IEMOCAP`, and `per_emotion_embedding_centroid.pt` (5 keys × 768 float32: amused/anger/disgust/neutral/sleepiness), then runs `find_style_pso`. `neural_steer/model.py:59-92`: `style_tensor` is **128-d**, concatenated as the **second half**; first half is `self.pack[:,:,:128]` = **`af_heart` timbre, fixed**. Baseline = original `af_heart` pack. It optimises **prosody (duration/F0/N) only**; target is an emotion classifier embedding, not speaker identity.

Objective (`model.py:178-251`): PSO over 48 particles × 128 dims, positions [−2.5,2.5], inertia 0.72, c1=c2=1.49, velocity clip 0.5, seed 1234, ≤80 iters, early stop 10, `stft_loss_weight=0.7`; ≤**3,840 Kokoro forwards per text/emotion** plus Wav2Vec2 embedding and MR-STFT. Loss = `cosine_embedding_loss(pred_embedding, target_centroid, ones)` + 0.7 × MR-STFT(styled, baseline). `_align_for_mrstft` truncates to the shorter audio (`:310-319`), so duration changes cause misalignment. CUDA hardcoded (`model.py:38`, `main.py:14`); no timing/naturalness metric.

Weaknesses: current `main.py` uses PSO; gradient paths are deprecated/broken — `find_style_gradient_descent` initialises 768-d from the 768-d centroid but `forward` asserts 128 (`:74-76,115-116`); `optimize_emotion_encoder_text_pack` passes `pack.squeeze(0)` where `(1,256)` is asserted (`:406-421`), matching the notebook error trace; `optimize_emotion_encoder_dataset_style` (128-d, dataset-level) is deprecated/unwired. Centroids lack a build script; EmoVDB not included. `cosine_label_instruct` is `ones(768)` not `ones(1)` (`main.py:145`). The 18 committed WAVs (`output/`) come from older code; similarity labels **−0.43 to 0.99**, STFT 0.57–4.10; not a controlled benchmark. Licence Apache-2.0; external emotion model/dataset terms separate.

**Offline targets?** Per-text 128-d prosody vectors under five emotions: yes (outputs show it ran), but not reusable speaker vectors; the dataset-level route is broken. Not speaker cloning; no timbre change; stochastic; misaligned STFT; small English emotion model.

### 2.7 Newer (2025–2026) work

**AkinVox `kokoro-cloning-v1` (2026-10-29)** — most complete stack. 202 MB weights (`adapter.pt` 69.3 MB, `reference_mapper.pt` 21.5 MB, `reference_encoders.pt` 111.1 MB); base Kokoro v1.0 + WavLM-base-plus-sv fetched separately; training code/data absent; English only; 100k updates.

- Two StyleTTS2 `StyleEncoder`s (≈13.8 M each; 111 MB fp32) map a reference mel (`reference_mel.py`: 80-mel 16 kHz filterbank applied to 24 kHz audio) to 128-d `raw_sdec`/`raw_spred` (`api.py:240-247`, `en_models.py:365-379`); a frozen WavLM x-vector (512-d, 404.5 MB) is added and the three blocks L2-normalised and concatenated to 768-d (`balanced_mapper.py:27-51`).
- `SequenceReferenceMapper` (`reference_sequence.py:11-65`): `base_table[row] + residual(768-d + 34-d length features)` + 384→256 stats residual → **256-d style**; a 2-layer Transformer over conv-downsampled mel (80→192, stride 2×2) with `ReferenceTranscript` cross-attention yields `[M,192]` memory and 384-d stats. Enrollment computes style at row `len(ref_ids)-1` (pads included; learned table); synthesis passes `style[:,:128]`/`style[:,128:]` and injects `mapper.prosody`/`mapper.content` memory attention (`en_predict.py:4-34`). **Style is constant across target lengths**; target tokens attend to memory. No optimisation at inference.
- LoRA: 199 targets (189 rank 64; others 1/3/22/50); roots decoder 130, predictor 54, BERT 7, text encoder 7, BERT encoder 1; off restores stock (`adapters.py:8-53`, config).
- **No quantitative metrics.** `VALIDATION.md` covers integrity/parity/stock restoration; samples are AI-generated (stock `af_heart`, Qwen3-TTS VoiceDesign); weaknesses: expressive delivery, whispering, accents, identity/accent drift. `mrfakename` ONNX export (`enroll.onnx`/`synth.onnx`, WebGPU) takes an external WavLM x-vector; parity <1e-6 style, <5e-6 memory. Licence Apache-2.0; Kokoro Apache-2.0; StyleTTS2 MIT; WavLM MIT; eSpeak GPL via Misaki; no training corpus. Base-table provenance, data/supervision and encoder initialisation are **unknown**.

**KVoiceWalk (2026-04).** Start from mean of best stock voices (or interpolation search), mutate the entire `[510,1,256]` tensor: `noise*std(population)*diversity`, diversity U(0.01,0.15), accept if hybrid score improves (`voice_generator.py:7-49`, `kvoicewalk.py:85-104`). Score (`fitness_scorer.py:23-49`) = harmonic mean of Resemblyzer target similarity (0.48), self-similarity on a second text (0.50), spectral feature similarity (0.02); target similarity <0.98×best rejected early. Example: `af_heart` 0.709 → interpolated 0.780 → 10k steps 0.917–0.93 (score 81.22→92.99); ~4 h RTX 3060 / ~26 h CPU; explicitly "random", unseeded. Optimises both halves; no UTMOS/WER; Resemblyzer-only attempts gave "overfitted garbage". Apache-2.0.

**Gradient inverse optimization (Kim, Hanyang University, preprint v2 May 2026, Zenodo 20023257).** Freeze Kokoro, enable gradients (LSTMs in train mode), optimise only the style vector: Adam lr 2e-4, grad clip 1.0, ReduceLROnPlateau (patience 500), 5 English prompts cycled; early stop when WavLM-Large **layer-3** mean/std distance reaches the same-speaker threshold (0.20 Kokoro; same-speaker range 0.08–0.20); initialise from nearest of 18 English presets by layer-3 distance (male/female regions disconnected; random or cross-gender init fails). 44 English Common Voice speakers (Seed-TTS Eval), 3–15 s, 5 utterances, 4 GB VRAM, ~14 min/speaker RTX 3090; 28/44 converged. Kokoro: SIMW 0.730→0.855 (ceiling 0.924), SIME 0.046→0.327 (ceiling 0.572), SIMR 0.051→0.353 (ceiling 0.602), WER 0.39→0.42 %, UTMOS 4.38→3.74±0.48. Large similarity gain at a naturalness cost; 256-d dimensionality judged limiting. Code link `github.com/kdrkdrkdr/kokoro.embed` returned **404**; row handling unspecified; CC BY-ND 4.0, research/consent-only.

**Other artefacts.** `mrfakename/kokoro-cloning` (PyTorch) and `-webgpu` expose AkinVox in browser; `elizaOS/eliza`'s `extract_voice_embedding.py` (commit 5e59bd9) assumes `KModel.style_encoder` and 256-d output, neither of which exists in `kokoro` 0.9.4 (encoders emit 128-d halves), so it fails as written; a later "mel-fit" claim could not be retrieved (404).

### 2.8 Metrics, training configs and cloning taxonomy (Q3)

| System | Speaker similarity | Naturalness | Cost / latency | Size | Type |
|---|---|---|---|---|---|
| **Inno v0.2** | SIM-o 0.288; normalised 0.32; ECAPA 0.288 (nearest stock 0.167/0.15/0.215) | UTMOS 4.45 (stock 4.25; GT 4.10) | RTF 0.07 RTX 4060 Ti; 0.05 s/s enrollment CPU | 23.8 MB fp16; 31.5 MB ONNX | Shallow/hybrid: regression timbre + stock prosody blend + ridge |
| **KokoClone / Kanade** | **None** | **None** | **None**; two passes; 120 M; chunked | >1 GB | Audio-domain VC; not a style method |
| **AkinVox v1** | **None** (samples only; AI refs) | **None** | **None**; 202+327+404 MB; single pass | 202 MB adapters/encoders; 199 LoRA targets | Full learned stack |
| **KVoiceWalk** | Resemblyzer 0.709→0.917 (one example); self 0.978→0.971 | Not measured | ~4 h RTX 3060; ~26 h CPU | 0.5 MB pack + libs | Pure optimisation on full tensor |
| **Inverse opt.** | SIMW 0.730→0.855; SIME 0.046→0.327; SIMR 0.051→0.353 (44 spk) | UTMOS 4.38→3.74 | ~14 min/speaker RTX 3090; 4 GB | 256-d style + frozen Kokoro/WavLM | Pure optimisation through frozen model |

**Taxonomy.** *Voice similarity*: only Inno and inverse-opt report it, on different data/metrics (not comparable: 39 LibriSpeech vs 44 Common Voice speakers; KVR uses Resemblyzer on one target). *Blending/selection*: linear combination of existing voices (Inno prosody, KokoClone stock TTS voice, Kokoro comma-blends); not cloning. *True zero-shot*: new identity from reference without stock selection: Inno is shallow/timbre-only (~1/3 normalised range); AkinVox is architecturally capable but unpublished; KokoClone is VC without metrics; inverse-opt gives the strongest identity gain at a naturalness cost. No project demonstrates strong identity, naturalness and latency together.

---

## 3. Implications for Paradee (Q6)

### 3.1 Current design

- **Text side** (4.23 M, `TextStudent("s+mlp")`): ALBERT 256/6/4; predictor hidden 192/style **32**/3; text encoder; 2-layer MLP to 512-d teacher `asr`; `style = Parameter(8,32)` (`student.py:9-37`). It conditions duration/F0/N but not `text_encoder`, so phoneme content is voice-independent.
- **Decoder** (3.65 M, `VDecoder(head="v2")`): AdaIN trunk style **16**, `style = Parameter(8,16)` initialised from voice 0 repeated; source-filter head style-independent except via trunk/F0/N (`student_decoder.py:82-100`, `vhead.py:115-129`).
- **Teacher targets:** `gen_teacher.py:17` dumps `ref[T-3]`; decoder training uses `REF[len(ps)-1][0,:128]` (`train_decoder.py:55`); text side uses the second 128 through teacher (`train_text.py:65,108`). Multi-voice 1.2/1.3 training is described in README (12,000 sentences per voice; new rows start from voice 0) but **scripts are not in the repo**.
- **Export:** one ONNX graph, int8 8.5 MB, inputs `input_ids`, `speed`, `voice`; voice selects the 32-d and 16-d rows (`export_paradee_v1_2.py:94-103,120-124`). No reference-audio input.

### 3.2 What row analysis implies

1. **16-d decoder style** is not fighting length-dependent teacher timbre (95/3.5 %); risk is capacity (16 linear dims ≈ 80 % of 54-voice timbre variance, effective rank ~24). First probe: 32–64 dims.
2. **32-d text style** discards a half that is 21 % length + 13 % interaction; short utterances expose this most. Test a length-conditioned basis (510 rows or low-rank function).
3. **Teacher rows are not Paradee vectors**; an encoder needs a projection/adapter or end-to-end training. **Index hygiene:** use `T-3`; ONNX/JS use `T-2`.
4. **8 rows are IDs, not embeddings**; unseen voices need an encoder/optimiser.

### 3.3 Options

| Option | Buys | Evidence | Cost/risk |
|---|---|---|---|
| **A. Reference encoder → 32/16-d** (regression; Inno-style) | Fast single pass, offline, new voices | Inno 7.43 M encoder + 0.39 M head → SIM-o 0.288 / UTMOS 4.45 at 0.05 s/s CPU; ~$20 training | Needs supervision; capacity unknown; prosody path separate; English→Tamil unverified |
| **B. Optimisation-generated styles** (inverse-opt/PSO/KVR) | No paired data; direct identity; creates A's targets | Inverse-opt SIME 0.046→0.327, SIMW 0.730→0.855, UTMOS 4.38→3.74; KVR 0.71→0.92 | Minutes–hours/voice; 32/16 may be too small; naturalness early stop; space mismatch |
| **C. Per-length/multi-vector conditioning** | Restores length prosody; helps short/vivid voices | Teacher prosody 21 % length + 13 % interaction; AkinVox learned 510-row base table; Designer tiles constant | Modest params/latency; data per bucket; scripts absent |
| **D. Reference memory/cross-attention** (AkinVox) | Conditions content/prosody on acoustic tokens | `[M,192]` memory + transcript attention + LoRA | New architecture/training; little room in 8 M; cost; needs transcript; no metrics |
| **E. Decoder/trunk adaptation** (LoRA/FiLM) | Adds acoustic capacity; keeps stock switchable | AkinVox 199 targets (69 MB); Inno trained decoder half; KVR full tensor | Retrain/re-export ONNX; int8; full adapter defeats 8 MB goal; small low-rank may fit |
| **F. Separate VC** (KokoClone/Kanade) | Audio-domain timbre transfer | 120 M, >1 GB; no metrics | Defeats 8 MB/62×; hallucination risk; offline target generator only |

### 3.4 Decisive experiments

1. **Capacity probe first:** current 16/32-d vs 32–64-d decoder, 64–128-d text, and a 510-row (or rank-4 length-basis) table initialised from voice rows. Measure speaker similarity (WavLM-SV, ECAPA, Resemblyzer), UTMOS/NISQA, WER/CER, short vs long splits. Otherwise encoder/adapter experiments are confounded.
2. **Optimise-then-regress:** generate targets by optimising through frozen Kokoro/Paradee with WavLM-L3 / speaker-verification losses and naturalness early stopping; measure the ceiling in Paradee's space and train A. Validate targets on naturalness/WER first.
3. **Encoder training:** compact encoder (2–7 M or distilled WavLM/UniSpeech student) on LibriTTS-R/Emilia/own data with cycle loss through Paradee + F0/prosody stats; test int8/latency. For Tamil, build a small reference set; do not assume English checkpoints transfer.
4. **Length structure:** constant vs per-length basis on short utterances first. **Only then D/E:** justify memory/LoRA by capacity/target results; AkinVox is the best template but has no metrics and is ~25× Paradee's budget.

**Cannot be inferred without experiments:** 16/32-d capacity; short-utterance prosody loss; suitability of teacher long-row statistics; naturalness/similarity trade-off; English→Tamil encoder transfer; regressability of optimisation targets; memory/adapter ROI; int8 impact; Tamil reference-data consent/licensing.

### 3.5 Tamil caveats

Every project above is English-only or English-trained (Inno: LibriTTS-R/VoxPopuli-en/Emilia EN; AkinVox, inverse-opt, KVR, `kokoro_hack`, Designer: English). Kokoro has no Tamil voice; its length/prosody relation is language-specific. A Tamil Paradee build needs Tamil reference data and re-estimation of prosody/length behaviour rather than reuse of English row statistics; speaker-encoder transfer is plausible but unverified.

---

## 4. Discrepancies, unknowns and reproducibility register

- **Inno:** "6.6M" is 7.43 M with projection; style head emits 256, only 128 used; prosody = stock blend + ridge; default background Hub GET; no training code; SIM-o undefined.
- **KokoClone:** "built on Kokoro"/"lite-weight"/"real-time" hides 120 M Kanade and >1 GB; no benchmarks; Spanish→Italian voice; chunk docs 8.9 s vs code 7.4 s; eSpeak GPL unmentioned; Kanade MIT without LICENSE file.
- **`kokoro_hack`:** prosody only; timbre fixed; older outputs; gradient paths broken; centroid provenance absent; CUDA hardcoded; wrong cosine-label length.
- **AkinVox:** strongest architecture; no training code/data/TTC/metrics; synthetic references; base-table provenance unknown; style constant across target lengths; custom row convention.
- **Inverse-opt paper:** code 404; row handling unspecified; metrics not comparable; naturalness drop/non-convergence explicit. **KVR:** one example, metric circularity, stochastic, no naturalness/WER.
- **Designer:** Pannyflow provenance unverified; non-orthogonal axes; no perceptual validation. **eliza:** assumes nonexistent `style_encoder`; "mel-fit" unverified.

---

## 5. Compact numeric fact sheet

```json
{
  "kokoro": {"params": "82M", "voices": 54, "pack": "[510,1,256] f32; 522240 B", "index": "torch T-3; onnx T-2", "halves": "decoder[0:128]/predictor[128:256]"},
  "voicepacks": {"var": "95/3.5/1.5% timbre; 66.3/21.1/12.6% prosody", "af_heart_row0_vs_200": "cosT .631; cosP .139; P norm 7.47 vs 1.56",
                 "ge50": "max cosdist T .007-.038; P .11-.33", "row200": "pair cos .368/.447; NN .752/.814",
                 "pca": "T 80.0/96.4% rank 23.6; P 85.5/97.7% rank 19.3"},
  "inno": {"weights": "23.78 MB fp16; ONNX 31.49 MB", "encoder": "7.431M (6.643+0.788), 14.86 MB fp16; distilled UniSpeech-SAT-sv",
           "style": "0.394M 512-512-256, only [:128]", "prosody": "28 packs [510,128] NNLS + ridge [3,128]",
           "bench": "SIM-o .288 (stock .167, GT .695); norm .32; ECAPA .288; UTMOS 4.45; RTF .07", "enroll": "0.05 s/s CPU", "licence": "Apache-2.0; enc.* CC BY-SA 3.0"},
  "kokoclone": {"pipeline": "stock Kokoro -> Kanade VC", "kanade": "120M, 479.8 MB; 128-d global", "footprint": ">1 GB", "metrics": "none"},
  "designer": {"sliders": 28, "directions": "28 unit, max|dot| .970", "centroid": "exact 54x510 mean", "rows": "constant"},
  "kokoro_hack": {"optimises": "second 128 only; timbre fixed af_heart", "pso": "48x80, dim128, +-2.5, seed1234",
                  "objective": "cos(768-d emotion centroid)+0.7 MR-STFT", "forwards": "<=3840/text", "outputs": "cos -.43..99; STFT .57-4.10"},
  "akinvox": {"weights": "202 MB (69.28+21.50+111.09)", "lora": "199 targets, 189 rank64", "style": "base_table[row]+residual [256], constant",
              "memory": "[M,192]", "updates": 100000, "metrics": "none"},
  "kvoicewalk": {"steps": 10000, "score": "harmonic .48/.50/.02", "runtime": "~4 h RTX3060 / ~26 h CPU", "example": "Resemblyzer .709->.917"},
  "inverse_opt": {"time": "~14 min/speaker RTX3090", "results": "SIMW .730->.855; SIME .046->.327; SIMR .051->.353; UTMOS 4.38->3.74", "code": "404"},
  "paradee": {"params": "7.88M; int8 8.5 MB", "text": "32-d x 8", "decoder": "16-d x 8", "teacher_row": "T-3"}
}
```

---

## 6. Sources

**Kokoro.** [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) · [hexgrad/kokoro](https://github.com/hexgrad/kokoro) · [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX). Local: `R/repos/kokoro-82m/config.json`, `R/repos/kokoro-src/kokoro/{model,pipeline}.py`, `R/voicepacks/`.

**RayCodes.** [47thtechcorner/RayCodes_KokoroVoiceCloner](https://github.com/47thtechcorner/RayCodes_KokoroVoiceCloner) — `R/repos/RayCodes_KokoroVoiceCloner/main.py`.

**Inno.** [remsky/inno-kokoro](https://github.com/remsky/inno-kokoro) · [remsky/kokoro-inno-clone-tuner](https://huggingface.co/remsky/kokoro-inno-clone-tuner) · [write-up](https://remsky.art/writeups/kokoro-fastapi/inno-clone/) · [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI). Local: `R/repos/inno-kokoro/inno_kokoro/{encoder,enroll,prosody}.py`, `R/inno/{README.md,config.json,model.safetensors}`.

**KokoClone + Kanade.** [Ashish-Patnaik/kokoclone](https://github.com/Ashish-Patnaik/kokoclone) · [PatnaikAshish/kokoclone](https://huggingface.co/PatnaikAshish/kokoclone) · [frothywater/kanade-tokenizer](https://github.com/frothywater/kanade-tokenizer) · [frothywater/kanade-12.5hz](https://huggingface.co/frothywater/kanade-12.5hz) · Kanade paper arXiv:2602.00594. Local: `R/repos/kokoclone/core/{cloner,chunked_convert}.py`, `R/repos/kanade-tokenizer/src/kanade_tokenizer/…`, `config/`.

**Voice Designer.** [panny247/kokoro-voice-designer](https://huggingface.co/spaces/panny247/kokoro-voice-designer) — `R/repos/voice-designer-space/{voice.js,app.js,worker.js,data/voice-data.json}`.

**kokoro_hack.** [eryawww/kokoro_hack](https://github.com/eryawww/kokoro_hack) — `R/repos/kokoro_hack/{main.py,neural_steer/model.py,neural_steer/encoder.py,implementation.ipynb,output/}`; [SpeechBrain emotion model](https://huggingface.co/speechbrain/emotion-recognition-wav2vec2-IEMOCAP).

**Newer.** [akinvox/kokoro-cloning](https://github.com/akinvox/kokoro-cloning) · [AKinvox/kokoro-cloning-v1](https://huggingface.co/AKinvox/kokoro-cloning-v1) · [mrfakename/kokoro-cloning](https://huggingface.co/spaces/mrfakename/kokoro-cloning) · [mrfakename/kokoro-cloning-v1-ONNX](https://huggingface.co/mrfakename/kokoro-cloning-v1-ONNX) · [robviren/kvoicewalk](https://github.com/robviren/kvoicewalk) · [Kim, Gradient-Based Inverse Optimization, Zenodo 20023257](https://zenodo.org/records/20023257) (`R/newer/inverse_opt_paper.pdf`) · [elizaOS/eliza script](https://github.com/elizaOS/eliza/blob/5e59bd978fc9db2abdc87fe82215cf6fbaccd1da/packages/training/scripts/kokoro/extract_voice_embedding.py). Local: `R/newer/akinvox-repo/kokoro_cloning/…`, `R/newer/kvoicewalk/utilities/…`, `R/newer/ak_config.json`.

**Paradee.** `paradee_voice/vendor/paradee/training/scripts/{student.py,student_decoder.py,vhead.py,export_paradee_v1_2.py,train_text.py,train_decoder.py,gen_teacher.py}`, `training/README.md`, `README.md`, paper `paper/Paradee-Mahendrakar-2026.pdf` §4.1/§4.3.
