# Paradee Voice — Benchmarks

Status: Phase 1. All numbers are measured on the hardware/model versions stated;
they are not comparable to vendor numbers measured elsewhere. Detailed
baseline audit: [BASELINE_EVALUATION.md](BASELINE_EVALUATION.md). Pilot results:
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), [ABLATION_RESULTS.md](ABLATION_RESULTS.md).

## 1. Upstream Paradee-8M v1.3 baseline (unmodified)

### 1.1 Parameters and deployed size

| Item | Measured | Source |
|---|---:|---|
| Text side | 4,232,052 params | `--stage inspect` on released PyTorch weights |
| Decoder side | 3,652,734 params | same |
| **Total** | **7,884,786 params** | same |
| `paradee_int8.onnx` (all 8 voices) | 8,462,503 bytes = 8.463 MB | released file |
| `paradee.onnx` (fp32) | 34,780,211 bytes = 34.780 MB | released file |
| English package including learned G2P/lexicon/runtime | pending exact package audit; upstream G2P ~0.9 MB + spacy/misaki runtime deps are outside the ONNX file | `BASELINE_EVALUATION.md` |

Parameter count ≠ installed size: the baseline package needs Python, ONNX
Runtime, misaki/spacy and the learned G2P. A browser/JS deployment is a separate
port. See [BASELINE_EVALUATION.md](BASELINE_EVALUATION.md) for the full audit.

### 1.2 Speed and memory (one CPU thread)

Local host: AMD Ryzen 7 6800H (16 logical CPUs), container, onnxruntime 1.30.0,
1 intra-op thread, 200 held-out English sentences, af_heart.

| Model | RTF | × real time | cold load | latency p50 / p95 | peak RSS |
|---|---:|---:|---:|---:|---:|
| int8 | 0.0503 | 19.9× | 0.285 s | 286 / 623 ms | 724 MB |
| fp32 | 0.0618 | 16.2× | 0.674 s | 258 / 477 ms | 906 MB |

4-voice baseline timing (same host, 200 sentences/voice, 1 thread):
af_heart 20.2×, bf_isabella 24.1×, am_puck 24.5×, bm_fable 25.2×.
Upstream reports ~62× on an M4 Pro; hardware differs. 1-thread RTF target for
future models is ≥20× desktop (roadmap gate).

**Stochasticity:** the source-filter head draws noise internally. Two af_heart
draws of the same 200 inputs had waveform cosine mean 0.946 (min 0.928), equal
lengths 200/200; second-draw subset cosine mean 0.946. Durations vary slightly.
Pin seeds where possible or average draws; single-render small differences are
not interpretable.

### 1.3 Speaker similarity anchors (baseline, ECAPA and WavLM)

From `results/baseline_eval/` (30 reference clips + 170 targets per voice, 4
English voices; student int8 vs teacher references). ECAPA = SpeechBrain
`spkrec-ecapa-voxceleb`; WavLM = `microsoft/wavlm-base-plus-sv` (different
embedding geometry; raw cosines are not comparable).

| Encoder | Student same-voice | Student cross-voice | Gap | AUC | EER | Teacher same-voice | Teacher cross-voice | Student-vs-teacher retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ECAPA | 0.9222 | 0.2071 | 0.715 | 1.000 | 0 | 0.9444 | 0.1912 | 0.94 (gap) |
| WavLM x-vector | 0.9877 | 0.6628 | 0.325 | — | 0.013 | — | — | 0.97 |

Same-sentence same-voice ECAPA (student) is inflated (0.9257); cross-draw
same-sentence is 0.9779 (teacher 0.9987), i.e. the model's noise draws are close
but not identical. Same-voice/cross-voice *pairs* (not just centroids) are in
`results/baseline_eval/eval/report.json` when complete.

**Interpretation:** within its four trained voices, v1.3 retains most of the
teacher's speaker geometry (ECAPA gap retention 0.94; WavLM 0.97). Raw ECAPA
scale is encoder-specific; always report anchors. The baseline cannot clone
unseen speakers at all (fixed voice index).

### 1.4 Acoustic diagnostics (baseline)

All 800 student clips vs 40 teacher reference clips (10 sentences × 4 voices):

| Metric | Student | Teacher | Paired delta (student−teacher) |
|---|---:|---:|---:|
| HNR 2–4 kHz (mean) | 2.71 dB | 3.06 dB | −0.47 dB [−0.65, −0.28], p<0.001 |
| F0 mean | 160.5 Hz | 159.7 Hz | +0.79 Hz, p=0.10 |
| Duration mean | 8.026 s | 8.012 s | +14 ms |

Upstream README claims 3.9 dB HNR for v1.1/v1.3; our calibrated implementation
does not reproduce that on the released v1.3 int8 file (it matches Kokoro's
~3.1 dB teacher). This is an important baseline discrepancy: do not treat the
3.9 dB figure as a portable reference. Full band breakdown and per-voice numbers
are in `BASELINE_EVALUATION.md`.

## 2. Naturalness and intelligibility (baseline, full audit)

Full protocol and CIs: [BASELINE_EVALUATION.md](BASELINE_EVALUATION.md);
`results/baseline_eval/eval/report.json`. 4 English voices × 200 held-out
sentences (800 clips), int8 ONNX, one draw (stochasticity check below). UTMOSv2
and UTMOS22-strong; Whisper faster-whisper large-v3 for WER/CER (judge validated
against openai-whisper large-v3 on 50/voice: 1.53% vs 1.56%, 189/200 identical).
Intervals are 95% bootstrap CIs.

| Voice | UTMOS22-strong | UTMOSv2 | WER large-v3 % (CER %) | HNR 2–4k dB (teacher) | ECAPA self same/cross/gap | ECAPA SvT same/cross/gap | WavLM SvT same/cross/gap | Duration s / F0 Hz |
|---|---:|---:|---:|---:|---|---|---|---|---|
| af_heart | 4.381 [4.363,4.399] | 3.510 | 2.77 [2.09,3.51] (1.04) | 3.24 (3.77) | .900/.224/.676 | .848/.209/.640 | .987/.626/.361 | 6.816 / 207.5 |
| bf_isabella | 4.089 [4.052,4.124] | 3.138 | 2.89 [2.18,3.62] (0.93) | 3.66 (4.14) | .936/.191/.745 | .911/.143/.768 | .984/.632/.352 | 6.732 / 209.3 |
| am_puck | 4.350 [4.333,4.366] | 3.400 | 2.54 [1.87,3.26] (0.87) | 2.19 (2.52) | .931/.230/.701 | .888/.168/.721 | .984/.665/.318 | 6.791 / 118.7 |
| bm_fable | 4.195 [4.177,4.211] | 3.366 | 2.45 [1.89,3.14] (0.87) | 1.75 (1.80) | .922/.184/.738 | .875/.171/.704 | .978/.694/.284 | 6.699 / 113.4 |
| **Overall** | **4.254** [4.240,4.267] | **3.353** | **2.66** [2.31,3.02] (0.93) | **2.71 (3.06)** | .922/.207/.715 | .881/.172/.708 | .983/.654/.329 | 6.760 / 162.2 |

Anchors: 30 ref clips + 170 target clips per voice, disjoint sentences; teacher
refs = Kokoro-82M 10 sentences/voice (40 clips). Teacher anchors ECAPA
.944/.191/.753; WavLM .991/.653/.338. Student-vs-teacher normalized vs student
anchor .942 (ECAPA) / .986 (WavLM); gap retention .940 / .973. Same-sentence
student-vs-teacher is inflated (ECAPA .926, WavLM .989); cross-draw same-sentence
ceiling ECAPA .978, WavLM .998. Cross-encoder per-target same-voice Pearson .598.

Acoustic: 0 NaN/Inf/silent; one am_puck clip peaks 0.99997. Paired student−teacher
on 40 teacher sentences: duration +0.014 s (p=.82), F0 +0.79 Hz (p=.10), voiced
+4.7 pp, energy +1.18 dB, **HNR 2–4k −0.47 dB [−0.65,−0.28] p<.001**. DTW vs
teacher: raw L1 3.146, DTW L1 0.948 [0.922,0.976], |Δdur| 212.5 ms. Teacher
sanity (n=40): UTMOS22 4.445, UTMOSv2 3.633, WER 2.62%; paired WER student 1.88%
vs teacher 2.62% (Δ −0.75 pp [−1.66,+0.13], p=.154).

**Reproduction vs upstream card.** UTMOS22 per voice 4.381/4.089/4.350/4.195 vs
upstream 4.38/4.07/4.35/4.17 (Δ≤.03); WER 2.77/2.89/2.54/2.45% vs upstream
2.7/2.9/2.8/2.7%; CER 1.04/0.93/0.87/0.87% vs 0.8/1.0/0.9/0.9%. The baseline is
reproduced well.

**HNR discrepancy (important).** Our Kokoro teacher = 3.06 dB (matches upstream
README's "Kokoro 3.1 dB"), but the student = 2.71 dB, *below* teacher (−0.47 dB
paired; all four voices below). Upstream README claims 3.9 dB for v1.1/v1.3.
HNR is protocol-sensitive (pyin 65–500/2048 vs 80–400/1024 vs yin; frame-log vs
sum-energy moves absolute values −0.4…+0.9 dB; student−teacher gap stays
−0.27…−0.69 dB). Likely upstream used model-predicted F0. **Do not claim v1.3
is less buzzy than its teacher**; model-F0 HNR is an open measurement gap.
Detailed sensitivity in `results/baseline_eval/hnr_sensitivity/`.

**Stochasticity:** int8 ONNX has unseeded `RandomNormalLike`; durations are
deterministic, waveform cosine .946 between draws, cross-draw ECAPA .978. Draw-2
metric deltas: UTMOS22 +.012, UTMOSv2 −.014, WER identical, HNR −.09 dB.
Timing under shared load varied (RTF .036–.054, median 231–289 ms); the
quiet-machine committed report (`generation_timing.json`) is authoritative.

**Upstream card reference only:** this is now superseded by our measured
baseline; do not mix card values with local runs.

## 3. Phase-1 continuous-conditioning pilot (synthetic Kokoro speakers)

### 3.1 Data/setting

20 train / 4 dev / 4 test English Kokoro voices (corrected v2 split: base
1.3 voices in train; test/dev truly unseen); 120 targets/train voice; 20 common
heldout targets for dev/test; 5 reference clips/voice; teacher = Kokoro-82M;
ECAPA reference encoder (research-only) + explicit acoustic descriptors.
Dev/test are synthetic voices, not human speakers; no human listening.

### 3.2 Style probe and oracle capacity

- Identity is split across text-side and decoder-side style vectors; both
  interpolation directions are smooth; see [ABLATION_RESULTS.md](ABLATION_RESULTS.md).
- Frozen 1.3 oracle-style capacity (ECAPA target vs reference): base voices in
  train **0.908**, other train voices **0.354**, dev **0.185**, test **0.456**
  (teacher anchor ~0.96–0.97). Frozen native style space is insufficient for
  many unseen voices; conditional fine-tuning/wider conditioning is required.

### 3.3 End-to-end pilot results (corrected split, synthetic Kokoro speakers)

Corrected v2 split: train 20 (includes base 1.3 voices), dev 4 (af_nicole,
am_michael, bf_alice, bm_lewis), test 4 (af_bella, am_fenrir, bf_emma,
bm_george). All dev/test voices are truly unseen by 1.3. ECAPA reference
encoder (research-only) + rich descriptors; 5,000 text + 8,000 decoder clean
steps; 5 reference clips averaged for conditioning. `pilot_eval_corrected`.

| System (20 train speakers) | Test ECAPA target-vs-ref (centroid / per-clip) | Dev | Cross-voice floor | Teacher anchor | HNR 2–4k (test) | Duration ratio |
|---|---:|---:|---:|---:|---:|---:|
| Teacher (Kokoro-82M) | 0.985 / 0.916 | 0.919 | — | 0.916 | 2.36 dB | — |
| **Continuous (ECAPA encoder, adapters)** | **0.483 / 0.443** | **0.239 / 0.218** | 0.168 | 0.916 | 2.12 dB | 0.887 |
| Compact encoder + ONNX synthesis (single ref) | **0.328 / 0.302** (overall dev+test; per-split in report) | — | 0.179 | 0.918 | 2.02 dB | 0.891 |
| Oracle style upper bound (frozen 1.3, test) | 0.456 | 0.185 | — | 0.967 | — | — |
| kNN train-style bank (test, rich features) | 0.468 macro per-clip | 0.252 (dev) | — | — | — | — |
| Learned adapter (test, rich) | 0.444 macro per-clip | 0.218 (dev) | — | — | — | — |

Per-voice continuous test (centroid): af_bella 0.442, am_fenrir 0.647,
bf_emma 0.338, bm_george 0.506; dev: af_nicole 0.289, am_michael 0.023,
bf_alice 0.467, bm_lewis 0.177. Oracle test per-voice: .546/.727/.366/.184.
F0 is partially transferred (e.g., am_fenrir 138 vs 142 Hz; af_bella 187 vs
204; am_michael 149 vs 113; bm_lewis 135 vs 91); duration ratio 0.64–0.99.

**Interpretation.** The corrected model materially transfers identity above the
cross-voice floor on test (0.44–0.48 vs 0.17), and approaches the frozen-core
oracle capacity (0.456). It is far from the teacher (0.92) and not a successful
zero-shot cloner. On dev (hard/unseen voices) it is much weaker. The compact
encoder + ONNX path preserves most of the research pipeline's similarity
(0.328 vs 0.361 overall) despite the encoder's low ECAPA-space cosine; ONNX
quantised synthesis adds no extra quality collapse. A 40-speaker synthetic-blend
arm (20 real + 20 blends) gave mixed evidence: dev ECAPA improved modestly
(centroid .258 vs .239; per-clip .237 vs .218) while teacher-forced dev losses
worsened (text 1.81 vs 1.54; decoder mel 1.30 vs 1.21); am_michael still
collapsed. It was not evaluated on test and was not selected.

**Pilot naturalness, intelligibility and anchors** (`eval_suite` custom run on
the 160 corrected pilot WAVs, `results/pilot_eval_corrected_eval_report.json`):
UTMOS22-strong **4.385** [4.372, 4.400], UTMOSv2 **3.442** [3.401, 3.478]; faster-
whisper large-v3 **WER 1.07%** [0.64, 1.59] / **CER 0.49%**; HNR 2–4k **2.12 dB**;
no NaN/silent/clipped clips. These WER figures use 20 held-out sentences per
voice (a different, smaller set than the baseline's 200/voice; baseline first
50 was 1.53%) — **not** directly comparable to baseline 2.66%. Speaker anchors
(5 teacher-reference clips/voice, 15 target clips/voice): ECAPA same **.326** vs
cross **.163** (gap .163; AUC .782, EER 27.3%); WavLM same **.833** vs cross
**.652** (gap .180; AUC .801, EER 30.0%). So the pilot is intelligible and
natural-sounding while identity transfer is only partial; naturalness is *not*
the bottleneck.

**What is not claimed:** human listeners/MOS, real human speakers, free-text
design, direction, emotion or events. See
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

### 3.3b Phase-2 speaker-consistency arm (current best pilot)

Same corrected split; decoder trained with ECAPA speaker-consistency loss.
Full methods: [PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md).

| Model | Test ECAPA centroid / per-clip | Dev centroid / per-clip | Cross floor | UTMOS22 / UTMOSv2 | WER | ECAPA same/cross (anchors) | WavLM same/cross |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase-1 continuous | .483 / .443 | .239 / .218 | .168 | 4.385 / 3.442 | 1.07% | .326 / .163 | .833 / .652 |
| **+ speaker loss** | **.540 / .495** | **.277 / .252** | .200 | **4.392 / 3.451** | **1.04%** | **.369 / .183** | **.842 / .648** |
| Teacher | .985 / .916 | .919 | — | 4.445 / 3.633 (baseline teacher refs) | 2.62% (40 refs) | .944 / .191 | .991 / .653 |

Speaker loss raises identity on both ECAPA and independent WavLM without a
naturalness/intelligibility cost. Compact ONNX end-to-end (single reference,
test voices): ECAPA centroid .483 / per-clip .446, cross floor .211, teacher
.916, HNR 2.30 dB, duration ratio .946.

**Real-speaker external probe** (Phase-1 bundle, 6 unseen LibriTTS-R speakers,
single ~7 s reference; [REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md)):
ECAPA generated-vs-ref **.201 per-clip / .217 centroid** vs real same-speaker
anchor .676/.821 and cross floor .141; normalized identity **.076** (synthetic
control .235); WavLM .828 vs anchor .950 (normalized .670); WER **0.95%** (real
anchor floor 2.24%), UTMOS22 4.365, UTMOSv2 3.414, HNR 2.38 dB (real anchor
3.57), duration ratio 1.184. **Synthetic results overstate real cloning.**
Phase-2 re-check on the same real speakers: ECAPA .199 per clip / normalized
.073 (vs Phase-1 .201 / .076); WavLM .837 / .694 (vs .828 / .670). The synthetic
speaker-loss gain (0.443→0.495) does not transfer to real speakers. Both bundles
are far from a usable cloner; real-speaker training/domain adaptation is the
next gate.

### 3.3c Phase-3 real-speaker domain-gap diagnostics

Full details: [PHASE3_EXPERIMENTS.md](PHASE3_EXPERIMENTS.md),
[PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md). All real-reference numbers use
the same 6 unseen LibriTTS-R speakers unless noted.

| Method (20 heldout sentences; ECAPA target-vs-ref) | ECAPA | WavLM | Note |
|---|---:|---:|---|
| Phase-2 compact ONNX (current production candidate) | .199 | .837 | normalized .073; anchor .676 |
| Phase-2 PyTorch, **teacher ECAPA+descriptors** features | .184 | .777 | encoder is not the main gap |
| Nearest-synthetic retrieval (teacher ECAPA) | .256 | — | offline unavailable; not selected |
| Oracle native-style optimisation (per-speaker; **not zero-shot**) | **.469** (range .31–.62) | — | anchor .676 |
| Real-reference residual mapper (17 train speakers) | .205 on unseen 2086 vs base .359 | — | overfit; not selected |
| User's own voice (`siva`, 7.45 s ref): current Phase-2 | **−.034…+.014** | .579/.692 | anchor .612; normalized ≈0; UTMOS22 4.347, UTMOSv2 3.440, WER 1.14% |
| User's own voice: oracle / mapper / retrieval / norm+clip | **.270** / −.008 / .062 / −.020 | — | only oracle moves it |

Real reference features are strongly OOD (ECAPA z-norm 16–17; user descriptor
mean |z| 3.6, max 8.6). The frozen core can represent real speakers much better
than the current model when style vectors are optimised per speaker, so the
binding problem is **real-reference feature→style mapping plus native style
capacity**; compact-feature retrieval, descriptor/RMS corrections and a residual
mapper trained on 17 real speakers did not close it. Real-audio training or a
larger real-speaker corpus is the next step.

### 3.3d Phase-4 real-audio training (negative result)

Full report: [PHASE4_EXPERIMENTS.md](PHASE4_EXPERIMENTS.md). Real corpus:
18 LibriTTS-R speakers (15 train, 3 dev), 240 targets (~20 min), approximate
Whisper-word/G2P alignment, F0/N extracted from audio, compact-encoder features.

| Model (real speakers + user, 20 heldout sentences) | ECAPA macro | WavLM macro | WER (2086 / user) | UTMOS22 (2086 / user) |
|---|---:|---:|---:|---:|
| Phase-2 base (shipped candidate) | .133 | .780 | **1.14% / 0.86%** | **4.418 / 4.361** |
| Real text + real decoder (teacher-real cond) | .178 | .705 | 132.6% / 123.1% | 1.27 / 1.29 |
| Base text + real decoder | .149 | .724 | 56.9% / 85.1% | 1.60 / 1.49 |
| Real text + base decoder | .152 | .780 | 11.7% / 14.9% | 2.64 / 2.35 |
| Real text + student-consistent decoder | .151 | .693 | 145.1% / 152.9% | 1.23 / 1.24 |
| Base text + base-consistent decoder | .079 | .650 | 153.4% / 152.9% | 1.24 / 1.25 |
| Frozen-core adapter-only real decoder | .012 | .512 | 46.0% / 20.6% | 1.30 / 1.31 |

**Every real-trained decoder destroys intelligibility.** ECAPA can rise while
WER explodes (v1 .178 vs base .133, but WER 132.6% vs 1.14%); identity metrics
alone are misleading. At ~20 min / 15 speakers and word-level alignment, the
source-filter decoder cannot be adapted to real speech; real-audio training
needs hours/hundreds of speakers, phoneme-level forced alignment, joint
consistent training and WER/UTMOS gates. Phase-2 remains the best usable model.

### 3.3e Phase-5 LibriVox Character Voices (LCV) benchmark — negative

Full report: [PHASE5_LCV.md](PHASE5_LCV.md). Dataset:
`RPGForgeAI/librivox-character-voices` (3,713 voices, 18.8 h; CC0 LibriVox
drama + CC-BY LibriTTS-R/VCTK). Reader-disjoint corpus: 888 prepared voices
(449 train readers / 629 targets / 2.32 h; 96 dev readers; 97 test readers),
reference = first 6 s, target = remaining speech (disjoint words).

Iteration 1 = 60 unseen test voices; quality = 20 voices × 5 heldout sentences.

| Model | LCV ECAPA / norm | LCV WavLM / norm | UTMOS22 | WER | Cross-dataset ECAPA / norm | User ECAPA |
|---|---:|---:|---:|---:|---:|---:|
| Phase-2 base | .095 / .015 | .761 / .429 | **4.335** | **1.38%** | .133 / .002 | −.038 |
| LCV text full + base decoder | **.107 / .035** | **.776 / .460** | 3.465 | 5.86% | **.161 / .059** | −.015 |
| LCV text frozen-core + base decoder | .082 / −.002 | .748 / .382 | 2.829 | 4.43% | .145 / .022 | −.004 |
| Base text + LCV teacher-real decoder | .068 / −.023 | .610 / .007 | 1.314 | **101.5%** | — | — |
| LCV text + LCV teacher-real decoder | .069 / −.020 | .601 / −.026 | 1.272 | **100.4%** | — | — |
| LCV text + LCV student-consistent decoder | .040 / −.062 | .551 / −.166 | 1.301 | **100.0%** | — | — |

Baseline LCV per-voice ECAPA normalized quartiles −.092…+.117; anchor .791;
cross-voice floor .084. Subgroups: female .012 / male .026; acted .025 /
read .014; adult .030 / young .082 / old −.031 / child −.096.

**At 30× the speakers and 7× the audio of Phase 4, real-audio decoder training
still collapses intelligibility**; text-only training moves identity slightly
but degrades WER ×4–10 and UTMOS22 by 0.9–2.3; frozen-core does not preserve
quality. The real-speaker gap is structural (alignment, F0/N, decoder/conditioning,
style bottleneck), not just data volume. No variant is usable; Phase-2 remains
the best model.

### 3.3f Phase-6 Pocket TTS small models — working real-speaker cloning (external)

Full report: [PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md). External Kyutai
Pocket TTS small English models (official `pocket-tts` 4.0.1; MIT code,
CC-BY-4.0 gated weights; in-context reference audio prompt, continuous-latent
flow matching + Mimi codec; CPU).

| Model | Params (LM+dec) / fp32 file | LCV ECAPA / norm | Real ECAPA / norm | User ECAPA / norm | LCV WER / UTMOS22 | Real 2086 WER / UTMOS22 | User WER / UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase-2 base (our 8M ONNX) | 8.46M / 9.39 MB int8 | .095 / .015 | .133 / .002 | −.038 / −.152 | 1.38% / 4.335 | 1.14% / 4.418 | 0.86% / 4.361 |
| Pocket TTS 2m | 1.9M / 11.7M total, 45 MB | .349 / .377 | .468 / .665 | .135 / .154 | 7.36% / 3.601 | 7.43% / 3.778 | 8.00% / 3.708 |
| Pocket TTS 7m | 6.9M / 16.6M total, 64 MB | .459 / .531 | .548 / .821 | .282 / .415 | 5.75% / 4.181 | 4.29% / 4.312 | 5.43% / 4.215 |
| Pocket TTS larger-baseline | 18.2M / 27.9M total, 107 MB | .487 / .570 | .561 / .852 | .336 / .510 | 6.32% / 4.197 | 5.43% / 4.315 | 5.14% / 4.042 |

User with 15.15 s concatenated reference: ECAPA .326 (norm ≈.493) for 7m and
.366 (≈.563) for larger-baseline. Real WavLM normalized: .925/.989/1.024 (2m/7m/larger-baseline).
LCV anchors .791; real anchors .658; user anchor .612. **Pocket TTS clones real
speakers; our 8M ONNX package does not.** Quality is lower than the base (WER
4–6% vs 1–2%, UTMOS22 4.0–4.3 vs 4.3–4.4); 7m is the best quality/size balance,
larger-baseline the best identity. Pocket TTS is external (weights not redistributed; not the
8M ONNX package; 45–107 MB fp32). Public CC0-reference demo: `samples/pocket_tts/`.

### 3.3g Phase-7: our own Pocket TTS 7m fine-tune on LCV

Full report: [PHASE7_OWN_FINETUNE.md](PHASE7_OWN_FINETUNE.md). Fine-tuned the
official Pocket TTS 7m on 628 LCV train voices (449 readers, 2.32 h; no user
voice), drifting objective, AdamW lr 5e-5, effective batch 64, 1000 steps on
one L4; best validation at step 250 (1.1177 vs 1.1212/1.1215/1.1491 later).

| Model | LCV ECAPA / norm | Real ECAPA / norm | User ECAPA / norm | LCV WER / UTMOS22 | 2086 WER / UTMOS22 | User WER / UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|
| Official Pocket TTS 7m | .459 / .531 | .548 / .821 | .282 / .415 | 5.75% / 4.181 | 4.29% / 4.312 | 5.43% / 4.215 |
| **Ours 7m-LCV (step 250)** | .451 / .521 | .520 / .768 | .277 / .406 | 5.98% / 4.124 | 4.00% / 4.222 | 5.14% / 4.187 |
| Official Pocket TTS larger-baseline | .487 / .570 | .561 / .852 | .336 / .510 | 6.32% / 4.197 | 5.43% / 4.315 | 5.14% / 4.042 |

Our checkpoint **clones** (base: LCV .095/.015; real .133/.002; user −.038) at
near-official 7m quality, with small WER gains on real speakers; it is a
fine-tune of pretrained Pocket TTS weights, not from scratch, and does not beat
the official small models. Checkpoint private (derivative of gated CC-BY-4.0
weights); recipes/logs/metrics and CC0 demo published.

### 3.4 Efficiency: measured export vs projections

| Component | Params | Measured/quantised size | Status |
|---|---:|---:|---|
| Baseline core (8 voices) | 7,884,786 | 8.463 MB int8 / 34.780 MB fp32 | measured |
| **Continuous synthesis graph (core + rich adapters, features input)** | **~8.larger-baseline** | **8.798 MB int8 / 35.991 MB fp32** | **measured** (`models/continuous_pilot`) |
| Compact speaker encoder | 578,273 | **0.591 MB int8 / 2.315 MB fp32** | **measured** (`models/encoder`) |
| **Core + adapters + compact encoder** | **~8.76M** | **9.389 MB int8** | **measured** |
| Description encoder | 644,352 | ~0.6–0.8 MB projected | architecture only; not trained/exported |
| Complete English package (G2P, lexicons, runtime deps) | — | target ≤15 MB; **not yet audited** (Python/ONNX Runtime/misaki/spacy are external) | pending |

- ONNX synthesis: verified output length matches PyTorch (9.47 s sample); 26.5×
  real time on one CPU thread in the Modal container (quiet) for the int8 graph;
  int8 vs fp32 length identical. (The local host measured ~24× after warm-up;
  hardware/load differ.)
- Encoder ONNX: output cosine 1.0000 to PyTorch; first call ~30 ms; warm
  enrolment (log-mel + compact encoder + descriptors incl. pyin) ~0.4–0.7 s;
  cold first enrolment ~2.2 s (earlier under load 6–18 s). Target ≤100 ms is
  **not met**; descriptor/F0 extraction dominates and needs optimisation.
- No TTFA/streaming measurement yet; no browser/mobile benchmark yet.

## 4. Reference-size anchors (for context only)

| System | Params / size | Cloning | Design | Licence | Source |
|---|---|---|---|---|---|
| Kokoro-82M | 82M / 327 MB fp32 | fixed voices | no | Apache-2.0 | hexgrad |
| Paradee-8M v1.3 | 7.88M / 8.46 MB int8 | fixed 8 voices | no | Apache-2.0 | upstream |
| Inno Kokoro | 7.43M encoder / 23.8 MB fp16 | new timbre + stock prosody blend | no | see repo | research/KOKORO_CLONING_ECOSYSTEM.md |
| Pocket TTS 1.9M | 1.92M + 9.75M encoder / ~46.7 MB | local voice creation via codec encoder + KV cache | no | code MIT / weights CC-BY-4.0 | research/COMPACT_TTS_AND_SPEAKER_ENCODERS.md |
| Phonon 31M | 41.1M / 102.8 MB | synthesis with precomputed voice; encoder absent | API only | Apache-2.0 (31M) | same |
| Breeze TTS 2 | 3.48B | in-context reference tokens | yes (instruction) | Research/NC | research/EXPRESSIVE_VOICE_DESIGN_TTS.md |
| Qwen3-TTS | 0.6B/1.7B | zero-shot (ICL/x-vector) | VoiceDesign | Apache-2.0 | research/EXPRESSIVE_VOICE_DESIGN_TTS.md |

No open ≤12M system reviewed offers offline cloning + free-text design +
direction + events; that is the gap Paradee Voice targets, and Phase 1 has
only begun to test it.
