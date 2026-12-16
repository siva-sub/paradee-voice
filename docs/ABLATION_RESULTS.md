# Paradee Voice — Ablation Results (Phase 1)

This file records the quantitative ablations that drive architecture decisions.
All numbers are measured in this project; source reports/artifacts are named.
The pilot uses synthetic Kokoro voices; see [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## 1. Style-space diagnostics (`results/probe_style_report.json`)

28 English Kokoro voices, rows 10–500; Paradee 1.3 style tables; ECAPA
(SpeechBrain) anchors: same teacher voice cross-sentence **0.957**, different
voices **0.282**.

| Measurement | Result | Interpretation |
|---|---|---|
| Kokoro timbre variance (28 voices, 9 lengths) | 67.0% between-voice / 33.0% length | constant timbre vector plausible; short rows inflate length share (rows ≥50: ~95/3.5% in focused analysis) |
| Kokoro prosody variance | 14.2% between-voice / 85.8% length | prosody strongly length-indexed; constant text style drops explicit length conditioning |
| Timbre/PCA top-8 (voice means) | 74.2% | 16-d decoder is plausible but not proven sufficient |
| Prosody/PCA top-8 | 75.1% | 32-d text style likely lossy; dimension sweep needed |
| Pairwise distance vs ECAPA audio distance | timbre r=0.445, prosody r=0.435 | voicepack geometry carries identity but is not a pure speaker embedding |
| Paradee text/decoder style norms | 1.06–1.47 / 0.95–1.45 | learned space is not Kokoro's; not interchangeable |

### 1.1 What each half controls (Paradee 1.3, 5 held-out phoneme strings)

Decoder interpolation with text fixed (af_heart→am_puck): ECAPA→A 0.937→0.348,
ECAPA→B 0.244→0.676, F0 ~206→202 Hz, duration constant.
Text interpolation with decoder fixed (af_heart→am_puck): F0 208.9→122.5 Hz,
ECAPA→A 0.950→0.531, ECAPA→B 0.259→0.390, duration constant.
Same pattern for bf_isabella→bm_fable (decoder: ECAPA→B 0.126→0.718, F0 ~206;
text: F0 206.4→119.0, ECAPA→A 0.959→0.757).

Cross-half swaps:
- text af_heart + decoder bf_isabella → ECAPA to full A 0.962, B 0.323.
- text bf_isabella + decoder af_heart → to A 0.359, B 0.934.
- text af_heart + decoder am_puck → to A 0.729, B 0.358; F0 200.9.
- text am_puck + decoder af_heart → to A 0.377, B 0.517; F0 122.9.

**Conclusion:** identity is split across both halves. Text style carries pitch
register/gender/rhythm; decoder style carries timbre. Neither is a value-neutral
prosody knob. Direction must condition both while anchoring identity.

### 1.2 Student-vs-teacher same-voice anchor (v1.3)

af_heart 0.886, bf_isabella 0.941, am_puck 0.928, bm_fable 0.910, hf_alpha
0.721, hm_omega 0.732, ff_siwis 0.849, em_alex 0.596 (mean English ~0.916).
The 8 fixed voices use the shared core, so this is the in-distribution ceiling
for a style-row voice, not a zero-shot result.

## 2. Split correction (critical methodological fix)

The initial split from the data review placed three of Paradee 1.3's own
English voices — **bf_isabella, am_puck, bm_fable** — in dev/test. That is not
an unseen-speaker test for a model initialised from 1.3. The corrected split
(v2, `corpus/kokoro28/split_v2.json`, saved in `meta.json`) keeps all four base
voices in train and uses only truly unseen voices in dev/test:

- **train (20)**: af_heart, af_alloy, af_aoede, af_jessica, af_kore, af_nova,
  af_river, af_sarah, af_sky, am_adam, am_echo, am_eric, am_liam, am_onyx,
  am_santa, am_puck, bf_isabella, bf_lily, bm_daniel, bm_fable.
- **dev (4)**: af_nicole, am_michael, bf_alice, bm_lewis.
- **test (4)**: af_bella, am_fenrir, bf_emma, bm_george.

The base voices moved to train received 120 fresh targets (not the shared
heldout eval sentences). All dev/test voices now read the same 20 heldout
sentences, with references from a disjoint heldout pool. Original voice files
are preserved in `corpus/kokoro28/voices_v1/`. Old-split runs are reported below
as v1 diagnostics only; the corrected split is used for final claims.

## 3. Oracle native-style capacity — frozen Paradee 1.3 (H1)

Method: for every voice, optimise only `s_text` (32-d) and `s_dec` (16-d) against
matched Kokoro targets on 6 sentences (150 text / 250 decoder steps, nearest
base init), freeze all other weights, synthesise 6 targets with the full
pipeline, and compare ECAPA target embeddings to the reference-clip centroid.
Teacher same-voice cross-sentence anchor ≈0.96–0.97 for every voice.

Corrected-split summary (per-voice values in `results/probe_oracle_report_new.json`):

| Group | Voices | Oracle ECAPA vs reference | Teacher anchor |
|---|---|---:|---:|
| Base-1.3 voices in train | af_heart, bf_isabella, am_puck, bm_fable | **0.908** | 0.96 |
| Non-base train voices | 16 others | **0.354** | 0.96 |
| Dev (unseen) | af_nicole, am_michael, bf_alice, bm_lewis | **0.185** | 0.97 |
| Test (unseen) | af_bella, am_fenrir, bf_emma, bm_george | **0.456** | 0.97 |

Per-voice oracle ECAPA (vs reference): af_bella 0.546, am_fenrir 0.727,
bf_emma 0.366, bm_george 0.184; af_nicole 0.235, am_michael 0.100, bf_alice
0.318, bm_lewis 0.088. Well-fit examples: af_heart 0.869, bf_isabella 0.938,
am_puck 0.908, bm_fable 0.919, am_echo 0.604, af_nova 0.688. Poorly fit:
am_adam 0.109, am_liam 0.152, bm_daniel 0.126, bm_lewis 0.088.

Optimised style norms explain part of the pattern: well-fit voices remain near
the base norms (text/dec ≈1.3–1.8); poorly fit voices are pushed to ≈2.2–3.7
with high decoder mel (1.1–1.34 vs ~0.64–0.71 for base voices). The frozen
32+16-d style space cannot reach many new voices within reasonable norms;
these failures are not just under-optimisation at the checkpoint level, though
multi-init optimisation is testing that separately (see §3.1).

**Decision:** H1 is rejected for frozen 1.3: adapter-only continuous
conditioning (E2) cannot be the whole solution. E3 conditional fine-tuning,
style-dimension widening and/or multi-vector conditioning are required. The
oracle probe also shows the task is feasible for a subset of voices, so the
architecture is not fundamentally incapable.

### 3.1 Optimisation vs capacity (multi-init probe)

A targeted multi-init probe was run on the eight corrected dev/test voices
(two initialisations: nearest base and mean; 30 text / 40 decoder steps; same
teacher cache; `results/probe_oracle_multi2_report.json`). It does **not**
rescue the failing voices:

| Voice | Single-init 150/250 | Multi-init 30/40 |
|---|---:|---:|
| af_nicole | 0.235 | 0.267 |
| am_michael | 0.100 | 0.066 |
| bf_alice | 0.318 | 0.271 |
| bm_lewis | 0.088 | 0.061 |
| af_bella | 0.546 | 0.555 |
| am_fenrir | 0.727 | 0.714 |
| bf_emma | 0.366 | 0.375 |
| bm_george | 0.184 | 0.181 |

Dev mean 0.185 → 0.166; test mean 0.456 → 0.456. The failures are therefore not
merely a bad single initialisation. They reflect the frozen core/style-space
limit (and likely optimisation difficulty when a voice lies far outside the
base speakers). This strengthens the E3 requirement. A longer multi-init probe
(6 inits × 200 steps) was started but abandoned after one voice took ~5 min; it
is not a capacity result and is recorded as incomplete.

## 4. Reference → native-style mapping (style-level, corrected split)

Using the cached oracle styles, ridge regression from reference features to
`[s_text; s_dec]`; alpha selected on dev; style-level cosine vs oracle. No
synthesis in this table (`results/oracle_adapter_analysis_corrected.json`).

| Features | Dev text cos | Dev dec cos | Test text cos | Test dec cos |
|---|---:|---:|---:|---:|
| ECAPA 192 + 4 stats | 0.439 | 0.436 | 0.661 | 0.595 |
| ECAPA only | 0.425 | 0.451 | 0.658 | 0.595 |
| Descriptors only (98) | 0.447 | 0.472 | 0.505 | 0.665 |
| **Rich (ECAPA + 98 descriptors)** | 0.453 | 0.428 | 0.655 | **0.682** |
| F0/energy/spectral shape only | 0.400 | 0.345 | 0.586 | 0.461 |
| ECAPA + F0/energy | 0.441 | 0.439 | 0.679 | 0.649 |

Observations: (a) explicit acoustic descriptors add timbre information (test
decoder cos 0.595→0.682; descriptors alone 0.665), while ECAPA remains useful;
(b) text-style prediction is harder and tops out ~0.66 on test; (c) 4 dev voices
give noisy comparisons; do not over-tune on them. These are style-space proxies
— end-to-end synthesis is the real test.

## 5. Continuous conditioning — old split (v1, superseded)

20 train speakers, ECAPA+4 stats, core fine-tuned (text 6k steps; decoder clean
8k steps; no GAN). Dev = af_nicole, am_fenrir, bf_isabella, bm_fable (two of
which are base-1.3 voices in this invalid split).

| Model/arm | Dev ECAPA target-vs-reference | Teacher | Notes |
|---|---:|---:|---|
| Learned adapter + fine-tuned core | **0.326** per clip (0.352 centroid) | 0.920–0.986 | text dev loss 1.69 vs train ~0.34; decoder dev mel 2.37 vs train ~0.75; strong overfit |
| Nearest train speaker style bank (kNN k=1, ECAPA+stats space) | **0.353** | — | bf_isabella 0.372 vs adapter 0.135; am_fenrir 0.357 vs adapter 0.496 |
| kNN k=2 | 0.353 | — | same as k=1 |
| Ridge mapping | pending in log | — | compare in `results/style_mapping_dev/` |
| Per-voice details (adapter) | af_nicole 0.179, am_fenrir 0.496, bf_isabella 0.135, bm_fable 0.499 | | |

**Conclusion:** the first continuous run does not clone unseen speakers. Strong
train/dev gap and the fact that a simple kNN over train styles beats the
learned adapter on 3/4 dev voices point to adapter overfit / limited speaker
coverage, not a waveform decoder collapse (duration ratio ~0.90–1.02, HNR near
teacher in several cases). Corrected-split + rich-feature training is the next
test.

## 5b. Continuous conditioning — corrected split v2 (final pilot)

20 train speakers (base 1.3 voices in train), rich 290-d features (ECAPA +
98 acoustic descriptors), text 5,000 steps + decoder 8,000 clean steps; 5
reference clips averaged at evaluation. Test = af_bella, am_fenrir, bf_emma,
bm_george; dev = af_nicole, am_michael, bf_alice, bm_lewis.

| Model / arm | Test ECAPA vs ref (centroid / per-clip) | Dev (centroid / per-clip) | Cross-voice floor | Teacher per-clip | HNR test | Dur ratio |
|---|---:|---:|---:|---:|---:|---:|
| Teacher | 0.985 / 0.916 | 0.919 | — | 0.916 | 2.36 | — |
| **Continuous (ECAPA encoder + adapters)** | **0.483 / 0.443** | **0.239 / 0.218** | 0.168 | 0.916 | 2.12 | 0.887 |
| kNN style bank (rich) | 0.468 macro per-clip | 0.252 | — | — | — | — |
| Ridge feature→style | 0.285 macro | 0.230 | — | — | — | — |
| Oracle style upper bound (frozen 1.3) | 0.456 | 0.185 | — | 0.967 | — | — |
| Compact encoder + ONNX synthesis (single ref) | 0.302 per-clip overall (dev+test) | — | 0.179 | 0.918 | 2.02 | 0.891 |

Per-voice continuous test: af_bella .442, am_fenrir .647, bf_emma .338,
bm_george .506; oracle test: .546/.727/.366/.184. Dev: af_nicole .289,
am_michael .023, bf_alice .467, bm_lewis .177; oracle dev: .235/.100/.318/.088.
F0 is partially transferred (test: af_bella 187 vs 204 Hz; am_fenrir 138 vs
142; bf_emma 178 vs 183; bm_george 144 vs 141). Duration ratio 0.89 overall.

**Key reading:** the continuous model reaches or exceeds the frozen-core oracle
on test (0.443 vs 0.456) and beats the cross-voice floor by ~0.27 (per-clip),
but is far from the teacher. The binding limit is the 32+16-d native style
interface / core capacity, not the reference encoder or waveform head. On the
hard dev voices it is much weaker. kNN over train styles improves some voices
(af_bella, am_fenrir, bm_george) but hurts bf_emma; adapter and kNN are both
within the same capacity ceiling.

### 5c. Speaker augmentation: 40 speakers (20 real + 20 blends)

Blends were generated from TRAIN-only voicepacks with fresh disjoint text and
matched Kokoro forwards (`kokoro28_blends_v2`). Training with the same rich
feature pipeline produced **higher dev losses** than 20 real speakers (text dev
loss 1.809 vs 1.544; F0 RMSE 42.5 vs 39.4 Hz; decoder dev mel 1.303 vs 1.213),
yet dev ECAPA similarity improved modestly:

| Arm (dev) | ECAPA centroid | ECAPA per-clip | Cross-voice floor | Teacher | HNR | Dur ratio |
|---|---:|---:|---:|---:|---:|---:|
| 20 real speakers | 0.239 | 0.218 | 0.190 | 0.919 | 2.12 | 0.887 |
| 40 speakers (20 real + 20 blends) | **0.258** | **0.237** | 0.112 | 0.919 | 2.20 | 0.840 |

Per-voice 40-speaker dev: af_nicole .344, am_michael .001, bf_alice .546,
bm_lewis .143. am_michael still collapses; bf_alice/af_nicole improve. This is a
mixed result: naive synthetic blends can nudge identity on some speakers but do
not solve unseen-speaker cloning and worsen the teacher-forced losses. The
40-speaker arm was evaluated on dev only (no test) and was not selected; more
**real** speakers and wider conditioning are indicated.

### 5d. Compact encoder + ONNX end-to-end path

Local runtime (compact encoder int8 + synthesis int8) cloning from a single
reference clip produced 160 test/dev clips. Overall ECAPA target-vs-ref 0.328
centroid / 0.302 per-clip (teacher 0.918), cross-voice 0.179, HNR 2.02 vs 2.36,
duration ratio 0.891. The compact encoder alone has low ECAPA-space cosine
(dev .376, test .431, clips AUC .92–.94) but preserves most of the downstream
similarity (0.302 vs 0.331 per-clip for the ECAPA-conditioned PyTorch model).
This validates the offline deployment path while confirming that the
encoder/conditioning capacity — not export — is the limiting factor.

## 6. Compact encoder (E4)

`CompactSpeakerEncoder` 578,273 params, log-mel 80×T, 192-d output, trained on
old-split train speakers; ECAPA distillation cosine + MSE + speaker CE.
Corrected-v2 retrain (23 train voice files due to a stale-split data-prep bug)
reached test cosine 0.431, AUC 0.938, EER 16.1% on clip pairs (dev 0.376).
Old-split (v1) results:

| Metric | Step 3000 (train) | Dev | Test |
|---|---:|---:|---:|
| Embedding cosine to ECAPA | ~0.90 (loss 0.10) | 0.34–0.36 | 0.44 |
| Same/diff ROC-AUC (clips) | — | 0.986 | 0.993 |
| EER (clip pairs) | — | ~6% | ~4.9% |
| ECAPA EER on same pairs | — | 0% | 0% |

**Conclusion:** the compact encoder learns to *separate* speakers (AUC 0.99)
but does not reproduce ECAPA's embedding geometry for unseen speakers
(cosine ~0.4). A mapping trained on ECAPA features will therefore not transfer
directly. Options: train on more speakers/augmentations (blends), drop the
speaker-classification term, use richer descriptors, or fine-tune the adapter
on compact embeddings. E4 is not yet shippable.

## 7. Feature/length ablations still to run

- Corrected-split ECAPA+stats vs rich features (rich used in final pilot; an
  ECAPA+stats corrected arm was not separately run).
- GAN stage for the corrected decoder (clean stage evaluated; GAN planned).
- Frozen-core adapter-only arm on corrected split (oracle probe partially
  covers it).
- Style dimension {32+16, 64+32, 128+64} and length-basis ablation (needs core
  re-init or widening) — now the highest-priority architecture experiment.
- Multi-vector reference conditioning (4–8 tokens) and residual style path.
- Speaker-consistency loss on/off.
- Reference length {1,2,3,5,10 s}, noisy-reference robustness, real speakers
  (Phase-1b), design/direction/events (E5–E8), UTMOS/WER on pilot outputs
  through `eval_suite.py`.

Results will be appended with exact checkpoints and dev/test separation.

## 8. Phase-2 conditioning interventions (speaker-disjoint synthetic pilot)

Full methods, parity checks, training details and interpretation:
[PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md).

| Arm | Test ECAPA centroid / per-clip | Dev centroid / per-clip | Cross floor | HNR | Outcome |
|---|---:|---:|---:|---:|---|
| Phase-1 continuous | 0.483 / 0.443 | 0.239 / 0.218 | 0.168 | 2.12 | baseline pilot |
| **+ ECAPA speaker-consistency loss** | **0.540 / 0.495** | **0.277 / 0.252** | 0.200 | 2.16 | **positive**, modest; naturalness/WER unchanged |
| + per-block style bank (10 text / 5 dec slots, 400 d) | not run | not run | — | — | **negative**: dev text 1.88 vs 1.54 at 1k; dev mel 1.32 vs 1.21 at 1k–3k; overfits 20 speakers |
| + reference F0-stat consistency | — | — | — | — | **negative**: dev text loss 2.56 vs 1.54; F0 RMSE 41 vs 39 Hz; stopped |

Independent harness on the speaker-loss model: UTMOS22 4.385 → 4.392, UTMOSv2
3.442 → 3.451, WER 1.07% → 1.04%; ECAPA same/cross .326/.163 → .369/.183
(AUC .782 → .795, EER 27.3% → 25.8%); WavLM .833/.652 → .842/.648 (AUC .801 →
.816, EER 30.0% → 29.2%). Full-utterance export remains 8.80 MB int8.

**Takeaway:** speaker-consistency supervision is the best Phase-2 lever;
widening per-block conditioning is not sufficient without more speaker
diversity. See the Phase-2 doc for the next gates (real speakers, scale,
full-sequence attention conditioning).
