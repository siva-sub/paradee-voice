# Phase-2 experiments — breaking the conditioning bottleneck

**Status:** 2026-12-15. Companion docs: [BENCHMARKS.md](BENCHMARKS.md),
[ABLATION_RESULTS.md](ABLATION_RESULTS.md), [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md),
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

Phase 1 isolated the bottleneck: with frozen 1.3 the native 32+16-d style space
caps unseen-speaker similarity (oracle dev 0.185 / test 0.456), and the
corrected continuous pilot reached test ECAPA 0.443 per clip / 0.483 centroid
(dev 0.218) against a teacher anchor of 0.916. Rendering, intelligibility and
naturalness were not the problem: the pilot scored UTMOS22 4.385, UTMOSv2
3.442, WER 1.07% and HNR 2.12 dB.

Phase 2 asks: *what actually increases unseen-speaker identity without breaking
naturalness?* Three arms were run on the same corrected split, same corpus
(28 Kokoro English voices; 20 train / 4 dev / 4 test), same rich 290-d reference
features and matched teacher targets.

## 1. E3b — per-block (multi-vector) style bank — negative on dev

**Idea.** Give each AdaIN/AdaLN block its own style token instead of one global
32-d text / 16-d decoder vector: 10 text slots (primary concat + 3 DurationEncoder
AdaLN + 3 F0 + 3 N; 32-d each) and 5 decoder slots (encode + 4 decode; 16-d
each) = **400 style dimensions**. A new `MultiStyleAdapter` (223.1k text /
161.4k decoder params) shares the Phase-1 trunk and per-slot heads.

**Initialisation / parity.** Every slot is initialised from the Phase-1 adapter
output; a parity check (`scripts/debug_bank.py`) confirms exact equality with
the Phase-1 forward: dur, F0, N, ASR-token and decoder waveform max-abs diff
**0.0** when slots are equal. The implementation is therefore a clean
capacity intervention, not a reinitialisation artefact.

**Training.** Initialised from the corrected Phase-1 text/decoder checkpoints;
same losses and schedule; 20 real speakers only.

| Step | Text dev loss (Phase-1) | Text dev loss (multi-style) | Vhead dev mel (Phase-1) | Vhead dev mel (multi-style) |
|---:|---:|---:|---:|---:|
| 1,000 | 1.557 | **1.882** | 1.235 | **1.324** |
| 2,000 | 1.537 | — | 1.240 | **1.312** |
| 3,000 | 1.549 | — | 1.222 | **1.324** |
| 8,000 | — | — | **1.213** | — |

Both multi-style runs were stopped after the dev curves clearly regressed
(text ~1,450 steps; decoder ~3,050 steps). The decoder dev mel stayed
0.10–0.11 worse across three evaluations; the text dev loss was 0.34 worse at
2,000 steps. Extra per-block capacity **overfits the 20 training speakers**
instead of improving unseen-speaker generalisation. The arm was not run to
test evaluation and is not selected.

**Interpretation.** The native interface is not only a dimensional bottleneck:
with only 20 identities there is not enough speaker diversity to learn 400
per-block style coordinates. This points to more *real* speakers / stronger
regularisation / external speaker priors, not simply more style slots.

## 2. E3c — ECAPA speaker-consistency loss — positive, modest

**Idea.** Add a training-only speaker-identity loss so the decoder is rewarded
for matching the reference speaker, not just reconstructing the teacher
spectrogram. During decoder training, a 1.6 s generated segment is resampled to
16 kHz and embedded with a frozen SpeechBrain ECAPA model (VoxCeleb; research /
evaluation-only, never shipped); loss = `1 − cos(ECAPA(gen), mean ECAPA(refs))`
with weight **0.2**, applied every 4th step after step 500. The target is the
same reference-speaker mean used at evaluation. Training ran 6,000 clean steps
from the corrected Phase-1 decoder checkpoint; text side remained the Phase-1
checkpoint (so this isolates the decoder loss).

| System (corrected dev/test, 5 refs/voice) | Test ECAPA centroid / per-clip | Dev centroid / per-clip | Cross-voice floor | Teacher per-clip | HNR (test/dev) | Duration ratio |
|---|---:|---:|---:|---:|---:|---:|
| Phase-1 continuous | 0.483 / 0.443 | 0.239 / 0.218 | 0.168 | 0.916 | 2.12 / — | 0.887 |
| **+ ECAPA speaker loss** | **0.540 / 0.495** | **0.277 / 0.252** | 0.200 | 0.918 | 2.28 / 2.02 | 0.887 |

Per-voice test centroid: af_bella **0.520** (was 0.442), am_fenrir **0.697**
(0.647), bf_emma **0.375** (0.338), bm_george **0.567** (0.506). Dev:
af_nicole 0.326 (0.289), am_michael 0.056 (0.023), bf_alice 0.526 (0.467),
bm_lewis 0.199 (0.177). **Every voice improved.** The cross-voice floor also
rose (0.168 → 0.200), so the *gap* over the floor improved by +0.03 test /
+0.01 dev; the AUC/EER results on the independent anchor protocol tell the
same story (below).

**Independent evaluation harness** (`eval_suite` custom run; 160 clips;
5 reference clips/voice; 15 target clips/voice due to the self-anchor split):

| Metric | Phase-1 | + speaker loss |
|---|---:|---:|
| UTMOS22-strong | 4.385 [4.372, 4.400] | **4.392** [4.379, 4.404] |
| UTMOSv2 | 3.442 [3.401, 3.478] | **3.451** [3.411, 3.488] |
| faster-whisper large-v3 WER / CER | 1.07% / 0.49% | **1.04% / 0.46%** |
| ECAPA same / cross / gap | .326 / .163 / .163 | **.369 / .183 / .186** |
| ECAPA AUC / EER | .782 / 27.3% | **.795 / 25.8%** |
| WavLM same / cross / gap | .833 / .652 / .180 | **.842 / .648 / .194** |
| WavLM AUC / EER | .801 / 30.0% | **.816 / 29.2%** |

Naturalness and intelligibility were unchanged (slight numerical increase);
identity improved on both encoders, including the **independent WavLM** that
was not used as a training loss. The cost is visible in teacher-forced dev mel
(1.213 → 1.316) but not in UTMOS/WER. The exported ONNX graph is 8.80 MB int8
(same as Phase-1) and ran at 23.4× real time in a shared-load export check
(26.5× quiet for the Phase-1 graph; load-dependent).

**Interpretation.** A differentiable speaker loss is a real, cheap lever for
identity in this architecture, and it does not trade away intelligibility or
predicted naturalness. It does **not** solve the problem: the teacher is still
0.42 per-clip ECAPA above the pilot, and the model remains far from a usable
cloner, especially on hard dev voices and real human speakers.

## 3. E4c — reference F0-statistics consistency loss — negative

**Idea.** Add a text-side loss matching predicted F0 mean/std to the reference
clips' raw F0 statistics (descriptors 0–1), aiming at the large F0 errors on
unseen voices (e.g. am_michael 149 vs 113 Hz, bm_lewis 135 vs 91 Hz).

**Result.** With weight 0.5, dev text loss rose to **2.56** (vs 1.54), F0 RMSE to
41.0 Hz (vs 39.4), and the reference-F0 term itself remained high (0.94). The
target speaker's teacher F0 and the reference-clip F0 statistics conflict under
the existing teacher-forced loss; the run was stopped at 1,050 steps and is not
selected. If revisited, use a much smaller weight, apply it to means over a
batch or after teacher-forced training, and calibrate against paired reference
F0 rather than raw pyin statistics.

## 4. Real-speaker external probe — the synthetic result does not transfer

Full report: [REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md); artifacts under
`results/real_speaker_probe/`. LibriTTS-R dev.clean (CC BY 4.0), **6 unseen real
speakers** (3 M / 3 F), 20 held-out sentences each, a single clean ~7 s
reference, using the **Phase-1 compact ONNX bundle** (the Phase-2 speaker-loss
bundle was not re-probed on real speakers). Synthetic Kokoro control used the
same runtime, single reference and sentences.

| Metric (real primary, 6×20) | Generated | Real same-speaker anchor | Real cross-voice floor |
|---|---:|---:|---:|
| ECAPA target-vs-ref per-clip / centroid | **0.201 / 0.217** | 0.676 / 0.821 | 0.141 |
| WavLM target-vs-ref per-clip / centroid | 0.828 / 0.836 | 0.950 / 0.975 | 0.662 |
| ECAPA normalized identity (0 = cross, 1 = anchor) | **0.076 per-clip / 0.108 centroid** | — | — |
| WavLM normalized identity | 0.670 / 0.693 | — | — |
| faster-whisper large-v3 WER / CER | **0.95% / 0.29%** | real anchor floor 2.24% / 0.7% | — |
| UTMOS22-strong / UTMOSv2 | **4.365 / 3.414** | 4.269 / 3.256 | — |
| HNR 2–4k | 2.38 dB | 3.57 dB | — |
| Duration ratio (generated/real anchor) | 1.184 | — | — |

**Reading.** The prototype is intelligible and natural-sounding on real speech
(WER below the real-speech ASR floor, UTMOS above the real anchors), but it does
**not** clone the real speakers: under ECAPA, generated-vs-reference similarity
is only 0.06 above the cross-voice floor (normalized 0.076; generated same-vs-
cross AUC 0.61, EER 36%; 1.7% of clips calibrated P(same) > 0.5); 23% exceed the
real EER threshold vs 6% of cross pairs. WavLM is much less discriminative and
looks more favourable (normalized .67; 18% P(same)>0.5), but its own real anchor
gap is still far above the generated gap. The synthetic ECAPA normalized
identity is .235 per clip vs .076 on real speakers — **synthetic Kokoro control
overstates real cloning capability**. Reference robustness is poor: ECAPA
normalized is ≤0 for every condition (clean ~7 s, 3 s, 10 s, 10/5 dB AWGN,
competing speaker), and noisy refs drop the raw score to .06–.07.

This is a stronger negative result than the synthetic numbers suggest. Any
future claim of zero-shot cloning must be made on real unseen speakers, not
Kokoro voices.

**Phase-2 real-speaker check (new).** The speaker-consistency bundle was also
run on the same 6 real speakers / 20 sentences / single references
(`results/real_speaker_probe_phase2/`; addendum in
[REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md)). ECAPA gen-vs-ref per-clip
**0.199** (vs Phase-1 0.201), normalized **0.073** (vs 0.076), AUC 0.621 (0.610),
EER 35.8% (35.8%). Per-speaker changes are mixed (3752 .007→.037, 2803
.026→.039; 5895 .243→.225, 1988 .376→.350). WavLM shows a small gain
(.828→.837 per clip; normalized .670→.694; AUC .782→.802) but remains the less
discriminative encoder. **The synthetic gain does not transfer to real
speakers** — it is synthetic-manifold adaptation. Real-speaker identity remains
the binding gap.

## 5. Voice-design prototype (E5) — template captions only

Full report: [VOICE_DESIGN_PROTOTYPE.md](VOICE_DESIGN_PROTOTYPE.md); code under
`src/paradee_voice/design.py`, `scripts/design_*.py`, `modal_design.py`; data
under `results/design/`.

- **Corpus:** 1012 template captions / 885 unique texts over the 28 voices
  (gender/accent metadata + measured F0 register/range, articulation rate,
  energy, spectral tilt), five template families for training and `flowing`
  held out entirely; plus 2856 synthetic attribute-grid captions (train-speaker
  mixtures only).
- **Model:** compact `TextStyleEncoder` variant (677,843 params) with
  conditional Gaussian over a selected direct 290-d rich-feature target
  (PCA-32 arm close: dev attr acc .561 vs .582), auxiliary attribute head and
  KL. Selected on dev only.
- **Feature-level results (no synthesis):** dev+test seen-template attribute
  composite **0.65** (gender/register strongest, range/timbre weakest);
  held-out `flowing` phrasing drops to **0.32**; feature paraphrase consistency
  .818; conditional-mean ECAPA cosine to target .64 train vs .41 dev/test;
  nearest train speaker equals intended target for 47% of train captions
  (partial retrieval); seed spread ECAPA .307, F0 std 14.4 Hz.
- **Audio evaluation is incomplete due to the timebox** and must not be used
  for claims; feature-level evidence is the delivered result. Even at feature
  level this is an attribute-conditioned sampler over 20 speakers, **not**
  free-form natural-language voice design: held-out phrasing generalisation is
  weak, accent is metadata only, pace is structurally uncontrolled, and there
  is no human evaluation or real-speaker test.

## 6. Conclusions and next gates

1. The binding limit is **not** the size of the style vector alone: adding
   per-block capacity with 20 speakers overfits. Scale *real* speaker diversity
   (≥100–500 speakers) and/or add a strong speaker prior before widening.
2. **Speaker-consistency supervision works** and should become standard in the
   decoder objective, combined with a held-out independent encoder (WavLM/CAM++)
   to avoid gaming ECAPA.
3. Naturalness/intelligibility are already competitive; identity remains the
   gap. Target for a usable cloner: ECAPA target-vs-reference (independent
   encoder) within ~0.1 of the teacher anchor, EER < 10% on speaker-disjoint
   pairs, and a listening test — none of which is met yet.
4. **Synthetic-only evaluation is not sufficient.** The real probe shows the
   Phase-1 cloner is near chance on real speakers under ECAPA; real-speaker
   training/domain adaptation and paired real-speaker anchors are required
   before claiming progress. The Phase-2 speaker-loss bundle must be re-probed
   on real speakers.
5. Next experiments: per-block bank + ≥100 real speakers; speaker-loss weight
   sweep and full-utterance variant; multi-vector reference *sequence* with
   attention; real-speaker fine-tuning / domain adaptation; then E5–E8.
