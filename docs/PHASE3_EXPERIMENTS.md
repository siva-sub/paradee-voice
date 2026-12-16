# Phase-3 experiments — real-speaker domain gap: diagnosis and first adaptation

**Status:** 2026-12-16 (complete for this phase; negative/mixed results are final). Companion docs:
[PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md),
[REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md),
[PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md),
[BENCHMARKS.md](BENCHMARKS.md).

Phase 2 ended with a strong warning: the continuous prototype is intelligible
and natural on real unseen speakers (WER 0.95%, UTMOS22 4.365) but ECAPA
target-vs-reference identity was only .201 per clip on six LibriTTS-R speakers
(real same-speaker anchor .676, cross-voice floor .141; normalized identity
.076), and the synthetic speaker-consistency gain did not transfer (Phase-2
bundle: .199 / .073). Phase 3 asks why, and whether conditioning-side adaptation
can move real identity.

## 1. Is the compact encoder to blame? (E7a)

We re-ran the six real references through the **teacher ECAPA + 98-descriptor**
conditioning path (the exact feature distribution used to train the adapters)
instead of the compact log-mel encoder; PyTorch Phase-2 model, same 20 heldout
sentences, single clean reference (`scripts/real_feature_probe.py`, report
`results/real_feature_probe_report.json`).

| Real speakers (6×20) | Compact ONNX (Phase-2) | Teacher ECAPA + descriptors (PyTorch) |
|---|---:|---:|
| ECAPA gen-vs-ref per clip | 0.199 | **0.184** |
| ECAPA gen-vs-other-refs | 0.139 | 0.140 |
| ECAPA AUC / EER | 0.621 / 35.8% | 0.616 / 42.2% |
| WavLM gen-vs-ref per clip | 0.837 | 0.777 |

**Answer: no.** Replacing the compact encoder with in-domain teacher ECAPA
features does not improve real identity (it is slightly worse). The failure is
in the **conditioning/core mapping from real speech to the synthetic style
space**, not solely in the compact encoder. A compact-encoder-only fix is
therefore not sufficient.

## 2. How far out of distribution are real reference features? (E7b)

`scripts/real_feature_ood.py`, `results/real_feature_ood.json`: compare real
reference features to the 100 synthetic training reference features used to fit
the adapters.

| Speaker | Nearest synthetic train voice (ECAPA cos) | ECAPA z-norm | Descriptor mean |z| / max |z| |
|---|---|---:|---:|---:|
| 3752 | af_heart (.199) | 16.9 | 1.41 / 4.77 |
| 2803 | af_nova (.148) | 17.0 | 0.96 / 3.22 |
| 2086 | am_puck (.273) | 16.0 | 0.89 / 3.22 |
| 2035 | af_sky (.276) | 15.6 | 1.42 / 5.46 |
| 5895 | af_nova (.290) | 16.1 | 1.66 / 5.06 |
| 1988 | af_alloy (.284) | 16.5 | 1.57 / 5.58 |
| user `siva` | af_sky (.109) | 17.1 | 3.61 / 8.55 |

Real speakers are 2–3× more distant from the nearest synthetic voice than
synthetic held-out voices typically are; the user's recording is the most
out-of-distribution (compressed dynamics / high RMS: log-mel std z = −8.55).
The ECAPA block is ~16–17 standard deviations from the synthetic mean in
L2 norm. Distribution shift is real, though E7a shows that feeding
in-distribution teacher features does not by itself solve identity.

## 3. Can the frozen core represent real speakers at all? (E7c, oracle)

`scripts/real_oracle_probe.py` optimises **only** the native style vectors
(32-d text + 16-d decoder) for each real reference against ECAPA identity +
F0-stat consistency, with the full core frozen; 200 steps, two initialisations.
This is an oracle upper bound (per-speaker optimisation, not a cloning method),
and it is compared with two zero-shot baselines: nearest synthetic voice style
retrieval, and the current continuous model.

| Speaker | Real anchor (ECAPA) | Current compact ONNX | Nearest-synth retrieval | Oracle (nearest init) | Oracle (mean init) |
|---|---:|---:|---:|---:|---:|
| 3752 | .676 | .037 | .121 | .263 | **.452** |
| 2803 | .562 | .039 | .150 | .309 | .310 |
| 2086 | .790 | .342 | .316 | .468 | **.496** |
| 2035 | .800 | .204 | .271 | .597 | **.617** |
| 5895 | .675 | .225 | .335 | .360 | **.408** |
| 1988 | .511 | .350 | .341 | .525 | **.529** |
| user `siva` | .612 (anchors) | −.034…+.014 | .057 | **.270** | .245 |

**Findings.** (i) The frozen core *can* represent real speakers substantially
better than the current model: oracle reaches .45–.62 on five of six LibriTTS
speakers (vs .04–.35 current) and .27 on the user's voice (vs ≈0 current).
(ii) The native style space is still a ceiling: anchors are .51–.80. (iii) The
zero-shot nearest-synthetic retrieval is much weaker than the oracle, so the
gap is largely in **mapping real reference features to styles**. This justifies
training a real-reference mapper.

## 4. The user's own voice (consented private test)

See [PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md). Summary: 65 s recording of
the user's own voice; 7.45 s reference (and a 7.5 s alternate); 15 same-speaker
anchor segments (ECAPA anchor same .612/.597); 20 heldout sentences. Current
Phase-1 and Phase-2 compact ONNX bundles reach ECAPA generated-vs-reference
**−.018…+.014** (normalized −.06…+.08; cross-voice floor ≈.015), i.e. **no
identity transfer**. WavLM generated-vs-reference .57–.69 against a LibriTTS
cross floor of .68. The outputs are intelligible generic voices (UTMOS22 4.347, UTMOSv2 3.440,
WER 1.14%), not the user's timbre. Oracle style optimisation for this voice
reaches .270, so capacity exists but is not accessible from the reference
features by the current model. Compact-bank retrieval reaches .062, the mapper
−.008, and RMS+descriptor clipping −.020; none is a usable clone.

## 5. Real-reference residual mapper (E7d)

**Setup.** A ~150k residual MLP maps compact-encoder + descriptor features to a
48-d style delta on top of the frozen Phase-2 adapters (`scripts/train_real_mapper.py`).
Core and adapters are frozen; only the mapper is trained, with ECAPA
speaker-consistency loss (against the clean-reference embedding), F0-stat
consistency and a small delta penalty (bounded residual, input noise). Two runs:
(i) 5 LibriTTS-R train speakers; (ii) 17 real train speakers (5 original + 12
extra LibriTTS-R dev.clean speakers extracted from shards 2/3:
1462, 174, 1993, 2277, 2428, 251, 3853, 5338, 5694, 6241, 6345, 8297). Validation
is the held-out real speaker **2086** and the user's voice **siva** (never
trained on).

**Result: negative — the mapper overfits training speakers and does not
generalise to unseen real speakers.** With 17 train speakers, base validation
(no mapper) ECAPA was .359 (2086) / −.055 (siva). During training the
training-fit speakers improved strongly (e.g. 2035 .204→.462, 3752 .037→.107,
5895 .225→.323), but the held-out validation speakers did not:

| Step | 2086 (unseen) | siva (unseen) |
|---:|---:|---:|
| base (no mapper) | **.359** | −.055 |
| 100 | .134 | −.050 |
| 200 | .089 | −.080 |
| 300 | .193 | −.033 |
| 400 (best val mean) | .205 | −.016 |
| 500 | .210 | −.022 |
| 600 | .198 | −.057 |

Best-val checkpoint (step 400) scores **.205 on unseen 2086** (worse than base
.359) and **−.017 on the user's voice** (vs −.055 base; still at the floor).
The 5-speaker run was even less stable (val collapsed at step 100). The mapper
is therefore **not selected**; the 17-speaker data extraction and code are kept
for future regularisation/oracle-supervised mapping.

**Why it failed / what next.** With 17 identities and a 290-d OOD reference
feature, ECAPA-loss training can memorise per-speaker style offsets instead of
learning a feature→style transfer function. Options: (a) more real speakers
(hundreds); (b) supervise the mapper against oracle styles rather than through
the vocoder; (c) make the reference encoder real-domain (train compact encoder
on real speech with ECAPA targets) and map in a better-conditioned space;
(d) real-audio decoder training. Retrieval and simple feature-domain corrections
are evaluated next.

## 5b. Simple reference-feature corrections (E7e)

`scripts/real_feature_variants.py` tests cheap, training-free fixes on the same
7 references (4 eval sentences each; ECAPA macro over 6 LibriTTS speakers +
the user voice): RMS-normalising the reference to 0.06 and/or clipping
descriptor z-scores to ±2/±3 before the adapters.

| Variant | ECAPA macro (6 real + user) | User `siva` | WavLM macro |
|---|---:|---:|---:|
| raw features | .164 | −.062 | .805 |
| RMS-normalised ref | .163 | −.048 | .815 |
| descriptor clip ±2 | .169 | −.036 | .819 |
| normalise + clip ±2 | .166 | −.020 | .822 |
| descriptor clip ±3 | .167 | −.034 | .819 |

Descriptor clipping and reference loudness normalisation give a small,
consistent nudge, mainly for the user's compressed recording (−.062 → −.020),
but identity remains at the floor. **Not a solution**; useful as a cheap
preprocessing safety step in a future pipeline. (Different eval-sentence counts
mean these absolute values should not be compared directly with the 20-sentence
probe numbers.)

## 5c. Zero-shot retrieval baseline (E7f)

`scripts/real_retrieval_mapper_eval.py` builds a bank of synthetic train-voice
compact features (28 train voices; mean of 5 references), retrieves the top-k
voices for each real reference and synthesises from the (softmax-weighted)
retrieved feature vector. Seven references × 4 eval sentences; base = the same
model fed the real compact feature. Teacher-ECAPA retrieval (used in the oracle
table) is not available offline because it needs the VoxCeleb encoder; this
bank uses the shippable compact encoder.

| Method | ECAPA macro (6 real + user) | User `siva` | WavLM macro |
|---|---:|---:|---:|
| base (real feature → adapters) | .163 | −.057 | .806 |
| retrieval, ECAPA-embedding k=1 / k=3 / k=5 | .155 / .162 / .150 | .062 / .062 / .059 | — |
| retrieval, full feature cosine k=1 / k=3 / k=5 | .162 / **.168** / .164 | −.038 / −.041 / −.033 | — |
| retrieval, descriptors-only k=1 / k=3 / k=5 | .089 / .108 / .102 | −.024 / −.054 / −.059 | — |
| trained residual mapper (best val) | .230 (fits 5 train speakers; hurts unseen 2086) | −.008 | .841 |

**Reading.** Compact-feature retrieval does **not** beat the base model on the
six real speakers (ECAPA k=3: .162 vs base .163; full-feature k=3: .168). It
does lift the user's voice from −.057 to **.062** (ECAPA k=3), because the
retrieved synthetic voice is at least a generic voice rather than a collapsed
one, but .062 is still far below the .612 same-speaker anchor and below the
oracle .270. The teacher-ECAPA retrieval baseline used in the oracle table
(mean .256 over 6 real speakers) is better but requires a 20M VoxCeleb encoder
that cannot be shipped. No retrieval/mapper variant is selected.

## 5d. Phase-4 follow-up (real-audio training)

The real-audio training pipeline built next is documented in
[PHASE4_EXPERIMENTS.md](PHASE4_EXPERIMENTS.md). It produced a clear negative
result: real-audio fine-tuning of the text and/or decoder on ~20 min from 15
speakers destroyed intelligibility (WER 46–153%, UTMOS22 1.2–1.6) and did not
clone the user's voice. The Phase-2 base model remains the only usable system.

## 6. What would actually close the gap

- A conditioning mapper can at best approach the oracle ceiling; the oracle
  itself is .27–.62 on real speakers (anchors .51–.80), so the native 32+16-d
  style space remains a capacity ceiling for real voices.
- Real-speaker training (not synthetic-only) and/or more native style capacity
  is required for a usable cloner. Real-audio teacher extraction is the next
  major engineering step; intermediate options are real-domain style-bank
  retrieval + mapper, and a real-domain speaker encoder trained on real speech.
- Synthetic-only metrics must never again be the primary cloning evidence.
