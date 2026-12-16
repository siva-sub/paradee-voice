# Paradee Voice — Known Limitations

Status: Phase-1 (research pilot). This list is deliberately conservative; it
will be updated as experiments complete. Do not claim a capability that appears
under "Not yet demonstrated".

## 0. Latest (16 Dec 2026) — compact control and multilingual status

- **v2 intonation/emphasis is WITHDRAWN** (`docs/COMPACT_INTONATION_V2.md`):
  echoey/breaking down from phase-vocoder time-stretch + WORLD F0 resynthesis
  (UTMOS22 1.2–1.8 vs base 4.0–4.45). **v3 clean fix**
  (`docs/COMPACT_INTONATION_V3.md`): no time-stretch, no F0 resynthesis; base
  speed + voice/rate/energy/whisper + energy-only emphasis; UTMOS22 within
  ±0.18 of base and ASR clean on 12 held-out cases. No F0 contour changes;
  voice design is 4-voice catalogue; base TTS still not retrained; no human
  MOS; no learned emotion/events. Literature:
  `LITERATURE_PROSODY_EDITING_ARTIFACTS.md`; durable fix is in-model per-frame
  F0/N/emphasis training.
- **Compact direction/design prototype** (`docs/COMPACT_VOICE_CONTROL.md`):
  our 8M English ONNX base + a 0.54M controller trained from scratch (8.43M
  params, 10.56 MB). It only controls **prosody** (pitch/pace/energy/whisper)
  and **4-voice catalogue selection**; it does **not** generate new timbres,
  does not match Breeze TTS 2 free-form design, and has no human MOS. Raw
  controller MAE: pitch 3.1 st, rate 0.48 w/s, energy 3.0 dB (design, n=11);
  direction pitch 8.1 st (n=2). Whisper large-v3 found 11/11 design and 7/7
  direction/demo outputs intelligible; the light Singaporean-auntie design
  degraded. Calibrated demo renders blend learned controls with keyword priors.
- **Breeze TTS 2 / OmniVoice** are reference-only (3.5B / 0.6B; too big for
  8–12M/≤12 MB). No Breeze/OmniVoice weights are shipped; no OmniVoice LoRA was
  trained. Breeze samples are research/non-commercial; OmniVoice samples are
  CC-BY-NC.
- **New-language from-scratch TTS is not done yet:** Mandarin (Kokoro-82M-v1.1-zh
  teacher, clean), Cantonese (teacher chain), Singlish/Manglish (consent/teacher)
  remain planned; see `docs/MULTILINGUAL_TRAINING_PLAN.md`.
- **Voice direction/design training at the TTS level** (typed emotion/event rows,
  caption→48-d style encoder, acoustic event gating) is not trained; literature
  and a staged plan are in `docs/LITERATURE_VOICE_DIRECTION_EXPRESSION.md` and
  `docs/LITERATURE_VOICE_DESIGN.md`.

## 1. Current status (what is genuinely supported)

- Upstream Paradee-8M v1.3 is preserved unmodified and runs offline from the
  released int8/fp32 ONNX graphs (8.463 MB / 34.78 MB) on CPU. Eight fixed
  voices, four languages, no reference audio or natural-language control.
- Analysis probes establish:
  - speaker identity is split between text-side (32-d) and decoder-side (16-d)
    style vectors; both affect perceived identity;
  - the native style space can fit the released voices and, with limitations,
    some unseen voices (see experiment log);
  - continuous conditioning can be added without modifying the architecture.
- A matched 28-voice Kokoro-84M pilot corpus, reference-feature pipeline,
  style adapters and compact encoder/design modules are implemented.
- The Phase-1 pilot is a **synthetic-speaker architecture test**. It is not a
  product and does not yet demonstrate real-speaker zero-shot cloning.
- Corrected-split pilot result: continuous conditioning reaches test ECAPA
  target-vs-reference **0.443 per clip** (centroid 0.483) vs cross-voice floor
  0.168 and teacher 0.916; dev 0.218. Frozen-core oracle capacity is 0.456 test
  / 0.185 dev. The model therefore partially transfers identity but is not a
  usable cloner; the native 32+16-d style capacity is the main bottleneck.
- Offline ONNX path works: synthesis int8 8.80 MB + compact encoder int8
  0.59 MB; compact ONNX pilot gets ECAPA 0.328 centroid / 0.302 per clip.
- 40-speaker synthetic-blend arm worsened teacher-forced dev losses (text 1.81 vs 1.54) but modestly improved dev ECAPA (centroid .258 vs .239); mixed, not selected, not tested on test.
- Phase-2 speaker-consistency loss is the current best pilot: test ECAPA .540
  centroid / .495 per clip (dev .277/.252), cross floor .200, teacher .918;
  independent harness ECAPA same .369 / cross .183, WavLM .842/.648; UTMOS22
  4.392, UTMOSv2 3.451, WER 1.04%. Still far from a usable cloner; synthetic
  speakers only until the real-speaker probe is read.
- Per-block multi-vector style conditioning (10 text + 5 decoder slots, 400-d
  style) overfit 20 speakers (dev text loss 1.88 vs 1.54; dev mel 1.32 vs 1.21)
  and was rejected. Reference-F0 consistency loss was also negative (dev loss
  2.56). More real speaker diversity/regularisation is required before widening
  conditioning.
- **Real-speaker external probe (Phase-1 bundle, 6 unseen LibriTTS-R speakers,
  single ~7 s reference):** ECAPA generated-vs-ref .201 per-clip / .217
  centroid vs real same-speaker anchor .676/.821 and cross floor .141
  (normalized identity .076 vs synthetic control .235); WavLM .828 vs anchor
  .950 (normalized .670); WER 0.95% (real anchor floor 2.24%); UTMOS22 4.365,
  UTMOSv2 3.414; HNR 2.38 dB (anchor 3.57); duration ratio 1.184. The
  prototype is intelligible/natural on real speech but **does not clone real
  speakers**; synthetic Kokoro metrics overstate identity. The Phase-2
  speaker-loss bundle was re-probed on the same real speakers: ECAPA .199 per
  clip / normalized .073 (vs Phase-1 .201 / .076), WavLM .837 / .694 (vs .828 /
  .670). The synthetic speaker-loss gain does **not** transfer to real speakers.
  Real-speaker
  clones from LibriTTS-R are research-only (readers did not explicitly consent
  to cloning) and must not be released or attributed.
- **Phase-3 real-domain diagnosis:** replacing the compact encoder with teacher
  ECAPA features did not improve real identity (.184 vs .199), so the compact
  encoder is not the primary cause. Real reference features are 16–17 ECAPA
  standard deviations from the synthetic training distribution. With the core
  frozen, oracle style optimisation reaches .31–.62 on five of six LibriTTS
  speakers and .27 on the user's voice (current model .04–.35 and ≈0), while
  nearest-synthetic retrieval reaches .12–.34 / .06. The frozen core can
  partially represent real speakers; mapping real reference features to the
  right styles is unsolved. A residual mapper trained on 17 real speakers
  overfit and hurt the held-out real speaker (.205 vs .359 base); compact-bank
  retrieval, RMS/descriptor corrections and the mapper did not move the user's
  voice off the floor (.062 / −.020 / −.008 vs anchor .612).
- **The user's own voice is not cloned by the current system.** On the 65 s
  consented recording, ECAPA generated-vs-reference is −.034…+.014 (anchor
  .612); the oracle reaches .270. Raw audio and clones are private research
  artifacts (`results/private_voice`, `samples/private_voice`) and must not be
  released. The 7.45 s reference is strongly OOD (compressed dynamics).
- **Phase-4 real-audio training is a negative result.** A real corpus of 15
  train speakers / 240 utterances (~20 min), approximate Whisper-word/G2P
  alignment, audio-derived F0/N and compact features was built and used to
  fine-tune text and/or decoder from Phase-2. Every real-decoder variant
  destroyed intelligibility (WER **46–153%**, UTMOS22 **1.2–1.6** vs base
  1.14%/4.42 on the same speakers); text-only adaptation degraded WER to
  11.7–14.9% (ECAPA macro .152 vs base .133; unusable). ECAPA could rise (v1 macro .178 vs base
  .133) while audio was garbage — identity metrics alone are misleading. The
  user's voice was not improved (best real-trained user ECAPA +0.017, WER
  123%). Real-trained checkpoints are experimental under `/data/runs/real_*`
  and are **not** shipped; Phase-2 `models/continuous_spk` remains the best
  usable model.
- Why Phase-4 failed: source-filter decoder capacity/data mismatch (20 min,
  15 speakers), coarse word-level alignment/heuristic F0/N (text dev F0 RMSE
  67–86 Hz, N loss 3.7–4.2), and train/inference conditioning mismatch. Real
  cloning requires hours/hundreds of speakers, phoneme-level forced alignment,
  consistent/joint training, and WER/UTMOS gates; possibly a larger decoder or
  a permitted real-cloning teacher.
- **Consented publication:** the project owner's 7.45 s/15.15 s reference clips
  and reference-vs-clone comparison are published at their explicit request in
  `samples/user_voice/`; the full raw recording remains private. Do not
  impersonate or reuse the voice; research preview, non-commercial; removal on
  request.
- **A working cloning path exists, but not in our 8M package.** External Kyutai
  Pocket TTS small models (`english_larger-baseline/7m/2m_2026-10`, MIT code, CC-BY-4.0
  gated weights) clone real speakers on our harness: LCV ECAPA normalized
  .570/.531/.377 (base .015), real-speaker macro .852/.821/.665 (base .002),
  and the user's voice .510/.415/.154 (base −.038; ≈.563/.493 with 15.15 s ref).
  Quality is lower than base (LCV WER 5.75–7.36% vs 1.38%; UTMOS22 3.60–4.20 vs
  4.34; real WER 4.3–8.0%; UTMOS22 3.7–4.3), reference/output quality matters,
  and the user's clone is partial. Pocket TTS is **not** our 8M ONNX model:
  weights are 45–107 MB fp32 (total params 11.7–27.9M incl. Mimi codec),
  PyTorch CPU runtime, official weights gated and **not redistributed**; only
  the 2m total size (11.7M) is near our parameter budget and it is the weakest
  cloner. A compressed/ONNX 2m–7m build or in-house port remains future work.
  See [PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md).
- **Our own fine-tuned cloning checkpoint (Phase-7) works but is a fine-tune,
  not from scratch.** Fine-tuning official Pocket TTS 7m on 628 LCV train voices
  / 2.32 h for 1000 steps (best step 250) gives real cloning: LCV ECAPA .451 /
  normalized .521, real macro .520 / .768, user .277 / .406, WER 4.0–6.0%,
  UTMOS22 4.12–4.22 — comparable to official 7m (.459/.531; .548/.821;
  .282/.415) but not better; larger Pocket baseline (historical) remains the best identity model and
  our 8M ONNX package still does not clone. The checkpoint is a derivative of
  gated CC-BY-4.0 Pocket TTS weights, 64 MB fp32 / 16.6M total params, private/
  experimental and not redistributed. From-scratch training needs ~400k steps
  on ~2000 h (days on one L4, ~17 h on an H100); 2.32 h is insufficient to beat
  the official model. See [PHASE7_OWN_FINETUNE.md](PHASE7_OWN_FINETUNE.md).
- **Phase-5 LCV scale test (449 readers / 2.32 h) is also negative.** On 60
  unseen LibriVox Character Voices readers the Phase-2 baseline is intelligible
  and natural (UTMOS22 4.335, WER 1.38%) but identity is near chance (ECAPA
  .095 vs real anchor .791; normalized .015). Real text fine-tuning moves
  identity slightly (normalized .035; cross-dataset .002→.059) but degrades WER
  to 5.86% and UTMOS22 to 3.465; frozen-core adapters degrade quality without
  identity gain. Every real-decoder variant collapses intelligibility (WER
  100–102%, UTMOS22 1.27–1.31), even with 30× the speakers and 7× the audio of
  Phase 4. The user's voice was not improved (best LCV text ECAPA −.015 vs
  anchor .612). LCV-trained checkpoints are experimental and not shipped. See
  [PHASE5_LCV.md](PHASE5_LCV.md).
- The LCV dataset (3,713 voices; 3,300 CC0 + 413 CC-BY) is high-quality reference
  data but one clip per voice and approximate alignment; its card forbids
  impersonating readers. We used only the CC0 subset and publish no raw clips
  or real-reader clones.
- No human listening or MOS; naturalness claims rely on UTMOS22/UTMOSv2, which
  are English-centric predictors, not listeners. Int8 ONNX remains stochastic
  (unseeded RandomNormalLike; waveform cosine ~.946 between draws).
- Baseline audit reproduced upstream quality (UTMOS22 4.254, large-v3 WER
  2.66%) but HNR is 2.71 dB vs teacher 3.06 dB — the upstream 3.9 dB claim was
  not reproduced.

## 2. Not yet demonstrated

| Capability | Status | Why / what is needed |
|---|---|---|
| Real unseen-speaker zero-shot cloning | Not yet demonstrated | Trained/tested on 28 synthetic Kokoro voices; real speakers (LibriTTS-R/VCTK/consented) and teacher alignment needed (Phase-1b). |
| Free-text voice design | Prototype/planned | Description encoder architecture exists; semantic mapping needs many speakers/paraphrases and held-out evaluation. 28 voices and template captions are insufficient for a Breeze-level claim. |
| One-to-many seed diversity | Planned | Sampling code exists; diversity/consistency not yet validated. |
| Voice direction / emotion | Not implemented | Needs paired same-speaker multi-style data, identity-preserving losses and evaluation; parser acceptance is not evidence. |
| Inline emotion spans | Not implemented | Parser planned; learned span conditioners require E6. |
| Paralinguistic events (laugh, sigh, cough, …) | Not implemented | Head has the right controls (noise/burst/pulse) but no acoustic event supervision; E8 required. |
| Multilingual TTS | Not part of Phase 1 | Port only after English gates; Tamil/Hokkien need teacher/data/G2P work. |
| Streaming / TTFA | Not implemented | Current synthesis is non-streaming; can be added frame-wise after core validation. |
| Browser/mobile demo | Not implemented | Browser demo planned after export/quantisation; model size target only projected. |
| Human MOS / blind listening | Not performed | Automated proxies and diagnostics only in Phase 1; listening is a release gate. |

## 3. Scientific and technical limitations

1. **Pilot speakers are synthetic.** Kokoro voicepacks are model artefacts, not
   people. They provide clean matched supervision but do not test real accent,
   recording conditions, channel noise, or speaker consent issues.
2. **Small speaker count (20 train).** The user's pilot target is 30–50 train
   speakers. Twenty voices are enough to detect large architecture failures but
   not to claim robust generalisation. More speakers are the first scaling step.
3. **Corpus size and licence.** Phase-1a is ~4.5 h and uses WikiText-derived
   prompts (research-only, CC BY-SA/GFDL). Release models require clean prompts
   and preferably more data.
4. **Oracle encoder is not shippable.** The ECAPA-TDNN used for the pilot has
   20.8M parameters and VoxCeleb training provenance. It is a research encoder;
   only the compact distilled encoder can ship, and its training data must be
   clean.
5. **Style capacity is unproven.** 32-d text + 16-d decoder vectors may be too
   small for broad speaker/prosody coverage. Oracle-style and dimension-sweep
   experiments determine this; multi-vector conditioning is a fallback.
6. **Identity is not cleanly disentangled.** Text style carries pitch/register
   and some identity; decoder style carries timbre and some identity. Direction
   that changes F0 or spectral envelope can drift identity unless trained with
   identity constraints.
7. **One-to-many design is hard.** A description does not uniquely specify a
   voice; models can collapse to a "house voice". Cluster diversity and
   paraphrase consistency must be measured, not assumed.
8. **Teacher bias and errors propagate.** Kokoro's low-grade voices and
   model-specific pronunciations are learned by the student. Teacher quality
   must be audited per utterance.
9. **Emotion/events are entangled with identity and recording quality.** No
   event classifier is used at inference in reviewed systems; event support
   requires acoustic supervision, position labels and dedicated metrics.
10. **ASR/UTMOS/SECS are proxies.** Whisper WER is sensitive to normalisation and
    language; UTMOS is English-biased; ECAPA cosine is encoder-specific and
    sensitive to pitch. Raw scores are not comparable across encoders or
    languages. Anchors and multiple encoders are required.
11. **ONNX student output is stochastic.** The source-filter head draws noise, so
    repeated runs differ; baseline and pilot comparisons must pin seeds or
    average multiple draws. Small single-draw gaps are not interpretable.
12. **CPU speed is hardware-dependent.** The upstream 62× claim was measured on
    an M4 Pro; our host measured ~20× int8 on one CPU thread. Report exact
    hardware, thread count and model; do not compare across hosts.
13. **No emotional/expressive data in Phase 1.** Direction, emotion and events
    are roadmap items; no tag/emotion claims are valid yet.
14. **Hokkien has no clean commercial teacher/dataset.** The published Hokkien
    work inherits NC restrictions; treat it as research preview until clean data
    or commissioned recordings exist.

## 4. Evaluation caveats

- Speaker similarity: report the encoder name/version, anchors (teacher,
  same/different speaker), reference length, and calibration; do not use a
  single universal cosine threshold. Real-real and teacher anchors are not
  interchangeable with synthetic Kokoro anchors.
- WER/CER: use one ASR and one normalisation for all systems; include teacher
  and baseline; paired bootstrap; inspect worst cases. Short clips are noisy.
- UTMOS/NISQA: report versions and treat as relative proxies; do not use for
  Tamil/Hokkien without local validation.
- Listening: none has been performed in Phase 1. Audio samples are supplied as
  evidence to inspect, not as proof of MOS.
- Stochasticity: pin seeds for PyTorch; for ONNX, repeat draws and report
  variance. Our baseline determinism check is in `BASELINE_EVALUATION.md`.

## 5. Licence / governance limitations

- Breeze TTS 2, OmniVoice, F5-TTS, Spark-TTS, Fish Speech, IndexTTS2 and
  MERaLiON-Hokkien are research/non-commercial or otherwise restricted; they
  are not used to train redistributable checkpoints.
- VoxCeleb/CN-Celeb-trained encoders (including the pilot ECAPA and most
  public speaker verifiers) are evaluation/research only and must not be shipped
  as product components without a licence/data review.
- LibriTTS/VCTK/Common Voice do not document consent for voice cloning; Rasa
  Tamil does. Any real-speaker cloning requires consent and disclosure.
- Kokoro voices are public model artefacts; publishing clones of them could
  still raise voice-likeness/identity concerns. Phase-1 samples are research
  evidence only.
- eSpeak NG (GPL-3.0) is avoided in the English inference path; any use is
  training/evaluation only.

## 6. What would change these limitations

1. Phase-1b real-speaker evaluation with consented data and a matched teacher.
2. Scaling to ≥40 train speakers + held-out real speakers.
3. A working compact encoder with verified SECS/EER and small size.
4. Description→latent training on many speakers/paraphrases with held-out
   compositional prompts and diversity metrics.
5. Direction/event data generation and training with identity/event gates.
6. Human blind listening and release-level legal review.

Until then, the honest summary is: **a fast, compact baseline plus a validated
conditioning interface and a small synthetic-speaker pilot; not yet a
zero-shot, designable, emotional voice system.**
