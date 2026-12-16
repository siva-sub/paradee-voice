# Paradee Voice — Deliverables and Status (Phase 1)

This index maps the requested deliverables A–F to concrete files and records
what is complete, what is partial, and what is not yet demonstrated. All
evidence paths are relative to `paradee_voice/`.

## A. Research report — complete

- **[RESEARCH.md](RESEARCH.md)** — synthesis: source-code analysis, literature
  and architecture comparison, teacher/dataset candidates, licensing,
  feasibility, risks, recommended experiments.
- Detailed reports:
  - [research/KOKORO_CLONING_ECOSYSTEM.md](research/KOKORO_CLONING_ECOSYSTEM.md)
  - [research/COMPACT_TTS_AND_SPEAKER_ENCODERS.md](research/COMPACT_TTS_AND_SPEAKER_ENCODERS.md)
  - [research/EXPRESSIVE_VOICE_DESIGN_TTS.md](research/EXPRESSIVE_VOICE_DESIGN_TTS.md)
  - [research/DATASETS_TEACHERS_EVAL_LICENSING.md](research/DATASETS_TEACHERS_EVAL_LICENSING.md)
  - [research/PRIOR_PROJECT_LESSONS.md](research/PRIOR_PROJECT_LESSONS.md)
- Supporting evidence: cloned sources under `vendor/research/`, voicepack
  analysis, source-line references, licensing tables.

## B. Architecture design — complete

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — exact upstream tensor shapes and
  parameter counts, conditioning map, why identity is split across halves,
  recommended architecture (A + compact front ends), alternatives A/B/C,
  flows for enrolment/cloning/design/direction/events, export, risks.
- **Parameter counts (measured):** core 7,884,786; rich adapters ~300k;
  compact encoder 578,273; description encoder 644,352; projected total ~9.35M.
- **Deployed sizes (measured):** synthesis int8 8.798 MB + compact encoder
  int8 0.591 MB = **9.389 MB**; fp32 35.991 MB + 2.315 MB. Description encoder
  and full English package size not yet measured/exported.

## C. Experimental roadmap — complete

- **[PHASE7_OWN_FINETUNE.md](PHASE7_OWN_FINETUNE.md)** — our own fine-tuned
  Pocket TTS 7m on 628 LCV train voices; clones at near-official quality, not
  from scratch; checkpoint private.
- **[PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md)** — working real-speaker
  cloning path via Kyutai Pocket TTS small models on our harness; user's voice
  partially cloned (private; larger-baseline + 15 s ref ≈.563 normalized).
- **[LITERATURE_REVIEW_REAL_CLONING.md](LITERATURE_REVIEW_REAL_CLONING.md)** —
  what makes small zero-shot cloning work, datasets, ranked next steps.
- **[PHASE5_LCV.md](PHASE5_LCV.md)** — LibriVox Character Voices assessment,
  449-reader reader-disjoint corpus, baseline (ECAPA .095 / normalized .015;
  WER 1.38%, UTMOS22 4.335) and real-training negative result at 30× scale.
- **[PHASE4_EXPERIMENTS.md](PHASE4_EXPERIMENTS.md)** — real-audio training
  pipeline (Whisper/G2P alignment, F0/N extraction, compact features) and its
  negative result (all real-decoder variants destroy intelligibility).
- **[PHASE3_EXPERIMENTS.md](PHASE3_EXPERIMENTS.md)** — real-speaker
  domain-gap diagnosis (encoder vs conditioning), oracle style capacity,
  real-reference mapper, and the user's own-voice test.
- **[PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md)** — consented test on the
  user's own voice (current bundles do not clone it).
- **[PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md)** — per-block multi-vector
  style bank (negative), ECAPA speaker-consistency loss (positive, modest),
  reference-F0 loss (negative), and next gates.
- **[REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md)** — real LibriTTS-R
  external-validity probe on the offline bundle (see file for status).
- **[VOICE_DESIGN_PROTOTYPE.md](VOICE_DESIGN_PROTOTYPE.md)** — preliminary
  template-caption voice-design prototype (see file for status).
- **[EXPERIMENTAL_ROADMAP.md](EXPERIMENTAL_ROADMAP.md)** — hypotheses H1–H6,
  E0–E10 arms, datasets, compute, metrics, gates, checkpoint selection,
  rollback, what would change the plan.
- Detailed acceptance gates in
  [research/DATASETS_TEACHERS_EVAL_LICENSING.md](research/DATASETS_TEACHERS_EVAL_LICENSING.md) §3.

## D. Implementations — implemented; some prototype-only

| Item | File(s) | Status |
|---|---|---|
| Continuous explicit-style synthesis | `src/paradee_voice/models.py` | implemented, tested shapes |
| Reference/feature adapters | `src/paradee_voice/models.py`, `scripts/train_continuous_text.py`, `scripts/train_continuous_vhead.py` | trained; pilot evaluated |
| Compact reference encoder | `src/paradee_voice/models.py`, `scripts/train_compact_encoder.py`, exported `encoder_int8.onnx` | trained, exported; geometry limited |
| Voice-design conditioner | `src/paradee_voice/models.py` (`TextStyleEncoder`), data/training plan | architecture + zero-shot shape test only; **not trained** |
| Direction / emotion conditioner | architecture only ([ARCHITECTURE.md](ARCHITECTURE.md) §5.4) | **not implemented/trained** |
| Inline tag parser | `src/paradee_voice/tags.py`, `tests/test_tags.py` | implemented; strict capability checks |
| Voice save/load | `src/paradee_voice/voice.py` | implemented; JSON, no pickle |
| Unified API + CLI | `src/paradee_voice/api.py`, `__main__.py` | baseline and continuous clone paths work; design/direction reject explicitly |
| ONNX runtime (continuous) | `src/paradee_voice/continuous_runtime.py`, `mel.py`, `speaker_features.py` | implemented and exercised end-to-end locally |
| Data prep | `scripts/gen_corpus.py`, `gen_blends.py`, `revise_split.py`, `precompute_features.py`, `compute_descriptors.py`, `prepare_encoder_data.py` | implemented; corpora generated |
| Teacher generation | `scripts/gen_corpus.py`, `gen_blends.py`, `probe_oracle.py` | matched Kokoro-28 corpus + oracle cache |
| Training scripts | `scripts/train_continuous_text.py`, `train_continuous_vhead.py`, `train_compact_encoder.py` | run on Modal |
| Evaluation | `src/paradee_voice/eval_metrics.py`, `scripts/eval_suite.py`, `eval_baseline.py`, `eval_continuous.py`, `eval_generated.py`, `modal_eval.py` | baseline complete; pilot ECAPA/acoustic complete; UTMOS/WER on pilot pending |
| Export / quantisation | `scripts/export_continuous.py`, `export_encoder.py`; upstream scripts in `vendor/paradee` | continuous graphs exported; int8 verified for length and encoder cosine |
| Unit/integration tests | `tests/` | 21/21 pass on Modal; 15 local parser/voice/API tests pass |

## E. Evidence — substantial baseline + pilot; gaps listed

| Evidence | Location |
|---|---|
| Baseline 800-clip audit (UTMOS, WER/CER, ECAPA/WavLM anchors, HNR, F0, duration, stochasticity) | [BASELINE_EVALUATION.md](BASELINE_EVALUATION.md), `results/baseline_eval/` |
| Baseline ONNX size/speed report | `results/baseline_v13/onnx_af_heart/baseline_report.json` |
| Style/identity probes | `results/probe_style_report.json`, `results/probe_style_samples/` |
| Oracle capacity + adapter analyses | `results/probe_oracle_report_new.json`, `results/probe_oracle_multi2_report.json`, `results/oracle_adapter_analysis_corrected.json` |
| Continuous pilot (corrected split) | `results/eval_corrected_report.json`, audio on volume `/data/runs/pilot_eval_corrected/` |
| Phase-2 speaker-consistency arm | `results/eval_spk_report.json`, `results/pilot_eval_spk_eval_report.json`, `models/continuous_spk/`, `samples/phase2/` |
| Phase-2 compact ONNX check | `results/onnx_pilot_spk_eval_report.json`, `results/onnx_pilot_spk/` |
| Real-speaker external probe | [REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md), `results/real_speaker_probe/` |
| Phase-3 real-domain diagnosis/adaptation | [PHASE3_EXPERIMENTS.md](PHASE3_EXPERIMENTS.md), `results/real_feature_probe_report.json`, `results/real_feature_ood.json`, `results/real_oracle_probe_report.json`, `results/real_mapper2_report.json`, `results/real_retrieval_eval/` |
| User's own-voice test | [PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md), `results/private_voice/`, `samples/private_voice/` |
| Phase-4 real-audio training | [PHASE4_EXPERIMENTS.md](PHASE4_EXPERIMENTS.md), `/data/corpus/real_pilot`, `results/train_*_real.log`, `results/real_audio_metrics*.json` |
| Phase-5 LCV benchmark/training | [PHASE5_LCV.md](PHASE5_LCV.md), `results/evidence/lcv/`, `scripts/*lcv*.py`, `/data/corpus/lcv_real` |
| Phase-6 Pocket TTS working clone | [PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md), `samples/pocket_tts/`, `run_pocket_demo.py`, `results/eval_pocket_*_report.json` |
| Phase-7 own fine-tune | [PHASE7_OWN_FINETUNE.md](PHASE7_OWN_FINETUNE.md), `configs/pocket_ours_7m.yaml`, `scripts/build_pocket_lcv_manifest.py`, `results/evidence/pocket_ours/` |
| Phase-2 real-speaker re-check | Addendum in [REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md), `results/real_speaker_probe_phase2/`, `results/real_speaker_probe_phase2_identity_report.json` |
| Voice-design prototype | [VOICE_DESIGN_PROTOTYPE.md](VOICE_DESIGN_PROTOTYPE.md), `results/design/` |
| Phase-2 negative arms | multi-style and reference-F0 logs in `results/train_*_ms.log`, `results/train_text_f0ref*.log`, [PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md) |
| 20 vs 40 speaker / style mapping ablations | [ABLATION_RESULTS.md](ABLATION_RESULTS.md), `results/style_mapping_*`, `results/eval_dev_*` |
| Compact ONNX end-to-end pilot | `results/onnx_pilot/` (160 WAVs + refs + manifest), `results/eval_generated.log` |
| Phase-2 compact ONNX pilot | `results/onnx_pilot_spk/` (80 test WAVs + refs + manifest), `results/onnx_pilot_spk_eval_report.json` |
| Exported ONNX artifacts | `models/continuous_pilot/`, `models/encoder/` |
| Runtime demo outputs | `results/runtime_test/` (`clone_hello.wav`, `clone_tags.wav`, `af_bella.paradee`) |
| Training curves/logs | `results/train_*.log`, verbatim logs on volume |
| Tests | `results/pytest.log` (21 passed on Modal), local pytest 15 passed |
| Failure examples / negative results | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), [ABLATION_RESULTS.md](ABLATION_RESULTS.md) |

**Not yet present:** human MOS/blind listening, UTMOS/WER for pilot audio,
real-speaker evaluation (Phase-1b), voice-design/direction/emotion/event
experiments, streaming/TTFA, browser/mobile benchmarks, design encoder export,
full English package size audit.

## F. Research documentation — complete for Phase 1

`docs/RESEARCH.md`, `ARCHITECTURE.md`, `TRAINING_STRATEGY.md`,
`EXPERIMENT_LOG.md`, `ABLATION_RESULTS.md`, `BENCHMARKS.md`,
`EXPERIMENTAL_ROADMAP.md`, `BASELINE_EVALUATION.md`, `LICENSING.md`,
`KNOWN_LIMITATIONS.md`, `MULTILINGUAL_PORTING.md`, `DELIVERABLES.md`, and
`docs/research/*`.

## Success-criteria status (honest)

| Criterion | Status |
|---|---|
| Genuine unseen-speaker zero-shot cloning | **Not met** (synthetic Phase-2 test 0.495 per-clip vs cross-voice 0.200, teacher 0.918; real speakers ECAPA normalized identity 0.076, near chance; user's own voice ECAPA ≈0 vs anchor .612; frozen oracle .469 real / .270 user; Phase-4 real-audio fine-tuning destroyed intelligibility) |
| Reference-free NL voice design | **Not met** (E5 prototype: 1012 template captions + 677k encoder; feature-level seen-template attr acc .65, held-out phrasing .32; audio eval incomplete by timebox; template/20-speaker sampler, not free-form) |
| Reproducible synthetic speaker creation | **Partial** (design encoder architecture only; one-to-many sampling designed, not validated) |
| Voice direction preserving identity | **Not implemented** |
| Meaningful expressive speech / inline emotion | **Not implemented** (parser strict; unsupported tags rejected) |
| Paralinguistic events | **Not implemented** (head controls identified; no event data/training) |
| Competitive intelligibility/naturalness | Baseline **yes** (UTMOS22 4.254, WER 2.66%); pilot **not yet measured** |
| Fully offline inference | **Yes** for baseline and compact continuous prototype (current best `models/continuous_spk/`) |
| Compact deployment footprint | **Yes measured** 9.389 MB int8 core+encoder; full package audit pending |
| Efficient CPU inference | **Yes baseline** ~20× one thread locally / 26.5× synthesis in quiet Modal container; enrolment latency target missed |
| Reproducible training/evaluation | **Yes** (scripts, seeds, manifests, reports; checkpoints on volume) |
| Credible path to Tamil/Hokkien | **Design + prior lessons documented**; not executed |

The project has delivered a rigorous research/architecture foundation, a
reproduced baseline, a working offline prototype, and clear experimental
evidence that the native 32+16-d style bottleneck — not rendering or export —
is the next thing to solve.
