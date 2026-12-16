# Phase-5 — LibriVox Character Voices at 449-speaker scale (negative result, dataset validated)

**Status:** 2026-12-16. Companion docs: [PHASE4_EXPERIMENTS.md](PHASE4_EXPERIMENTS.md),
[PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md), [BENCHMARKS.md](BENCHMARKS.md),
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

After Phase 4 failed with 15 speakers / 20 min, the user pointed to
[`RPGForgeAI/librivox-character-voices`](https://huggingface.co/datasets/RPGForgeAI/librivox-character-voices):
3,713 reference clips (5–30 s, 18.8 h, mono 24 kHz) with exact transcripts,
gender/age/delivery/pitch/style metadata, and **3,300 CC0 LibriVox dramatic
readings** (plus 305 LibriTTS-R + 108 VCTK CC-BY 4.0). Phase 5 asked whether
**data scale** was the blocker: we built a reader-disjoint real corpus at
**449 training readers / 629 target utterances (2.32 h)** and tested text-side,
decoder-side and student-consistent real fine-tuning. The answer is a clear
**no for this architecture/alignment/objective**: real-audio fine-tuning still
destroys intelligibility, and the baseline remains a natural generic TTS, not a
cloner.

## 1. Dataset assessment and licensing

- **Size:** 3,713 voices, 18.8 h, mean 18.2 s; 1,858 male / 1,855 female;
  2,082 acted / 1,631 read; 762 credited readers; 252 books.
- **Licences per clip:** 3,300 LibriVox drama = **CC0 1.0**; 305 LibriTTS-R +
  108 VCTK = **CC BY 4.0**. The CC0 subset is suitable for a clean research
  track; CC-BY needs attribution. We used **only CC0** in this phase and do not
  redistribute the clips.
- **Ethics:** the dataset card asks users **not to impersonate the individual
  readers**; the voices are intended for characters/R&D. Our models are research
  previews, not impersonation tools; no real-reader clones are published.
- **Suitability:** high for *reference* audio and evaluation; one clip per
  voice limits multi-utterance per-speaker training. We split each clip into a
  **disjoint reference span (first 6 s)** and **target span (remaining speech,
  ~8–20 s, different words)**, which yields one real reference→target pair per
  character voice. Reader-disjoint train/dev/test prevents voice leakage.

## 2. Reader-disjoint subset and corpus

Selection (`scripts/select_lcv.py`, seed 1234): CC0, `duration_s ≥ 16`,
readers shuffled, **70/15/15 % by reader**, up to 2 clips/reader (one per gender
where possible):

| Split | Readers | Selected clips | Prepared voices | Prepared targets | Target audio | Mean target |
|---|---:|---:|---:|---:|---:|---:|
| train | 449 | 654 | 629 | 629 | 2.32 h | 13.27 s |
| dev | 96 | 137 | 132 | 132 | 0.49 h | 13.46 s |
| test | 97 | 135 | 127 | 127 | 0.47 h | 13.44 s |
| total | 642 | 926 | **888** | **888** | **3.29 h** | 13.4 s |

Preparation (`scripts/prepare_lcv_corpus.py`, 6 parallel shards, merged by
`scripts/merge_lcv_shards.py`): Whisper large-v3 word timestamps on the full
clip; metadata transcript aligned via SequenceMatcher; target span starts at the
first word after 6 s; Kokoro G2P tokens allocated at 40 fps; F0 (pyin) and N
(log-RMS mapped to teacher N) at 80 Hz; content target `t_en` from the Kokoro
text encoder; real audio target; compact-encoder+descriptor reference features.
A `PilotCorpus` guard drops rows with `len(ids) > 512` (2 rows exceeded the
text-side 512 positions). `scripts/lcv_repair.py` found and fixed **12 NaN
descriptor values** (in 12 of 888 refs) that otherwise poisoned feature
normalisation; no target audio/F0/N/t_en NaNs were found. Two rows with >512
tokens were skipped by the condition builder as well.

Ablation size vs Phase 4: **449 vs 15 training readers** (30×) and **2.32 h vs
~0.3 h** target audio (~7×), with real within-recording anchors.

## 3. Baseline on 60 unseen LCV readers (Phase-2 model)

Reference = first 6 s of the test clip; real anchor = the target span (same
reader, different words); generated = 5 heldout probe sentences per voice.
Identity uses ECAPA and WavLM; WER/UTMOS use 20 voices × 5 sentences.

| Metric | Baseline Phase-2 |
|---|---:|
| ECAPA gen-vs-ref (per clip) | **.095** |
| ECAPA cross-voice floor | .058 |
| ECAPA real anchor (same reader) | **.791** |
| ECAPA normalized identity | **.015** (near chance) |
| WavLM gen-vs-ref / anchor | .761 / .972 |
| WavLM normalized identity | .429 |
| UTMOS22 / UTMOSv2 | **4.335 / 3.386** |
| large-v3 WER / CER | **1.38% / 0.88%** |
| F0 mean / HNR 2–4 kHz | 168.4 Hz / 2.67 dB |

Subgroups (ECAPA normalized): female .012, male .026; acted .025, read .014;
adult .030 (n=31), young .082 (n=13), old −.031 (n=11), child −.096 (n=5).
The baseline is **natural and intelligible across character voices** (UTMOS22
4.34, WER 1.38%) but its generated voice is essentially unrelated to the
reference: real-speaker cloning is not happening, consistently across gender,
delivery and age. This generalises the 6-speaker Phase-3 probe (normalized
.076) to 60 voices (normalized .015; per-voice normalized quartiles −.092…+.117,
so individual voices vary widely around chance).

## 4. Text-side real fine-tuning on LCV

Phase-2 text model; 3000 steps, bs16, real dev = 132 voices / 96 readers:

| Text model | dev loss | dur MAE | F0 RMSE | N loss |
|---|---:|---:|---:|---:|
| Phase-2 base (zero-shot on LCV) | 5.860 | 1.824 | 110.7 Hz | 4.104 |
| LCV full, step 1000 (**selected**) | **5.066** | **1.034** | 107.6 Hz | 3.789 |
| LCV full, step 2000 | 5.336 | 1.021 | 116.4 Hz | 4.026 |
| LCV full, step 3000 | 5.421 | 1.020 | 116.9 Hz | 4.116 |
| LCV frozen-core + adapter (1500) | **4.953** | 1.384 | **89.4 Hz** | **3.508** |

Real LCV training strongly improves **duration** and **N** on held-out readers,
but F0 remains poor (RMSE 89–117 Hz) and both variants overfit the 449 training
readers after ~1000–1500 steps. Frozen-core adapters generalise F0/N better
(89.4 Hz) at the cost of durations.

Full pipeline (base decoder + LCV text), 60 LCV test voices and 20-voice
quality; cross-dataset = 6 LibriTTS-R speakers + 2 extra + user `siva`:

| Model | LCV ECAPA / norm | LCV WavLM / norm | LCV UTMOS22 | LCV WER | cross ECAPA / norm | user ECAPA | real 2086 WER / UTMOS22 | user WER / UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase-2 base | .095 / .015 | .761 / .429 | 4.335 | 1.38% | .133 / .002 | −.038 | 1.14% / 4.418 | 0.86% / 4.361 |
| LCV text full (step1000) + base decoder | **.107 / .035** | **.776 / .460** | 3.465 | 5.86% | **.161 / .059** | −.015 | 12.29% / 2.918 | 7.14% / 3.611 |
| LCV text frozen-core (1500) + base decoder | .082 / −.002 | .748 / .382 | 2.829 | 4.43% | .145 / .022 | −.004 | 16.0% / 1.499 | 8.57% / 3.162 |

Text-side adaptation gives the **largest real identity movement so far**
(LCV full: normalized .015→.035; cross-dataset .002→.059; user −.038→−.015), but
it is small and costs heavily in quality (WER ×4–10, UTMOS −0.9 to −2.3).
The frozen-core variant preserves less quality than expected and does not
improve LCV identity. **No variant is usable.**

## 5. Decoder-side real fine-tuning on LCV

Training from the Phase-2 decoder on 629 real targets, 5000 steps, bs8,
speaker-consistency loss 0.2; dev = 132 voices:

| Decoder | dev mel | full dev mel | notes |
|---|---:|---:|---|
| Phase-2 (teacher-forced real, initial) | 3.65* | — | pre-training diagnostic |
| LCV teacher-real (`lcv_vhead`) | **1.922** | **1.814** | best at 5000; Phase-4 was 2.175/1.855 |
| LCV student-consistent (`lcv_vhead_cond`) | 3.233 | 2.552 | conditioning from LCV text side |

Evaluation (60 LCV test voices; quality 20 voices, or 10 for v1c):

| Model (text + decoder) | LCV ECAPA / norm | LCV WavLM / norm | UTMOS22 | UTMOSv2 | WER | CER |
|---|---:|---:|---:|---:|---:|---:|
| Phase-2 base | .095 / .015 | .761 / .429 | 4.335 | 3.386 | 1.38% | 0.88% |
| A: base text + LCV teacher-real decoder | .068 / −.023 | .610 / .007 | 1.314 | 1.263 | **101.5%** | 61.3% |
| v1: LCV text + LCV teacher-real decoder | .069 / −.020 | .601 / −.026 | 1.272 | 1.054 | **100.4%** | 94.0% |
| v1c: LCV text + LCV student-consistent decoder | .040 / −.062 | .551 / −.166 | 1.301 | 1.598 | **100.0%** | 99.2% |

**All real-audio decoder variants collapse intelligibility**, now at 449
speakers (30× Phase-4's speakers) and 2.32 h target audio. Teacher-forced
conditioning (A/v1) and student-consistent conditioning (v1c) both fail. The
decoder dev mel improved (1.81 full mel) yet inference audio transcribes as
nonsense; the WER/UTMOS gates again override misleading ECAPA movement (here
identity even falls). Phase-4's 15-speaker failure was **not just data scale**.

## 6. Why it still fails (current evidence)

1. **The source-filter decoder does not reconstruct real speech** even with
   2.3 h / 449 speakers; dev mel falls from 3.65 to 1.81, but teacher-forced
   real conditioning and student conditioning both produce unintelligible
   audio at inference. The Kokoro-manifold decoder cannot be moved to arbitrary
   LibriVox character speech by this objective/data volume.
2. **Alignment is still approximate.** Word-level Whisper timestamps + uniform
   per-word phoneme allocation remain coarse; with dramatic delivery,
   overlapping speech tags and accent/age variation, frame-level content
   alignment is noisy.
3. **F0/energy targets and prediction remain weak.** Text dev F0 RMSE is
   89–117 Hz; N loss 3.5–4.1. Real F0/energy affect source/noise strongly; the
   decoder learns from targets the text side cannot reproduce at inference.
4. **Text-only adaptation trades identity for quality.** It moves real identity
   least badly, but WER/UTMOS degrade well before identity approaches usable
   levels; frozen-core adapters do not preserve intelligibility.
5. **The real identity ceiling is structural.** Even Phase-3 per-speaker oracle
   styles (with the frozen decoder) only reached .31–.62; this family may be
   unable to represent arbitrary unseen voices without a stronger
   encoder/decoder or a real-cloning teacher.

## 7. What would be needed next

- **Exact phoneme-level forced alignment** (MFA or a CTC forced aligner) and
  better F0/energy targets (model-based, voiced/unvoiced-aware), validated
  against held-out frame errors.
- **A decoder that can fit real speech**: larger capacity and/or a stronger
  waveform head (flow-matching/CTC-guided), or a permitted real-cloning teacher
  (e.g. Qwen3-TTS/CosyVoice3) to provide matched audio-token/prosody targets.
- **Joint / consistent training** with the text side in the loop and **synthetic
  replay**, so intelligibility is preserved while identity moves.
- **Better adaptation objectives**: e.g. speaker-encoder retrieval or
  direct reference conditioning in the decoder (cross-attention), rather than
  collapsing a 290-d vector into 16-d style; retain reference detail.
- **WER/UTMOS/listening gates every checkpoint**; never accept ECAPA alone.
- LCV metadata (gender/age/delivery/pitch/style/description) is a good fit for
  future **voice design / direction / emotion** work (Phase E5), subject to the
  no-impersonation condition.

## 8. Artifacts and reproduction

- Dataset: https://huggingface.co/datasets/RPGForgeAI/librivox-character-voices
  (CC0 LibriVox drama; CC BY 4.0 LibriTTS-R/VCTK; not redistributed here).
- Scripts: `scripts/select_lcv.py`, `lcv_download.py`, `prepare_lcv_corpus.py`,
  `merge_lcv_shards.py`, `lcv_repair.py`, `eval_lcv.py`, `lcv_metrics.py`;
  Modal stages `lcv_download`, `lcv_prepare`, `lcv_merge`, `lcv_repair`,
  `eval_lcv`, `lcv_metrics`.
- Corpus: `/data/corpus/lcv_real` (888 voices; train/dev/test 629/132/127),
  shards under `/data/corpus/lcv_shards`; selection
  `results/lcv/selection.json` and `results/lcv/metadata.jsonl`.
- Checkpoints (experimental; **not shipped**): `/data/runs/lcv_text_clean`,
  `lcv_text_frozen`, `lcv_vhead`, `lcv_vhead_cond`.
- Evidence: `results/evidence/lcv/` (identity reports, quality metrics,
  baseline; per-voice reports). All clips/generated audio remain on the private
  Modal volume; only aggregate reports and synthetic samples are published.
- Not published / not shipped: LCV raw clips, generated real-reader clones,
  LCV-trained checkpoints, user's private voice.
