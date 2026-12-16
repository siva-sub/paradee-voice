# Paradee Voice — Experiment Log

Chronological record of Phase-1 actions, exact commands, artifacts, metrics and
negative results. All times are Asia/Singapore, 15 Dec 2026 unless noted.
Artifacts live on the Modal volume `paradee-voice` under `/data` and are
mirrored in `results/` where useful. No test-speaker metric was used for model
selection.

## 0. Environment

- Workspace: `/home/siva/tamil tts/paradee_voice`; host: AMD Ryzen 7 6800H, 16
  logical CPUs, 14 GiB RAM, no usable local GPU (NVML driver mismatch).
- Modal: L4 for corpus/probes/encoder/eval, A10G for text/decoder training;
  Python 3.12, torch 2.15.0+cu132, kokoro 0.9.4, transformers 5.27.1,
  speechbrain 1.1.2, onnxruntime 1.32.0.
- Local: lightweight `.venv` (Python 3.12.11) with onnxruntime, soundfile,
  librosa, pytest and upstream `paradee` editable install for offline baseline
  API/G2P.
- Upstream source: `vendor/paradee` (cloned 2026-12-15); artifacts:
  `assets/paradee_v13/` (config, ONNX fp32/int8, PyTorch text/decoder).

## 1. Baseline audit (E0)

### 1.1 Upstream source and architecture

Read `student.py`, `vhead.py`, `student_decoder.py`, `train_text.py`,
`train_vhead.py`, `train_decoder.py`, `export_paradee_v1_1.py`,
`export_paradee_v1_2.py`, `gen_teacher.py`, `common.py`, `tts.py`, `g2p.py`,
`kokoro/modules.py`, `kokoro/istftnet.py`, `kokoro/model.py`.

Exact parameter counts (`--stage inspect`):
- TextStudent 8 voices: **4,232,052** (bert 846,080; bert_encoder 49,344;
  predictor 2,162,740; text_encoder 812,160; asr_proj 361,472; style 8×32=256).
- VDecoder: **3,652,734** (encode 751,944; decode 1,877,738; F0/N conv 10;
  asr_res 32,896; head 990,018; style 8×16=128).
- Total **7,884,786**. Upstream README's 7,884,594 is the 4-voice v1.1/v1.2
  count; v1.3 adds 192 style parameters.

Conditioning map confirmed in code: Kokoro `ref_s = voicepack[T-3]`;
`ref_s[:,128:]` conditions predictor (duration, F0, N), `ref_s[:,:128]`
conditions decoder. Paradee replaces these with constant learned rows
(text 32-d, decoder 16-d). No reference encoder, no length bundle, no direction
or event inputs.

### 1.2 ONNX timing / size (`scripts/baseline_onnx.py`)

200 held-out English sentences (`training/data/heldout_200.jsonl`), af_heart,
one CPU thread, local host:

| Model | bytes | MB | cold load | audio s | synth s | RTF | ×RT | latency p50/p95 ms | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `paradee_int8.onnx` | 8,462,503 | 8.463 | 0.285 s | 1363.25 | 68.55 | 0.0503 | 19.9× | 286 / 623 | 724 MB |
| `paradee.onnx` | 34,780,211 | 34.780 | 0.674 s | 1361.55 | 84.16 | 0.0618 | 16.2× | 258 / 477 | 906 MB |

- Graph inputs `input_ids`, `speed`, `voice`; output `waveform`.
- Upstream reports ~62× on M4 Pro; our host is slower. Do not compare across
  hardware.
- Longer 4-voice timing in `results/baseline_eval/generation_timing.json`
  (af_heart 20.2×, bf_isabella 24.1×, am_puck 24.5×, bm_fable 25.2×).
- ONNX is stochastic: af_heart repeat draw waveform cosine mean 0.946 (min
  0.928), lengths match 200/200. Report repeats or pin seeds.

Full baseline audit (800 clips, 4 English voices, `EVAL` job 11:47–12:19):
UTMOS22-strong **4.254**, UTMOSv2 **3.353**, faster-whisper large-v3 WER
**2.66%** / CER **0.93%**, HNR 2–4k **2.71 dB** vs teacher 3.06 dB. Upstream
card quality is reproduced (Δ UTMOS ≤0.03, Δ WER ≤0.2 pp); the upstream 3.9 dB
HNR claim is **not** reproduced. ECAPA student self anchors .922/.207 (gap
.715); WavLM .988/.663 (gap .325); student-vs-teacher gap retention .94/.97.
All details, CIs, stochasticity and protocol caveats:
[BASELINE_EVALUATION.md](BASELINE_EVALUATION.md); `results/baseline_eval/`
holds 800 WAVs, teacher refs, `eval/report.json`, `baseline_tables.md` and
stage caches.

## 2. Style-space probe (`scripts/probe_style.py`, `--stage probe_style`)

Question: where do identity/timbre/prosody live in Kokoro and Paradee 1.3?
Report: `results/probe_style_report.json`; samples: `results/probe_style_samples/`.

### 2.1 Kokoro length-indexed voicepacks (28 English voices, rows 10–500)

| Property | Timbre `[0:128]` | Prosody `[128:256]` |
|---|---|---|
| Between-voice variance | **67.0%** | **14.2%** |
| Within-voice length variance | **33.0%** | **85.8%** |
| PCA top-8 explained (voice means) | 74.2% | 75.1% |
| Pairwise distance vs ECAPA audio distance | r=0.445 | r=0.435 |

- Including short rows (10–500) inflates timbre length variance; rows ≥50 are
  near-invariant (see research/KOKORO_CLONING_ECOSYSTEM.md: 95% voice / 3.5%
  length for rows ≥50).
- Teacher ECAPA audio anchors: same voice cross-sentence **0.957**, different
  voices **0.282** (28 English voices; 2 probe sentences).
- So a constant timbre vector is plausible; a constant prosody vector discards
  explicit length conditioning.

### 2.2 Paradee 1.3 style tables

- Text style 8×32 norms 1.06–1.47; decoder style 8×16 norms 0.95–1.45.
- 8-point PCA: text top-5 96.3%, decoder top-5 97.1% (8 points cannot establish
  intrinsic dimension).
- Geometry correlation with teacher voicepack geometry (8 points, descriptive):
  text style vs teacher prosody r=0.67, vs teacher timbre r=0.46; decoder style
  vs teacher timbre r=0.26, vs teacher prosody r=0.44. Cross-half style geometry
  r=0.69. Teacher rows are not directly interchangeable with student styles.

### 2.3 Style-swap and interpolation

Full v1.3 voices on 5 held-out phoneme strings; ECAPA embeddings.

Student-vs-teacher same-voice: af_heart 0.886, bf_isabella 0.941, am_puck 0.928,
bm_fable 0.910, hf_alpha 0.721, hm_omega 0.732, ff_siwis 0.849, em_alex 0.596.
Full voice ECAPA matrix (8 voices) shows same-language/cross-gender structure
(max cross-voice 0.598 af_heart↔hf_alpha; bm_fable↔em_alex 0.485).

**Decoder interpolation, text fixed (af_heart→am_puck):** ECAPA→A moves
0.937→0.348, ECAPA→B 0.244→0.676, while F0 remains ~206→202 Hz and duration
constant. **Text interpolation, decoder fixed (af_heart→am_puck):** F0 moves
208.9→122.5 Hz, ECAPA→A 0.950→0.531, ECAPA→B 0.259→0.390, duration constant.
bf_isabella→bm_fable decoder interpolation: ECAPA→A 0.966→0.298, ECAPA→B
0.126→0.718, F0 ~206 unchanged. Text interpolation: F0 206.4→119.0 Hz,
ECAPA→A 0.959→0.757, ECAPA→B 0.121→0.344.

Swaps (text A + decoder B):
- af_heart text + bf_isabella decoder: ECAPA to full A 0.962, to full B 0.323;
  F0 202.6 Hz (A-like). Reverse: to full B 0.934, to A 0.359; F0 205.6.
- af_heart text + am_puck decoder: to full A 0.729, to B 0.358; F0 200.9 Hz.
  Reverse (am_puck text + af_heart decoder): to A 0.377, to B 0.517; F0 122.9.
- bm_fable text + am_puck decoder: to full A 0.404, to full B 0.921; F0 117.0.
  Reverse: to A 0.880, to B 0.384; F0 111.4.

**Interpretation:** both halves carry identity. Text style carries pitch
register/gender, rhythm and some timbre via F0/N; decoder style carries
spectral/timbre identity. Neither half is an identity-neutral prosody knob.
Full interpolation is smooth and monotone in the intended direction for both
halves. Any direction mechanism must anchor both s_text and s_dec.

## 3. Oracle style-capacity and adapter probe (`scripts/probe_oracle.py`)

Question: with the 1.3 core frozen, can its native 32+16 styles represent unseen
Kokoro speakers; can a reference→style adapter generalise from 20 train voices?

Design: 20 train / 4 dev / 4 test English voices (canonical split); 3 reference
clips and 6 target sentences per voice rendered by Kokoro on CPU; optimise only
two style vectors per voice (150 text steps, 250 decoder steps, nearest-release
init); evaluate full synthesis with ECAPA; fit ridge/MLP adapters from reference
features to oracle styles.

**Result (complete; split v2 labels).** Frozen 1.3 oracle ECAPA target-vs-ref:
base-1.3 voices in train **0.908**; other train voices **0.354**; dev (unseen)
**0.185**; test (unseen) **0.456** (teacher anchor ~0.96–0.97). A two-init
short probe did not materially change failures (dev 0.166, test 0.456).
Reason: many optimised styles are pushed far outside base norms (2.2–3.7) and
still have high mel loss; latent files show clear separation between base voices
(norms 1.3–1.8, mel ~0.64–0.71) and poorly fit voices. H1 rejected for frozen
1.3; E3 required. Full tables in [ABLATION_RESULTS.md](ABLATION_RESULTS.md) §3.
(Old v1 split placed base voices in dev/test; those numbers are labelled v1
everywhere and are not used for final claims.)

## 4. Corpus generation (`scripts/gen_corpus.py`)

- 28 English Kokoro voices; 20 train / 4 dev / 4 test (v2 corrected split;
  base 1.3 voices in train; only unseen voices in dev/test); 120 unique targets
  per train voice; 20 common heldout dev/test targets; 5 references per voice.
- One Kokoro forward pass per row, harmonic-source STFT on CPU, fixed seed.
- Output `/data/corpus/kokoro28/`: `voices/*.pt`, `refs/<voice>/ref_*.wav`,
  `meta.json`; 2,400 train + 160 dev/test targets; ~4.5 h audio.
- Reference features (`precompute_features.py`): ECAPA 192 + 4 stats → 196-d;
  `/data/corpus/kokoro28/ref_features.pt`.
- Descriptors (`compute_descriptors.py`): 98 acoustic descriptors (+ ECAPA) →
  290-d rich features; `/data/corpus/kokoro28/ref_descriptors.pt`.
- Blends (`gen_blends.py`): 20 train-only interpolated voicepacks ×120 targets,
  ~4 h audio; final corpus `/data/corpus/kokoro28_blends_v2/` (speaker
  augmentation; test/dev voices excluded; v1 directory is superseded).

## 5. Continuous-conditioning pilot (E2/E3)

### 5.1 Text side — 20 speakers, ECAPA+4 stats, core unfrozen

`scripts/train_continuous_text.py`, 6,000 steps, bs 32, core lr 1e-4, adapter
lr 5e-4, style dropout 5%, feature noise 1%, residual adapter around mean
English 1.3 voice. Checkpoint: `/data/runs/continuous_ecapa/last.pt`.

| step | train loss | train l_n | dev loss | dev l_n | dev dur MAE (frames) | dev F0 RMSE (Hz) |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | — | — | 1.7113 | 1.2428 | 0.550 | 33.08 |
| 2000 | — | — | 1.7001 | 1.2382 | 0.561 | 33.86 |
| 3000 | — | — | 1.6794 | 1.2187 | 0.563 | 33.80 |
| 4000 | — | — | 1.6775 | 1.2151 | 0.567 | 33.89 |
| 5000 | — | — | 1.6778 | 1.2152 | 0.568 | 34.07 |
| 6000 | ~0.34 | ~0.18 | 1.6926 | 1.2228 | 0.569 | 34.01 |

**Observation:** train loss ~0.34 vs dev ~1.68 → strong speaker overfitting at
20 train speakers. Duration/F0 errors on dev are large (0.57 frames, 34 Hz),
consistent with weak reference→style generalisation.

### 5.2 Text side — frozen core adapter-only arm

`--freeze-core 1`, 3,000 steps, bs 32, adapter lr 5e-4. Dev loss 1.78 (1k),
1.79 (2k), 1.78 (3k); dur MAE 0.59 frames; F0 RMSE 34.6 Hz. Not better than
full fine-tuning at this stage; both are limited by 20-speaker coverage.

### 5.3 Decoder side — 20 speakers, ECAPA+4 stats, core unfrozen

`scripts/train_continuous_vhead.py`, 8,000 clean steps, bs 16, seg 64,
fine-STFT, harm 2, mod 5. Checkpoint `/data/runs/continuous_ecapa_vhead/last.pt`.
Dev full-synthesis mel loss (teacher features, mean ref condition):
2.38 (1k) → 2.26 (2k) → 2.30 (3k) → 2.34 (5k) → 2.37 (8k); train batch mel
~0.70–0.80. Same overfitting signature: train far below dev.

### 5.4 End-to-end dev evaluation

**v1 (invalid split, superseded):** dev ECAPA target-vs-ref 0.326 per clip
(0.352 centroid) vs teacher 0.920–0.986; kNN style bank 0.353; adapter
overfit (train loss 0.34 vs dev 1.69; decoder train mel ~0.75 vs dev 2.37).

**Corrected split v2 (20 train speakers, rich features, 5k text + 8k clean
decoder steps):** test ECAPA target-vs-ref **0.483 centroid / 0.443 per clip**
(teacher 0.985/0.916; cross-voice floor 0.168); dev **0.239 / 0.218**. Per-voice
test: af_bella 0.442, am_fenrir 0.647, bf_emma 0.338, bm_george 0.506. HNR
2–4k test 2.12 dB vs teacher 2.36; duration ratio 0.887. Oracle test upper
bound 0.456; the model approaches it. See [ABLATION_RESULTS.md](ABLATION_RESULTS.md)
§5 and `results/eval_corrected_report.json`.

**Style mapping (corrected, rich features):** adapter test macro 0.444, kNN
style bank 0.468, ridge 0.285; dev adapter 0.218, kNN 0.252. kNN helps some
voices but not bf_emma; no mapping fixes the core/style capacity limit.

**40-speaker blend arm (20 real + 20 synthetic blends, corrected v2):** text dev
loss 1.809 vs 1.544 (20-speaker) and decoder dev mel 1.303 vs 1.213 (worse
teacher-forced losses), but dev ECAPA improved modestly: centroid **0.258** vs
0.239, per-clip **0.237** vs 0.218 (teacher 0.919; cross-voice 0.112; HNR 2.20;
duration ratio 0.840). Per-voice: af_nicole .344, am_michael .001, bf_alice
.546, bm_lewis .143. Mixed result; not evaluated on test and not selected. More
real speakers / wider conditioning are indicated, not more blends.

**Pilot naturalness/intelligibility (eval_suite, 160 clips):** UTMOS22 4.385,
UTMOSv2 3.442, faster-whisper large-v3 WER 1.07% [0.64,1.59] / CER 0.49%, HNR
2.12 dB; ECAPA same .326 vs cross .163 (AUC .782, EER 27.3%); WavLM same .833
vs .652 (AUC .801, EER 30.0%). 20 held-out sentences/voice, not comparable to
baseline 200-sentence WER; naturalness/intelligibility are high while cloning
remains weak.

**Compact encoder + ONNX path (E4/E9):** local end-to-end runtime cloned test
voices from a single reference clip and synthesised 20 heldout sentences per
voice with `encoder_int8.onnx` + `synthesis_int8.onnx`. Overall ECAPA
target-vs-ref 0.328 centroid / 0.302 per clip vs 0.361 / 0.331 for the
ECAPA-conditioned PyTorch pipeline; teacher 0.918; duration ratio 0.891; HNR
2.02 vs 2.36. Enrolment warm ~0.4–0.7 s, cold ~2.2 s; synthesis ~24× RT warm
on one CPU thread. Compact path retains most of the (weak) cloning signal and
works fully offline, but absolute cloning is far from usable and enrolment
latency misses the 100 ms target.

## 6. Compact encoder (E4)

- `prepare_encoder_data.py`: 2,700 clips; 16 kHz WAVs + ECAPA targets.
- `train_compact_encoder.py`: 0.58M log-mel encoder; 3,000 steps planned;
  ECAPA cosine loss + classification. Live progress: cosine ~0.90 at step 850
  (dev eval pending). Training data: train speakers only; dev/test held out.
- Deployment: ONNX export + runtime swap planned after satisfactory dev cosine.

## 7. Failures / negative results

- First `probe_style` run: `numpy` style vectors passed `.to(device)` → fixed.
- First `probe_oracle` runs: alignment frame/token dimension mix-up, `F`
  shadowing, LSTM backward in eval mode, frame-length mix-up, and nearest-init
  missing; all fixed. A targeted fast oracle job was accidentally stopped while
  killing a different app; full run continued.
- `gen_blends` first run used test voice `am_puck` in blend definitions; fixed
  to train-only pairs.
- `train_compact_encoder` initially read 2,700 WAVs sequentially over FUSE and
  stalled; switched to loading 28 corpus voice files, then several cache-key /
  RNG bugs; fixed. It now loads 2,700 waveforms in ~10 s.
- `eval_continuous` F0 key mismatch (`f0_mean_hz` vs `mean`) fixed.
- `train_vhead` was briefly launched twice into the same output directory,
  risking `last.pt` overwrite; stale app stopped and relaunched into
  `continuous_ecapa_vhead`. Text/decoder trainers use distinct dirs.

## 7b. Split correction and post-hoc fixes (after initial training)

- Oracle results exposed that the v1 split held out base-1.3 voices
  (`bf_isabella`, `am_puck`, `bm_fable`) in dev/test. Corrected v2 split keeps
  them in train and holds out only unseen voices (`corpus/kokoro28/split_v2.json`,
  `meta_v2.json`). Base train voices received 120 fresh targets; all dev/test
  voices read the same 20 heldout sentences.
- A bug in `revise_split.py` saved only train voice files; the four old-train
  voices moved to dev/test kept their old target files until
  `fix_eval_voices.py` corrected them (teacher-rendered 20 common heldout
  targets). This also caused the corrected encoder-data prep to see 23 train
  voices; encoder E4 numbers are therefore preliminary and need a clean rerun.
- `gen_blends` v1 used old train voices (some of which became dev/test) and was
  regenerated as `kokoro28_blends_v2` with new train-only pairs and fresh
  targets; `build_fresh_pool` ensures no text overlap.
- `export_encoder.py` failed ONNX export on `AdaptiveAvgPool2d` with dynamic
  time; replaced with `.mean(2)` (mathematically identical for frequency
  pooling); export then succeeded with cosine 1.0000.
- `eval_generated.py` had a teacher-audio path typo; fixed.
- `eval_continuous.py` F0/HNR extraction was initially slow under CPU load;
  HNR now reuses the F0 curve (one pyin call).

## 8. Decisions so far

1. Keep the source-filter core; do not replace with a latent LM.
2. Keep the native 32+16 style interface for the first continuous prototype;
   length basis and dimension widening are ablations.
3. Use matched teacher rows and a frozen speaker-disjoint split; no test
   selection.
4. Treat ECAPA as a research encoder; compact encoder is required for any
   shippable claim.
5. Initial 20-speaker continuous training overfits; richer acoustic descriptors
   and a corrected split were then tested (final pilot), and a 40-speaker
   (20 real + 20 blend) arm gave mixed results. See
   [EXPERIMENTAL_ROADMAP.md](EXPERIMENTAL_ROADMAP.md).
6. Do not claim direction/emotion/events/design until their own training and
   gates run; the parser/API reject unsupported tags.
7. Frozen native 32+16 style conditioning is the binding constraint for
   unseen-speaker similarity (oracle 0.456 test; continuous 0.443 per clip).
   Next architecture step is wider/multi-vector conditioning and/or a
   residual style path, not a larger waveform decoder.
8. The compact ONNX path works offline end-to-end (synthesis int8 8.798 MB,
   encoder int8 0.591 MB) but needs a faster descriptor/enrolment path and
   better identity capacity before any product claim.
9. Real speakers remain the critical missing validation; synthetic Kokoro
   voices are architecture-test devices only.

## 9. Phase-2 experiments (2026-12-15, after Phase-1 wrap)

- **E3b multi-vector/per-block style bank.** Implemented `MultiStyleAdapter` +
  per-block bank forwards (10 text slots ×32 + 5 decoder slots ×16 = 400 style
  dims), initialised from Phase-1 adapters; exact parity with Phase-1 forward
  verified (max abs diff 0.0 for dur/F0/N/asr/waveform). With 20 train
  speakers, dev losses regressed: text dev loss 1.882 at 1k (vs 1.557) and
  vhead dev mel 1.324/1.312/1.324 at 1k/2k/3k (vs 1.235/1.240/1.222); both runs
  stopped; not evaluated on test. Negative result: extra capacity overfits
  20 identities. Code: `models.MultiStyleAdapter`, `text_forward_with_bank`,
  `decode_with_bank`, `synth_with_banks`; flags `--multistyle`,
  `--init-adapters`; parity check `scripts/debug_bank.py`.
- **E3c speaker-consistency loss.** Added frozen SpeechBrain ECAPA cosine loss
  on generated 1.6 s segments vs mean reference ECAPA; weight 0.2, every 4
  steps after 500, 6,000 clean decoder steps from Phase-1, text fixed. Result:
  test ECAPA 0.540 centroid / 0.495 per-clip (vs 0.483/0.443), dev 0.277/0.252
  (vs 0.239/0.218), cross floor 0.200; every voice improved. Independent
  `eval_suite`: UTMOS22 4.392, UTMOSv2 3.451, WER 1.04%, ECAPA same .369/cross
  .183 (AUC .795), WavLM .842/.648 (AUC .816, EER 29.2%); HNR 2.16. Export
  `models/continuous_spk/synthesis_int8.onnx` (8.80 MB int8; 23.4× RT in
  shared-load export check). Positive, modest. Details
  [PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md).
- **E4c reference F0-stat loss.** Weight 0.5 on text side: dev loss 2.56, F0
  RMSE 41 Hz, reference-F0 term stuck at 0.94; stopped at 1,050 steps.
  Negative; teacher F0 and raw reference F0 conflict under the current loss.
- **Real-speaker probe (E6).** LibriTTS-R dev.clean, 6 unseen speakers (3M/3F),
  20 held-out sentences each, single ~7 s reference, Phase-1 compact ONNX
  bundle + synthetic control (694 clips evaluated). ECAPA: generated-vs-ref
  .201 per-clip / .217 centroid vs real anchor .676/.821 and cross floor .141
  (normalized .076); WavLM .828 / anchor .950 / floor .662 (normalized .670).
  WER 0.95%, UTMOS22 4.365, UTMOSv2 3.414, HNR 2.38 vs real anchor 3.57,
  duration ratio 1.184. Synthetic ECAPA normalized .235 vs real .076. **The
  synthetic identity result does not transfer to real speakers.** Full report
  [REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md).
- **Phase-2 real re-check.** The speaker-loss bundle on the same 6 real
  speakers: ECAPA .199 per-clip / normalized .073 (vs Phase-1 .201 / .076);
  WavLM .837 / normalized .694 (vs .828 / .670); per-speaker changes mixed.
  The synthetic ECAPA gain (0.443→0.495) does **not** transfer to real
  speakers; it is synthetic-manifold adaptation. Addendum in
  [REAL_SPEAKER_PROBE.md](REAL_SPEAKER_PROBE.md); artifacts
  `results/real_speaker_probe_phase2/`.
- **Voice-design prototype (E5).** 1012 template captions + 2856 synthetic
  attribute-grid captions; 677,843-param compact conditional-Gaussian encoder
  (direct 290-d target; PCA-32 close). Feature-level dev+test seen-template
  attribute composite .65, held-out `flowing` phrasing .32; paraphrase
  consistency .818; conditional-mean ECAPA .64 train vs .41 dev/test; nearest
  train=target for 47% of train captions; seed spread ECAPA .307. Audio
  synthesis/ECAPA evaluation was **cancelled at the hard timebox** (faster
  autocorrelation F0 still too slow); only partial unscored WAVs exist. It is
  an attribute-conditioned sampler over 20 speakers, not free-form design;
  [VOICE_DESIGN_PROTOTYPE.md](VOICE_DESIGN_PROTOTYPE.md).
- Test suite re-run on Modal: **21 passed**; local 15 passed.

## 10. Phase-3 experiments (2026-12-16)

- **E7a encoder-vs-conditioning diagnostic.** Real references through teacher
  ECAPA+descriptors (in-distribution features) vs compact ONNX: ECAPA .184 vs
  .199; WavLM .777 vs .837. The compact encoder is not the main cause. Report:
  `results/real_feature_probe_report.json`.
- **E7b feature OOD.** Real ECAPA z-norm 16–17 vs synthetic training features;
  descriptor mean |z| 0.9–1.7 (user 3.6, max 8.55); nearest synthetic voice
  ECAPA cos .11–.29. Report: `results/real_feature_ood.json`.
- **E7c oracle native-style capacity.** 200 steps, nearest + mean init, core
  frozen: 6 real speakers mean .469 (range .31–.62; individual best .452/.310/
  .496/.617/.408/.529); user `siva` .270/.245. Nearest-synthetic retrieval
  .057–.341. Report: `results/real_oracle_probe_report.json`.
- **E7d real-reference residual mapper.** 17 real train speakers (5 original +
  12 extra LibriTTS-R speakers 1462, 174, 1993, 2277, 2428, 251, 3853, 5338,
  5694, 6241, 6345, 8297); val 2086 + user. Base val ECAPA .359 (2086) /
  −.055 (siva); mapper best-val .205 / −.017; training speakers improved but
  unseen 2086 regressed. Overfit — negative; not selected. Report:
  `results/real_mapper2_report.json`.
- **E7e simple feature corrections.** RMS normalisation and descriptor z-clip
  ±2/±3: macro .163→.166–.169 (4-sentence eval); user −.062→−.020 best; still
  at floor. Report: `results/real_feature_variants_report.json`.
- **E7f compact-bank retrieval.** ECAPA/full/descriptor similarity, k=1/3/5:
  macro .155–.168 vs base .163; user .062 with ECAPA k=3 but no macro gain.
  Not selected. Report: `results/real_retrieval_eval/report.json` (volume).
- **User's own voice (private, consented).** 65.27 s recording → 24 kHz mono;
  7.45 s ref_main, 7.5 s ref_alt, 15 anchor segments (ECAPA anchor .612/.597);
  20 heldout sentences. Current Phase-1/Phase-2 bundles: ECAPA gen-vs-ref
  −.018/+.004 and −.034/+.014; WavLM .567–.692; no identity transfer. Oracle
  .270; mapper −.008; retrieval +.062; norm+clip −.020. Report:
  [PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md).
- **Outcome:** real-speaker training / more real speakers is the next gate;
  conditioning-side adaptation with 17 speakers is insufficient. User voice
  test and all Phase-3 code/reports documented.

## 11. Phase-4 real-audio training (2026-12-16)

- **Real corpus.** `/data/corpus/real_pilot`: 15 train speakers (5 original
  probe speakers ×20 anchors + 10 extra LibriTTS-R dev.clean speakers ×10
  clips) + 3 dev speakers (2086, 251, 6345), 240 targets (~20 min). Targets:
  G2P IDs, Whisper large-v3 word timestamps + per-token 40 fps allocation,
  pyin F0 (80 Hz), log-RMS N mapped to teacher N, Kokoro text-encoder `t_en`,
  real int16 audio; compact-encoder ref features. Scripts:
  `scripts/extract_real_extra.py`, `prepare_real_corpus.py`, `build_real_cond.py`.
- **Text fine-tuning** from Phase-2: base real dev loss 5.85 / F0 RMSE 96.8 Hz /
  dur MAE 1.66; real full 5.32 / 85.8 / 0.71; frozen-core+adapter 5.09 / 67.2 /
  1.12; +f0-ref 6.00 / 67.1 / 0.71. N loss remains 3.7–4.2. Real text improves
  durations/F0 over base but does not generalise N.
- **Decoder fine-tuning**: teacher-real cond (`real_vhead`) dev mel 2.175,
  full_mel 1.855; student-cond (`real_vhead_cond`) 3.466/2.150; base-cond
  (`real_vhead_basecond`) 3.221/2.053; frozen-core adapter 3.451/2.680.
- **Full-pipeline evaluation** (9 speakers, compact mean features; WER/UTMOS on
  2086 + user):
  - base Phase-2: ECAPA macro .133, WavLM .780, WER 1.14/0.86%, UTMOS22
    4.418/4.361;
  - v1 real text+real vhead: ECAPA .178, WavLM .705, WER 132.6/123.1%,
    UTMOS22 1.27/1.29;
  - A base text+real vhead: .149/.724, WER 56.9/85.1%, UTMOS 1.60/1.49;
  - B real text+base vhead: .152/.780, WER 11.7/14.9%, UTMOS 2.64/2.35;
  - v2 student-cond: .151/.693, WER 145.1/152.9%, UTMOS 1.23/1.24;
  - basecond: .079/.650, WER 153.4/152.9%, UTMOS 1.24/1.25;
  - frozen adapter: .012/.512, WER 46.0/20.6%, UTMOS 1.30/1.31.
- **Outcome:** negative. Real-decoder fine-tuning collapses intelligibility;
  identity gains (e.g. v1 ECAPA .178) are misleading without WER/UTMOS/listening.
  Text-only adaptation degrades WER with no identity gain. User voice remains
  uncloned; Phase-2 remains the best usable model; no real-trained checkpoint
  shipped. Detailed report: [PHASE4_EXPERIMENTS.md](PHASE4_EXPERIMENTS.md).

## 12. Phase-5 LibriVox Character Voices at 449-speaker scale (2026-12-16)

- **Dataset:** `RPGForgeAI/librivox-character-voices` — 3,713 voices, 18.8 h,
  mono 24 kHz, 5–30 s clips with exact transcripts; 3,300 CC0 LibriVox drama +
  305 LibriTTS-R + 108 VCTK CC-BY 4.0; 1,858 male / 1,855 female; 2,082 acted /
  1,631 read; 762 credited readers. One clip per voice; card forbids
  impersonating readers. Used CC0 only; no raw clips published.
- **Corpus:** CC0, duration≥16 s, reader-disjoint 70/15/15 split, up to
  2 clips/reader. Selected 926 clips / 642 readers; prepared 888 voices
  (629 train / 132 dev / 127 test = 449 / 96 / 97 readers), 2.32 h / 0.49 h /
  0.47 h target audio (mean 13.4 s). Reference = first 6 s; target = remaining
  speech (disjoint words); Whisper large-v3 + G2P alignment; F0/N from audio;
  `t_en` Kokoro text encoder; compact ref features. Fixed 12 NaN descriptors
  (`lcv_repair.py`); 2 overlong rows (>512 tokens) skipped.
- **Baseline (60 unseen test readers):** ECAPA gen-vs-ref .095 (normalized
  **.015**; real anchor .791, cross floor .084); WavLM .761/.429; quality
  (20 voices): UTMOS22 **4.335**, UTMOSv2 3.386, WER **1.38%**, CER 0.88%,
  F0 168.4 Hz, HNR 2.67 dB. Subgroups: female .012 / male .026; acted .025 /
  read .014; adult .030 / young .082 / old −.031 / child −.096. Natural generic
  TTS, no real cloning.
- **Text** (from Phase-2; 3000 steps): dev base 5.860/F0 RMSE 110.7/N 4.10/dur
  MAE 1.82; LCV full step1000 **5.066/107.6/3.79/1.03** (step2000 5.336, step
  3000 5.421 → overfit); frozen-core+adapter **4.953/89.4/3.51/1.38**.
  Full + base decoder on test60: ECAPA .107/norm .035; WavLM .776/.460; quality
  UTMOS22 3.465, WER 5.86%, CER 2.59%. Cross-dataset: ECAPA .161/norm .059
  (base .133/.002), WavLM .822/.691; user −.015; 2086 WER 12.29%/UTMOS 2.918,
  siva 7.14%/3.611. Frozen-core + base decoder: LCV .082/−.002; UTMOS 2.829,
  WER 4.43%; cross .145/.022; 2086 WER 16.0%/UTMOS 1.499, siva 8.57%/3.162.
- **Decoder:** LCV teacher-real dev mel **1.922**, full_mel **1.814** (best at
  5000; Phase-4 was 2.175/1.855); LCV student-consistent 3.233/2.552. Full
  pipeline: A (base text + LCV decoder) ECAPA .068/−.023, WavLM .610/.007,
  UTMOS22 1.314, WER **101.5%**; v1 (LCV text + LCV decoder) .069/−.020,
  WavLM .601/−.026, UTMOS22 1.272, WER **100.4%**; v1c (LCV text + student-cond
  decoder) .040/−.062, WavLM .551/−.166, UTMOS22 1.301, WER **100.0%** (10
  voices).
- **Outcome:** negative at 30× the speakers and 7× the audio of Phase 4. Real
  decoder fine-tuning still collapses intelligibility; text-only adaptation
  moves real identity slightly but costs WER ×4–10 and UTMOS −0.9…−2.3;
  frozen-core does not preserve quality. The real-speaker gap is structural
  (approximate alignment, weak real F0/N, decoder/conditioning mismatch, style
  bottleneck), not only data scale. User voice remains uncloned; Phase-2 remains
  the only usable model; LCV-trained checkpoints not shipped. Full report:
  [PHASE5_LCV.md](PHASE5_LCV.md).

## 13. Phase-6 literature review + Pocket TTS benchmark (2026-12-16)

- **Literature/dataset review** (`docs/LITERATURE_REVIEW_REAL_CLONING.md`):
  no 8–12M peer-reviewed system clones real speakers with our 32+16-d style
  interface/source-filter decoder; only sub-20M cloning evidence is Kyutai
  Pocket TTS small models (18.2M/6.9M/1.9M LM+decoder; 11.7–27.9M total incl.
  Mimi; 2,000 h HiFiTTS-2). Methods that work use 128–512-d conditioning across
  layers or an in-context reference audio prompt, end-to-end flow/VITS/GAN/codec
  decoders, speaker-consistency/similarity objectives, multi-utterance data.
  Best next dataset: LibriTTS-R (585 h, 2,456 speakers; train-clean-100+360 =
  245 h/1,151 speakers); VCTK cross-domain; LCV acted eval only.
- **Pocket TTS benchmark** (official `pocket-tts` 4.0.1, CPU, no reference
  transcript, one reference clip, no per-speaker tuning): see
  [PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md). LCV 60 test readers:
  ECAPA gen/norm base **.095/.015**; 2m **.349/.377**; 7m **.459/.531**;
  larger-baseline **.487/.570**. Real 9 speakers: base .133/.002; 2m .468/.665;
  7m .548/.821; larger-baseline .561/.852. Private user siva: base −.038; 2m .135/.154;
  7m .282/.415; larger-baseline .336/.510; with 15.15 s concatenated reference: 7m .326
  (≈.493), larger-baseline .366 (≈.563). LCV quality: base WER 1.38%/UTMOS22 4.335; 2m
  7.36%/3.601; 7m 5.75%/4.181; larger-baseline 6.32%/4.197. Real 2086/siva WER/UTMOS22:
  2m 7.43/3.778, 8.00/3.708; 7m 4.29/4.312, 5.43/4.215; larger-baseline 5.43/4.315,
  5.14/4.042.
- **Outcome:** positive for real-speaker cloning via an external model; the
  user's voice is partially cloned for the first time (best private larger-baseline + 15 s
  ref ≈.563 normalized). 7m = best quality/size balance; larger-baseline = best identity.
  Our 8M ONNX package remains the better generic TTS (WER 1–2%, UTMOS 4.3–4.4)
  but does not clone. Pocket TTS is MIT code / CC-BY-4.0 gated weights,
  45–107 MB fp32, PyTorch CPU, not our ONNX package, not redistributed;
  public demo uses a CC0 LibriVox reference (`samples/pocket_tts/`); user
  voice/clones remain private.

## 14. Phase-7 our own fine-tuned real-cloning checkpoint (2026-12-16)

- **Question:** the Phase-6 working clone was an external Pocket TTS benchmark;
  now train our own version.
- **Method:** fine-tune official Pocket TTS 7m (`english_7m_2026-10`) on LCV
  train readers: 628 rows / 449 readers / 2.32 h (target anchor.wav, transcript,
  word timings reconstructed from our frame alignment; reader-disjoint valid 132
  rows); drifting objective (temp 10, num_neg 64), AdamW lr 5e-5, warmup 100,
  constant, wd 0, max_norm 3, batch 8 × grad_accum 8 (effective 64), 1000 steps,
  one Modal L4; ~22 min training + ~1 min latent precompute. Patched upstream
  training code locally: keep drifting sampler head on fine-tune; disable
  torch.compile/Muon compile (Triton/libcuda build failure); used AdamW.
- **Validation:** step 250 1.1177 (best); 500 1.1212; 750 1.1215; 1000 1.1491
  (overfit). Selected step 250; our checkpoint is a 64 MB fp32 exported
  `model.safetensors` / `checkpoint_00000250.pt`, private.
- **Results (ours 7m-LCV step 250 vs official 7m):** LCV ECAPA .451/.521 vs
  .459/.531 (WavLM norm .887 vs .873); real macro .520/.768 vs .548/.821;
  user .277/.406 vs .282/.415; LCV WER 5.98%/UTMOS22 4.124 vs 5.75%/4.181;
  2086 WER 4.00%/UTMOS 4.222 vs 4.29%/4.312; user WER 5.14%/UTMOS 4.187 vs
  5.43%/4.215. Larger Pocket baseline (historical) remains best identity (LCV .487/.570; real
  .561/.852; user .336/.510, ≈.563 with 15 s ref).
- **Outcome:** we trained our own real-cloning checkpoint; it works and clones
  at near-official 7m quality, with small real-speaker WER gains and slightly
  lower identity, but does not beat official 7m and is a fine-tune, not from
  scratch. Weights private/experimental (gated CC-BY-4.0 derivative); recipes,
  logs, metrics and a CC0 demo published. Report:
  [PHASE7_OWN_FINETUNE.md](PHASE7_OWN_FINETUNE.md).
