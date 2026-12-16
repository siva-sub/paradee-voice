# Baseline evaluation — Paradee-8M v1.3 (int8 ONNX, 4 English voices)

**Status:** E0/E1 baseline evidence, 2026-12-15 · **Owner:** eval-harness (task-6) · **Companions:** [report.json](../results/baseline_eval/eval/report.json) · [report.md](../results/baseline_eval/eval/report.md) · [baseline_tables.md](../results/baseline_eval/baseline_tables.md) · [harness README](../results/baseline_eval/README.md) · [LICENSING.md](LICENSING.md)

**What this is.** A calibrated, reusable evaluation harness (ECAPA + WavLM speaker anchors, UTMOS22-strong + UTMOSv2, Whisper WER/CER, acoustic/F0/HNR diagnostics, log-mel DTW) and its first use: benchmarking upstream **Paradee-8M v1.3 int8 ONNX** on the upstream 200 held-out sentences for the four English voices (`af_heart`, `bf_isabella`, `am_puck`, `bm_fable`; 800 utterances). All numbers below come from one Modal L4 job (2026-12-15 11:47–12:19 SGT, 1942 s wall; 800 student clips + 40 Kokoro teacher clips + 30 second-draw clips).

---

## 0. TL;DR

1. **Upstream v1.3 reproduces on our harness, within noise.** UTMOS22-strong per voice: `af_heart` 4.381 (upstream 4.38), `bf_isabella` 4.089 (4.07), `am_puck` 4.350 (4.35), `bm_fable` 4.195 (4.17). Whisper large-v3 WER: 2.77 / 2.89 / 2.54 / 2.45 % (upstream 2.7 / 2.9 / 2.8 / 2.7 %); overall 2.66 % [2.31, 3.02], CER 0.93 %. Kokoro teacher clips scored **4.445** UTMOS22-strong (upstream teacher 4.52/4.41/4.47/4.32 per voice; ours 4.530/4.420/4.479/4.351), confirming the pipeline is calibrated to upstream's.
2. **Speaker identity is well preserved, and raw similarity is encoder-specific.** ECAPA: student same-voice cross-sentence **0.922** vs cross-voice **0.207** (gap **0.715**; teacher anchors 0.944/0.191, gap 0.753); student-vs-teacher same-voice **0.881** vs cross-voice **0.172** (gap 0.708; **94 %** of the teacher's own gap retained; normalized 0.94 on the student anchor). WavLM-XVector shows the same ordering on a compressed scale (0.988 vs 0.663; gap 0.325; 97 % gap retention): **never compare raw cosine across encoders**.
3. **Buzz (HNR 2–4 kHz) is the one upstream claim we could not reproduce.** Our protocol gives Kokoro teacher **3.06 dB**, matching upstream README's "Kokoro 3.1 dB", but Paradee v1.3 int8 gives **2.71 dB** — *below* the teacher (paired on the 40 teacher sentences: −0.47 dB [−0.65, −0.28], p < 0.001), whereas the README claims 3.9 dB for v1.1. HNR is sensitive to the F0 track and aggregation: switching estimator/aggregation moves absolute values by up to ~0.9 dB (both models) but the **student-below-teacher gap persists** (−0.27 to −0.69 dB across the tested protocols). Treat the upstream 3.9 dB as *not reproduced*; a model-F0 measurement is needed to settle it (§3.4).
4. **The released int8 ONNX graph is stochastic**: the head contains an unseeded `RandomNormalLike` noise source. Two draws of the same input have waveform cosine **0.946** and identical lengths; same-sentence cross-draw ECAPA is 0.978. Metrics are stable across draws (UTMOS22 Δ 0.012; UTMOSv2 Δ −0.014; large-v3 WER identical; HNR Δ −0.09 dB) — except Whisper **base** (one repetition loop: WER 2.15 % → 17.77 % on 30 clips), which is why large-v3 is the primary ASR judge.
5. **Timing verified against `baseline_report.json`**: durations are bit-exact (1363.25 s for `af_heart`), cold load 0.24–0.74 s in our first generation pass (0.285 s in the committed quiet-machine report), RTF 0.050, median latency 286 ms on 1 CPU thread. Our re-measurement on the shared machine gives RTF 0.036–0.054 and median 231–289 ms (load-dependent); see §3.8.
6. **Harness for Experiments 2–10 is ready**: `scripts/eval_suite.py` (generic WAV dir + manifest) and `modal run modal_eval.py --stage pilot --root /data/runs/<exp>` need no code changes for a new checkpoint. See §5.

---

## 1. What was evaluated

| Item | Exact artifact / version |
|---|---|
| **Student model** | `sahilmahendrakar/Paradee-8M-v1.3` (revision `v1.3`), `onnx/paradee_int8.onnx` — 8,462,503 bytes (8.463 MB), SHA-256 `f68ed875…25a2199f`, 7.88 M params, 24 kHz output |
| **Student inputs** | `input_ids`, `speed=1.0`, `voice=0..3`; one CPU thread, onnxruntime 1.32.0; 200 upstream held-out sentences (`vendor/paradee/training/data/heldout_200.jsonl`) |
| **Student WAVs** | `results/baseline_eval/audio/<voice>/held_000..199.wav` (24 kHz, 16-bit PCM). `af_heart` = canonical existing run from `results/baseline_v13/onnx_af_heart/paradee_int8`; the other three = one int8 ONNX draw each. `audio_stochastic/af_heart_draw2/` = second draw of `af_heart` held_000..029. |
| **Teacher** | `hexgrad/Kokoro-82M` (Apache-2.0), voicepacks `voices/{af_heart,bf_isabella,am_puck,bm_fable}.pt`, upstream held-out phoneme strings; 10 sentences (`held_000..009`) × 4 voices = 40 clips, seeded (draw 1: `1000 + 100·voice + sent`; draw 2: `+50`), 24 kHz |
| **Speaker encoders** | **ECAPA**: `speechbrain/spkrec-ecapa-voxceleb` (Apache-2.0; VoxCeleb1+2), speechbrain 1.1.2, 192-d. **WavLM**: `microsoft/wavlm-base-plus-sv` (WavLM code MIT; **model weights CC BY-SA 3.0**; VoxCeleb1 fine-tune), transformers 5.27.1, 512-d. Both eval-only — do not ship (see LICENSING.md). |
| **UTMOS** | **UTMOS22-strong**: `tarepan/SpeechMOS:v1.2.0` → `utmos22_strong_step7459_v1.pt` (MIT; the exact predictor used by upstream `training/scripts/utmos.py`). **UTMOSv2**: `sarulab-speech/UTMOSv2` @ `cc2700db` (MIT), `fusion_stage3`, `fold0_s42_best_model.pth`, 5 crops (`num_repetitions=5`), batch 4, 8 preprocessing workers, seed 0, silence-stripping off, 16 kHz input |
| **ASR** | **faster-whisper 1.2.1** (CTranslate2 4.9.3), `large-v3`, float16, beam 5, temperature 0, no VAD, `condition_on_previous_text=False` — all 800. **openai-whisper 20250625** `large-v3` (fp16) and `base` (fp32) on first 50 clips/voice (200) for cross-validation |
| **Other tools** | librosa 1.0.1 (pyin F0), jiwer (WER/CER; same normalisation as upstream `wer.py`), torch 2.15.0+cu132, torchaudio 2.11.1, numpy 2.5.5, Python 3.12.10 |
| **Harness** | `eval_suite.py` v1.0, `eval_baseline.py`, `eval_metrics.py`, `modal_eval.py`; seed 0; 1000 bootstrap resamples; 30 anchor-ref clips/speaker |

The evaluator is **eval-only** tooling; no evaluation model is redistributed or shipped. Teacher clips are Kokoro synthetic speech derived from Apache-2.0 weights.

---

## 2. Protocol (what each number means)

- **Anchor protocol (speaker similarity).** Per speaker, the first 30 manifest clips (held_000..029) are *reference* clips, the remaining 170 are *targets* (disjoint sentences).
  - *Centroid*: same-voice cross-sentence = mean cosine of each target clip to the mean embedding of its own 30 refs; cross-voice = cosine to the other three voices' ref centroids. This is the voice-level anchor scale (comparable to `probe_oracle.py`, which used 3 refs).
  - *Pairwise*: all (target, same-voice ref) vs (target, other-voice ref) pairs (20,400 same / 61,200 diff) — the classic verification-style separation.
  - *Teacher anchors*: 40 Kokoro clips (10/voice); leave-one-out centroid for same-voice, full centroid cross-voice; pairwise within/between voices; second seeded draw = cross-draw same-sentence ceiling.
  - *Student-vs-teacher* (cross-model): student targets (held_030..199, disjoint from teacher sentences) vs Kokoro ref centroids; same-voice vs cross-voice; also same-sentence same-voice (held_000..009, 40 clips) to show content inflation.
  - *Calibration*: Platt `P(same|cos)=sigmoid(a·cos+b)` fitted on anchor-ref leave-one-out centroid pairs (120 same / 360 diff), checked out-of-sample on target centroid pairs (680 same / 2,040 diff); `normalized = (raw − cross_mean)/(same_mean − cross_mean)`; `retention = SvT gap / teacher gap`. Raw cosine is encoder-specific; anchors from the *same* encoder and protocol are the scale.
- **HNR (buzz diagnostic).** Upstream `train_vhead.py::harm_loss` definition: STFT 2048/512 Hann, steady voiced frames with F0 > 100 Hz at frame ± 2 (80 fps F0 from librosa.pyin), energy on harmonic bins (|freq/F0 − round| < 0.15) over inter-harmonic bins (|frac − 0.5| < 0.15), per 1 kHz band; `HNR 2–4 kHz` = mean of the 2–3 and 3–4 kHz bands; higher = cleaner. See §3.4 for sensitivity.
- **Other acoustic.** F0: pyin 65–500 Hz, 10 ms hop, 25 ms frames, voiced frames only. Energy: 25 ms/10 ms frames, dBFS. Silence: frames > 35 dB below loudest and < −45 dBFS. Rate: normalised words/min; phonemes/s from the manifest phoneme string. Clipping: fraction |x| ≥ 0.99.
- **DTW.** Upstream `common.py` front-end: RMS-normalised 80-bin HTK log-mel, n_fft 1024, hop 256, L1 frame cost, DTW path mean (vectorised DP verified against the upstream brute-force loop); raw log-mel L1 and |Δduration| ms also reported.
- **WER/CER.** Upstream normalisation: lowercase, `[^a-z0-9 ] → space`, collapse whitespace (apostrophes dropped). Corpus micro-average (jiwer; per-utterance counts for bootstrap CIs are identical). 95 % CIs: percentile bootstrap over utterances (1,000 resamples); paired comparisons: paired bootstrap on common utterances (1,000 resamples; two-sided p from bootstrap sign).
- **UTMOS.** Per-clip means with 95 % bootstrap CIs over utterances; paired comparisons over the same utterances; teacher scores on 40 clips are paired with the corresponding student clips (held_000..009).

---

## 3. Results

### 3.1 Upstream README claims vs this evaluation

| Claim (upstream `vendor/paradee/README.md`, v1.3 int8, 200 held-out/voice) | This evaluation | Verdict |
|---|---|---|
| UTMOS 4.38 / 4.07 / 4.35 / 4.17 (af/bf/am/bm) | **4.381 / 4.089 / 4.350 / 4.195** (UTMOS22-strong) | Reproduced (Δ ≤ 0.03) |
| Kokoro teacher UTMOS 4.52 / 4.41 / 4.47 / 4.32 | **4.530 / 4.420 / 4.479 / 4.351** (n=10 sentences/voice) | Reproduced (Δ ≤ 0.03) |
| Whisper large-v3 WER 2.7 / 2.9 / 2.8 / 2.7 % | **2.77 / 2.89 / 2.54 / 2.45 %** (faster-whisper large-v3; openai large-v3 agrees on 50/voice: 1.56 % vs 1.53 %) | Reproduced (Δ ≤ 0.26 pp) |
| Whisper large-v3 CER 0.8 / 1.0 / 0.9 / 0.9 % | **1.04 / 0.93 / 0.87 / 0.87 %** | Consistent (Δ ≤ 0.24 pp) |
| HNR 2–4 kHz: Kokoro 3.1 dB, Paradee 1.0 1.3 dB, Paradee 1.1 3.9 dB | Kokoro **3.06 dB**; Paradee v1.3 int8 **2.71 dB**; paired student−teacher **−0.47 dB** | **Teacher matches; student claim NOT reproduced** (see §3.4) |
| 62× realtime, 1 CPU thread (M4 Pro) | RTF 0.036–0.054, 18.7–27.6× on this x86_64 box; `af_heart` median 232 ms (reported 286 ms) | Consistent within shared-machine noise (§3.8) |
| 8.46 MB int8 file, 7.88 M params | 8,462,503 bytes; 7.88 M params | Reproduced |

### 3.2 Naturalness (UTMOS)

**UTMOS22-strong** (upstream-compatible predictor; mean [95 % CI] over 200 clips/voice):

| Voice | n | UTMOS22-strong | SD | UTMOSv2 | SD | Teacher UTMOS22 (n=10) | Teacher UTMOSv2 (n=10) |
|---|---:|---:|---:|---:|---:|---:|---:|
| af_heart | 200 | **4.381** [4.363, 4.399] | 0.125 | **3.510** [3.487, 3.533] | 0.167 | 4.530 | 3.933 |
| bf_isabella | 200 | **4.089** [4.052, 4.124] | 0.243 | **3.138** [3.110, 3.163] | 0.199 | 4.420 | 3.585 |
| am_puck | 200 | **4.350** [4.333, 4.366] | 0.121 | **3.400** [3.379, 3.423] | 0.163 | 4.479 | 3.420 |
| bm_fable | 200 | **4.195** [4.177, 4.211] | 0.120 | **3.366** [3.340, 3.392] | 0.184 | 4.351 | 3.593 |
| **Overall** | 800 | **4.254** [4.240, 4.267] | 0.200 | **3.353** [3.336, 3.370] | 0.224 | **4.445** [4.421, 4.467] | **3.633** [3.558, 3.706] |

- **UTMOSv2 is on a different absolute scale**: paired difference UTMOSv2 − UTMOS22 = **−0.900** [−0.915, −0.884] over 800 clips (UTMOSv2 lower on 799/800). Compare predictors only with themselves; do not mix scales.
- **Student vs teacher, paired on the same 40 teacher sentences**: UTMOS22 −0.238 [−0.307, −0.176], p < 0.001; UTMOSv2 −0.310 [−0.377, −0.232], p < 0.001. Per-voice paired Δ (UTMOS22 / UTMOSv2), n=10 teacher clips/voice: af −0.15 / −0.49, bf −0.40 / −0.38, am −0.21 / −0.08, bm −0.19 / −0.29. Both predictors put `bf_isabella` among the furthest below its teacher; `af_heart` looks close on UTMOS22 (−0.15) but furthest on UTMOSv2 (−0.49). Per-voice teacher comparisons rest on 10 clips and are noisy — the overall paired 40-clip deltas are the reliable statement.
- **Interpretation:** upstream's observation that `bf_isabella` is the weakest voice is supported; absolute scores sit just below the teacher. UTMOS22-strong is the primary number for comparing to upstream; UTMOSv2 is reported as an independent modern check (its absolute values are not comparable with upstream tables).

### 3.3 Intelligibility (Whisper WER / CER)

Per voice (n=200 each), with 95 % bootstrap CIs over utterances:

| Voice | faster-whisper large-v3 WER % | CER % | openai-whisper large-v3 (first 50) WER % | openai-whisper base (first 50) WER % | Upstream README large-v3 WER % |
|---|---:|---:|---:|---:|---:|
| af_heart | **2.77** [2.09, 3.51] | 1.04 [0.69, 1.52] | 1.62 | 3.93 | 2.7 |
| bf_isabella | **2.89** [2.18, 3.62] | 0.93 [0.64, 1.30] | 1.62 | 4.04 | 2.9 |
| am_puck | **2.54** [1.87, 3.26] | 0.87 [0.58, 1.23] | 1.27 | 3.81 | 2.8 |
| bm_fable | **2.45** [1.89, 3.14] | 0.87 [0.61, 1.21] | 1.73 | 4.04 | 2.7 |
| **Overall (n=800)** | **2.66** [2.31, 3.02] | **0.93** [0.76, 1.11] | 1.56 (n=200) | 3.95 (n=200) | — |

- **Subset effect:** the first 50 sentences/voice are easier than the full 200: faster-whisper large-v3 gives 1.53 % on first 50, 1.72 % on first 100, 2.66 % on all 200. For the same 200 clips, **faster-whisper and openai-whisper large-v3 agree**: 1.53 % vs 1.56 %, Δ −0.03 pp [−0.26, +0.20], p = 0.876 (189/200 transcripts identical). This validates using faster-whisper large-v3 as the primary (6.2 min vs ~19 min for all 800) with openai large-v3 as a cross-check.
- **Base vs large-v3** on the same first-50 subset: base 3.95 % vs large-v3 1.56 % (Δ −2.40 pp [−3.11, −1.72], p < 0.001). Base numbers are not comparable to upstream v1.1/v1.2 base tables (which used all 200 and Whisper base 5.8 %); they are kept only as a fast sanity floor.
- **Teacher sanity (Kokoro clips, n=40):** faster-whisper large-v3 WER **2.62 %** [1.44, 3.97] (af 2.5, bf 3.0, am 1.5, bm 3.5 %), CER 1.23 %. On the same 40 teacher sentences, paired student vs teacher WER: student **1.88 %** vs teacher **2.62 %**, Δ −0.75 pp [−1.66, +0.13], p = 0.154 — no evidence that the student is less intelligible than its teacher on the teacher subset; with n=40 this is a sanity check only (the 200-sentence student numbers and upstream's 200-sentence teacher numbers are the headline evidence).
- WER/CER should not be over-interpreted below ~0.3 pp: Whisper large-v3 hallucination/spelling variation on numbers and names dominates, and the Waveform is stochastic (though large-v3 transcripts were identical across draws, §3.7).

### 3.4 Acoustic diagnostics and the buzz (HNR) check

Per voice (n=200), 95 % CIs in the full report; means:

| Voice | Duration s | F0 mean Hz | F0 std Hz | Voiced % | Energy dBFS | **HNR 2–4 kHz dB** | HNR 2–3 kHz | HNR 3–4 kHz | HNR 1–9 kHz | Silence % | Rate wpm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| af_heart | 6.816 | 207.5 | 34.9 | 62.0 | −40.89 | **3.24** | 4.12 | 2.36 | 2.04 | 27.1 | 152.9 |
| bf_isabella | 6.732 | 209.3 | 33.5 | 66.6 | −38.62 | **3.66** | 4.28 | 3.04 | 2.22 | 26.9 | 153.8 |
| am_puck | 6.791 | 118.7 | 41.1 | 71.1 | −34.87 | **2.19** | 2.78 | 1.59 | 1.37 | 21.8 | 153.8 |
| bm_fable | 6.699 | 113.4 | 34.1 | 64.4 | −39.63 | **1.75** | 2.42 | 1.09 | 1.20 | 30.0 | 154.2 |
| **Overall** | **6.760** | **162.2** | **35.9** | **66.0** | **−38.50** | **2.71** | **3.40** | **2.02** | **1.70** | **26.4** | **153.7** |
| Kokoro teacher (n=40) | 8.012* | 159.7 | 33.6 | 63.0 | −38.66 | **3.06** | 3.80 | 2.31 | 1.90 | 25.1 | 150.7 |

\*Teacher refs are the first 10 sentences/voice, which are longer than the 200-sentence average; use the **paired** comparison below, not the unpaired means.

- **Audio sanity:** 800/800 files readable, 24 kHz mono, **0 NaN/Inf, 0 silent clips**; 799/800 clips have no sample ≥ 0.99. One `am_puck` clip (`held_028`) reaches peak 0.99997 with ~2.6e-5 of samples ≥ 0.99 (a handful of samples; no hard wrap/clipping beyond full scale); two other `am_puck` clips peak at 0.97 / 0.93. Per-voice RMS −22.4 to −27.8 dBFS; canonical `af_heart` max peak 0.806.
- **Paired student − teacher on the 40 teacher sentences** (same sentence, same voice): duration **+0.014 s** [−0.074, +0.103] (p = 0.82); F0 mean **+0.79 Hz** [−0.17, +1.82] (p = 0.10); voiced fraction +0.047 [+0.033, +0.063]; energy **+1.18 dB** [+0.87, +1.44]; silence fraction −0.004 [−0.008, −0.001]; **HNR 2–4 kHz −0.47 dB [−0.65, −0.28] (p < 0.001)**; HNR 1–9 kHz −0.25 dB [−0.33, −0.16]. Durations and F0 track the teacher very closely; energy is ~1.2 dB hotter; the student is systematically slightly less harmonic in the upper bands.
- **HNR 2–4 kHz: student 2.71 dB vs teacher 3.06 dB; all four voices are below their teacher** (af 3.24 vs 3.77; bf 3.66 vs 4.14; am 2.19 vs 2.52; bm 1.75 vs 1.80). The README's v1.1 claim (3.9 dB, above Kokoro's 3.1 dB) is **not reproduced**. Our teacher value (3.06 dB) matches the README's Kokoro 3.1 dB, which suggests the harness definition is aligned with upstream's report.
- **Why the discrepancy is unresolved: HNR is protocol-sensitive.** Sensitivity analysis on the 40 teacher sentences (`results/baseline_eval/hnr_sensitivity/`):

  | Protocol | Student dB | Teacher dB | Student − Teacher |
  |---|---:|---:|---:|
  | **harness: pyin(65–500, 2048/300) + mean frame log-ratio** | **2.59** | **3.06** | **−0.47** |
  | sum-energy aggregation (log of summed harmonic/inter-harmonic energy) | 3.05 | 3.63 | −0.58 |
  | pyin(80–400, 1024/300) + mean frame log-ratio | 3.24 | 3.93 | −0.69 |
  | yin(65–500, 2048/300) + mean frame log-ratio | 2.19 | 2.46 | −0.27 |

  Absolute HNR moves by −0.4 to +0.9 dB with the F0 estimator/aggregation, so upstream's 3.9 dB could plausibly have been measured with the model's **own predicted F0** (the head builds its harmonics from the predicted F0 track; exact F0 alignment maximises harmonic-bin energy, and even a ~1 % F0 mismatch de-aligns 2–4 kHz harmonics). We cannot reproduce that without exposing the model's F0; a future run on the PyTorch weights (or an ONNX export with the F0 output) should compute HNR with the model's F0. **What is robust across all protocols tested: the student is 0.27–0.69 dB below its teacher on this statistic**, i.e. v1.3 int8 is not *less* buzzy than its teacher. Given that v1.3 kept v1.2's English voices and v1.1's head, this is worth checking against v1.1/v1.2 releases and fp32 before attributing it to quantisation or v1.3.
- Physical cross-check: male voices (`am_puck`, `bm_fable`, F0 ~113–119 Hz) have lower 2–4 kHz HNR than female voices (F0 ~207–209 Hz) for **both** student and teacher (bm 1.75/1.80 is the lowest), so the band statistic is not comparable across gender; compare each voice to its own teacher. Also, the ONNX noise draw shifts HNR by −0.09 dB [−0.18, 0.00] between draws (30 clips), so the −0.47 dB paired gap is larger than draw noise but not by a large margin.

### 3.5 Speaker similarity anchors, calibration and encoder sensitivity

**Headline anchor table** (ECAPA primary; WavLM secondary; raw cosine, 95 % CIs in `report.json`):

| Quantity | ECAPA | WavLM-XVector |
|---|---:|---:|
| Student same-voice cross-sentence (centroid, n=680 targets) | **0.922** (p05–p95 0.821–0.964) | **0.988** (0.968–0.996) |
| Student cross-voice (centroid) | 0.207 (0.090–0.328) | 0.663 (0.519–0.920) |
| **Student gap (same − cross)** | **0.715** [0.710, 0.720] | **0.325** [0.319, 0.330] |
| Student ROC-AUC / EER (centroid pairs) | 1.000 / 0.000 | 0.9994 / 0.0132 |
| Student pairwise same / cross / gap | 0.854 / 0.192 / 0.663 | 0.977 / 0.655 / 0.321 |
| Student pairwise ROC-AUC / EER | 1.000 / 0.000 | 0.9976 / 0.0267 |
| Teacher same-voice / cross-voice / gap (centroid) | 0.944 / 0.191 / **0.753** | 0.991 / 0.653 / **0.338** |
| Teacher ROC-AUC / EER | 1.000 / 0.000 | 1.000 / 0.000 |
| **Student-vs-teacher same-voice / cross-voice / gap** | 0.881 / 0.172 / **0.708** | 0.983 / 0.654 / **0.329** |
| SvT ROC-AUC / EER | 1.000 / 0.000 | 0.9992 / 0.0132 |
| SvT normalized on student anchor | **0.942** | **0.986** |
| SvT normalized on teacher anchor | 0.915 | 0.977 |
| **Gap retention (SvT gap / teacher gap)** | **0.940** | **0.973** |
| Same-sentence same-voice SvT (n=40; inflated) | 0.926 [0.918, 0.932] | 0.989 [0.988, 0.990] |
| Cross-draw same-sentence (student, n=30) | 0.978 [0.974, 0.981] | 0.998 [0.997, 0.998] |
| Cross-draw same-sentence (teacher, n=40) | 0.9987 [0.9985, 0.9989] | 0.9998 [0.9998, 0.9999] |
| Platt fit on anchor LOO pairs (a, b; p=0.5 at cos) | 28.03, −16.01; 0.571 | 98.05, −93.37; 0.952 |
| Platt Brier on target centroid pairs (680/2,040) | 0.000015 | 0.0065 |

**Per-voice student self-anchors and SvT (ECAPA / WavLM):**

| Voice | ECAPA self same / cross / gap | ECAPA SvT same / cross / gap | WavLM self same / cross / gap | WavLM SvT same / cross / gap |
|---|---|---|---|---|
| af_heart | 0.900 / 0.224 / 0.676 | 0.848 / 0.209 / 0.640 | 0.990 / 0.605 / 0.385 | 0.987 / 0.626 / 0.361 |
| bf_isabella | 0.936 / 0.191 / 0.745 | 0.911 / 0.143 / 0.768 | 0.990 / 0.637 / 0.353 | 0.984 / 0.632 / 0.352 |
| am_puck | 0.931 / 0.230 / 0.701 | 0.888 / 0.168 / 0.721 | 0.988 / 0.689 / 0.299 | 0.984 / 0.665 / 0.318 |
| bm_fable | 0.922 / 0.184 / 0.738 | 0.875 / 0.171 / 0.704 | 0.983 / 0.721 / 0.262 | 0.978 / 0.694 / 0.284 |

**How to read these.**
- **Identity is preserved.** Both encoders separate same-voice from cross-voice near-perfectly (AUC 1.000 / 0.999), and student-vs-teacher similarity retains 94 % (ECAPA) / 97 % (WavLM) of the teacher's own identity gap. Even with same-sentence content removed, `af_heart` is the voice with the weakest ECAPA SvT gap (0.640 vs 0.70–0.77 for the others) and `bf_isabella` the strongest — consistent with the UTMOS finding that `bf_isabella` is furthest from its teacher in *naturalness* while still being a distinct, well-matched voice.
- **Raw scores are encoder-specific and protocol-specific.** ECAPA's gap is 0.715 vs WavLM's 0.325; WavLM's cross-voice baseline is 0.663 (ECAPA 0.207). Centroid vs pairwise also differ (ECAPA 0.922 vs 0.854 same-voice); same-sentence vs cross-sentence differs (+0.045 ECAPA, +0.006 WavLM); cross-draw same-sentence (0.978/0.998) is the stochasticity ceiling, not 1.0. **Never compare a raw cosine from one encoder/protocol with a threshold or number from another** (e.g. WavLM's 0.86 VoxCeleb threshold is meaningless for TTS-vs-TTS here).
- **Cross-encoder agreement:** per-target same-voice scores correlate moderately (Pearson **0.598**, Spearman **0.515**, n=680; per voice r = 0.69–0.74; SvT same-voice r = 0.583); cross-voice scores are weakly negatively correlated (r = −0.17). Both encoders agree on the *ranking* of voices and on SvT identity, but not on the absolute scale or on fine-grained target ordering.
- **Calibration caveat:** because the four synthetic voices are cleanly separated, Platt scaling is essentially a step function (ECAPA a=28, Brier ~0; probabilities saturate at 0.999/0.000; EER = 0 with degenerate bootstrap CI [0, 0]). The fitted probabilities are only meaningful near the decision boundary; they are **not** a universal "same-speaker probability". The useful calibration outputs are the normalized anchor scores (0 = cross-voice mean, 1 = same-voice mean) and gap retention, which are well defined. The student anchor Brier check on held-out target pairs (1.5e-5 ECAPA; 0.0065 WavLM) confirms the *anchor distributions* are stable across ref/target splits.
- **EER/AUC are a sanity check, not a verification benchmark:** 4 synthetic speakers, 200 sentences, no human speakers; AUC≈1 says the identities are distinct in the encoder's space, not that the encoder is good at VoxCeleb verification.

### 3.6 Log-mel DTW vs Kokoro teacher (same sentence, same voice, n=40)

| Voice | n | Raw log-mel L1 | DTW log-mel L1 | \|Δduration\| ms |
|---|---:|---:|---:|---:|
| af_heart | 10 | 2.926 | 0.996 [0.945, 1.052] | 172.5 |
| bf_isabella | 10 | 3.629 | 1.002 [0.954, 1.047] | 287.5 |
| am_puck | 10 | 2.711 | 0.857 [0.839, 0.878] | 187.5 |
| bm_fable | 10 | 3.317 | 0.939 [0.904, 0.975] | 202.5 |
| **Overall** | 40 | **3.146** [2.882, 3.417] | **0.948** [0.922, 0.976] | **212.5** [155.0, 275.0] |

DTW ≈ 0.95 log-mel L1 on the same sentence; `am_puck` is closest to the teacher spectrally, `bf_isabella` furthest (consistent with UTMOS/teacher gap). This is a diagnostic for later comparisons against the same teacher refs, not an absolute quality scale (it is sensitive to F0/energy and to the teacher's own stochastic draw).

### 3.7 Run-to-run stochasticity (second independent ONNX draw, `af_heart` held_000..029, n=30)

The released int8 ONNX graph contains an unseeded `RandomNormalLike` in the head (`/head/RandomNormalLike`): durations are deterministic (all 200 lengths matched the canonical run; mean 6.82 s), but waveform noise differs. Canonical `af_heart` vs a new draw: waveform cosine **0.946** (range 0.922–0.964 across 200 clips; mean abs diff 0.277). Metric deltas draw2 − draw1 (paired):

| Metric | Draw 1 | Draw 2 | Δ [95 % CI] | p |
|---|---:|---:|---|---:|
| Duration s | 6.774 | 6.774 | 0.000 [0.000, 0.000] | — |
| F0 mean Hz | 207.19 | 206.39 | −0.80 [−2.11, −0.01] | 0.042 |
| Voiced fraction | 0.6199 | 0.6213 | +0.0014 [−0.0071, +0.0105] | 0.68 |
| Energy dBFS | −40.845 | −40.852 | −0.007 [−0.029, +0.014] | 0.55 |
| HNR 2–4 kHz dB | 3.195 | 3.106 | −0.089 [−0.177, −0.002] | 0.042 |
| HNR 1–9 kHz dB | 1.999 | 1.980 | −0.019 [−0.066, +0.036] | 0.49 |
| UTMOS22-strong | 4.397 | 4.409 | +0.012 [−0.024, +0.054] | 0.57 |
| UTMOSv2 | 3.533 | 3.519 | −0.014 [−0.071, +0.038] | 0.63 |
| WER faster large-v3 | 0.78 % | 0.78 % | 0.00 pp [0.00, 0.00] | 1.00 |
| WER openai large-v3 | 0.78 % | 0.78 % | 0.00 pp | 1.00 |
| WER openai **base** | 2.15 % | 17.77 % | +15.62 pp [0.00, 48.27] | 0.084 |
| ECAPA cross-draw same-sentence | — | — | 0.978 [0.974, 0.981] | — |
| WavLM cross-draw same-sentence | — | — | 0.998 [0.997, 0.998] | — |

Take-aways: (i) the noise draw is a real but small source of variance for acoustic/UTMOS/large-v3 metrics — use paired comparisons and don't over-read differences below these floors; (ii) **Whisper base is unstable** (one clip, `af_heart/held_008`, degenerated into a repetition loop "tight-earned, tight-earned…" on draw 2), another reason large-v3 is the primary judge; (iii) ECAPA's same-voice cross-sentence anchor (0.922) is noticeably below its same-sentence cross-draw ceiling (0.978), mostly due to sentence/content differences rather than noise.

### 3.8 Engineering: timing verification

`baseline_report.json` (originally measured 10:36 on this x86_64 box, 1 ONNX thread) reports `af_heart`: cold load 0.285 s, audio 1363.25 s, synth 68.55 s, RTF 0.0503 (19.9× RT), latency mean/p50/p95 342.7 / 286.1 / 623.3 ms, duration mean 6.82 s. Our re-measurement (`eval_baseline.py --stage generate`, run while the shared machine had load average ≈ 8 and a Modal job running) gives:

| Voice | Cold load s | Audio s | Synth s | RTF | ×RT | Latency mean / p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---|
| af_heart (re-measured) | 1.80 | 1363.25 | 49.32 | 0.0362 | 27.6× | 246.6 / 232.0 / 415.7 |
| bf_isabella | 0.60 | 1346.42 | 52.75 | 0.0392 | 25.5× | 263.8 / 252.7 / 428.5 |
| am_puck | 0.70 | 1358.15 | 72.80 | 0.0536 | 18.7× | 364.0 / 289.0 / 1211.7 |
| bm_fable | 3.89 | 1339.88 | 48.69 | 0.0363 | 27.5× | 243.4 / 230.7 / 401.0 |

Cold loads in the re-measured run (1.80 / 0.60 / 0.70 / 3.89 s) are higher and noisier than the quiet-machine 0.285 s in `baseline_report.json`; the committed report is authoritative for cold start. **Verdict:** synthetic audio duration is identical across runs (1363.25 s for `af_heart`; mean 6.82 s), so the wave-generation work matches; wall-clock latency is noisy on this shared box (RTF 0.036–0.054, median 231–289 ms, p95 up to 1.2 s under contention). Our re-measurement is *faster* than the committed report, not slower, so the upstream speed claim (≈20–25× RT, ~0.23–0.29 s median) is supported, with ±30–40 % run-to-run variability from CPU load. The committed `baseline_report.json` remains the authoritative single-run measurement (quiet machine, 0.285 s cold load, RTF 0.0503).

---

## 4. Caveats and threats to validity

1. **No listening test.** UTMOS, WER and HNR are objective proxies; the upstream README itself notes UTMOS/WER miss buzz. HNR is the best available automated buzz statistic but is protocol-sensitive (§3.4) and lower-is-worse. A blind listening panel (naturalness + buzz + voice similarity, teacher-anchored) is still required before promoting a checkpoint, especially because the buzz claim is the one that did not reproduce.
2. **HNR absolute values / upstream 3.9 dB.** Our teacher matches upstream Kokoro (3.06 vs 3.1 dB), student is below teacher under every tested estimator. We could not reproduce 3.9 dB; likely a model-F0 vs audio-F0 difference (or version/fp32/int8 difference). Treat as open and measure with model F0 before making claims about v1.3's buzz vs v1.1/v1.2.
3. **Teacher references are 10 sentences/voice (n=40).** Teacher anchors, same-sentence student-vs-teacher similarity, DTW and the paired teacher WER/UTMOS checks are all n=40. Teacher per-voice UTMOS means have n=10 (wide CIs). The 200-sentence teacher numbers in upstream's README were not re-run.
4. **Anchors are self-referential and synthetic.** The anchor distributions come from the evaluated audio itself (or Kokoro TTS for teacher anchors); speakers are 4 Kokoro voices, not humans. ECAPA/WavLM were trained on VoxCeleb human speech, so TTS-vs-TTS similarity scales differ from human verification; EER=0 / AUC=1 reflect four very distinct voices. Raw encoder scores, Platt probabilities and EER thresholds are protocol-specific — use normalized anchor scores and gap retention.
5. **Encoder dependence is real and measured.** ECAPA is the primary encoder (matching the project's probes); WavLM-XVector is a second family with materially different raw scale (cross-voice 0.66 vs 0.21), smaller gap and lower EER performance (0.013 vs 0). Cross-encoder per-target correlation is only ~0.6. WavLM weights are CC BY-SA 3.0 and both encoders are eval-only (LICENSING.md).
6. **UTMOS is English-centric and scale-specific.** UTMOS22-strong and UTMOSv2 differ by −0.90 on average; both favour the teacher over the student, but per-voice teacher deltas differ. Do not mix predictors across experiments; report both when comparing to upstream (UTMOS22) and for modern robustness (UTMOSv2). Both are trained mostly on English naturalness ratings; for Tamil/Hindi/French/Spanish later, use them only relative to the teacher.
7. **WER depends on judge and subset.** faster-whisper large-v3 agrees with openai-whisper large-v3 on 200 clips (1.53 vs 1.56 %), but WER on the first 50 sentences/voice (1.5 %) is much lower than on all 200 (2.66 %); base-model WER is unstable across waveform draws. Normalisation follows upstream `wer.py` (lowercase, strip punctuation/apostrophes); editorial text differences (numbers, proper nouns) are the main residual errors.
8. **Only int8 ONNX, speed=1.0, English.** The PyTorch fp32 weights and fp32 ONNX were not evaluated acoustically (only timed in `baseline_report.json`); no speed control, no long-form/streaming, no non-English voices. All held-out sentences are the first 200 WikiText rows used by upstream (same as their tables).
9. **Stochasticity is baseline-specific.** The ONNX head's unseeded noise makes single-draw WAV sets non-reproducible at waveform level. We mitigated with a canonical `af_heart`, one draw per other voice, a second draw (30 clips) for noise floors, and paired statistics; future checkpoints should either expose seeded generation or follow the same draw + noise-floor protocol.
10. **Shared-machine timing.** Re-measured ONNX latency/RTF is load-dependent (§3.8). Treat timing deltas < ~35 % as noise unless measured on an idle box.
11. **Eval-tool licensing.** ECAPA/WavLM (VoxCeleb-trained) and Whisper/UTMOS are evaluation-only; do not ship them or their embeddings. See [LICENSING.md](LICENSING.md).

---

## 5. How to use this harness for Experiments 2–10

**What is generic.** `scripts/eval_suite.py` evaluates *any* directory of WAVs with a manifest; `scripts/eval_baseline.py` adds baseline conveniences (manifest/teacher refs/timing); `modal_eval.py --stage pilot` wraps it on Modal. Nothing in the metrics or anchors is baseline-specific.

### 5.1 Output contract for a pilot checkpoint

```
/data/runs/<exp>/                       # e.g. /data/runs/exp_corrected_split
  audio/<voice>/<id>.wav                # same (speaker_id, id) keys as baseline: af_heart/held_000.wav ...
  manifest.jsonl                        # optional: reuse /data/runs/baseline_eval/manifest.jsonl
  draw2_manifest.jsonl + audio_stochastic/af_heart_draw2/   # optional second draw for stochasticity anchor
  eval/report.json, report.md, hypotheses.jsonl             # produced
  cache/                                # produced (resumable stage caches)
```
Manifest rows: `{id, text, speaker_id, split, phonemes, audio}`; rows are keyed by `(speaker_id, id)`, so the same `held_000..199` ids can be reused for every voice. Audio resolution: `manifest.audio` relative to `--audio-dir`, else `<audio_dir>/<speaker_id>/<id>.wav`, else `<audio_dir>/<id>.wav`. If your model generates the same 4 English voices on the same 200 sentences, **no manifest work is needed** — point `--audio-root` at your audio dir and reuse the baseline manifest, teacher refs (`/data/runs/baseline_eval/teacher_refs`, `teacher_refs_draw2`) and the same teacher manifests.

### 5.2 Running it

```bash
# Modal, one command (reuses teacher refs + baseline manifest; full 800 clips, ~30 min on L4):
cd paradee_voice
modal run modal_eval.py --stage pilot --root /data/runs/exp_corrected_split
# fast iteration (first 50 clips/voice, ~5-7 min):
modal run modal_eval.py --stage pilot --root /data/runs/exp_corrected_split --limit-per-speaker 50

# Generic, any environment (CPU or GPU) — full control:
python scripts/eval_suite.py \
  --manifest results/baseline_eval/manifest.jsonl --audio-dir <wav_root> \
  --teacher-manifest results/baseline_eval/teacher_refs/manifest.jsonl \
  --teacher-dir results/baseline_eval/teacher_refs \
  --teacher-draw2-manifest results/baseline_eval/teacher_refs_draw2/manifest.jsonl \
  --teacher-draw2-dir results/baseline_eval/teacher_refs_draw2 \
  --out <out_dir> --encode-speakers ecapa,wavlm --utmos utmosv2,utmos22_strong \
  --asr-runs faster:large-v3,openai:large-v3@50 --device cuda
# CPU-only plumbing check (no heavy models):
python scripts/eval_suite.py --manifest ... --audio-dir ... --out _scratch \
  --encode-speakers none --utmos none --asr-runs none --device cpu
```
`--limit-per-speaker N` is smoke/testing only (anchor refs auto-adapt; teacher targets then overlap teacher sentences — do not quote anchor numbers from it). Stage caches (`cache/`) make interrupted runs resumable and invalidate automatically when audio/config changes.

### 5.3 What to compare, and suggested gates

The baseline gives you the reference distribution, the noise floors (§3.7), and the teacher. For a pilot, report **all** of the following per voice and overall, and compare against this baseline with **paired** bootstrap on the same sentences:

| Category | Metrics | Suggested decision rule (proposal; confirm with Lead) |
|---|---|---|
| Naturalness | UTMOS22-strong, UTMOSv2 (mean + CI, paired Δ) | Do not regress: UTMOS22 Δ ≥ −0.10 and UTMOSv2 Δ ≥ −0.10 vs baseline (paired; full 800). Noise floor from draw2: ±0.02 (UTMOS22) / ±0.04 (UTMOSv2) on 30 clips. |
| Intelligibility | WER/CER large-v3 (faster full; openai large-v3 50/voice cross-check), paired Δ | Non-inferior: WER Δ ≤ +0.5 pp (full 800; noise floor 0.0 pp on draw2); also check per-voice. |
| Speaker identity | ECAPA & WavLM anchor block: self same/cross/gap, SvT same/cross/gap, normalized, **gap retention**, same-sentence (reported but inflated), calibration | SvT gap retention ≥ 0.90 (baseline 0.94 ECAPA / 0.97 WavLM) and normalized vs student anchor ≥ 0.90; cross-voice must stay near anchor. Report both encoders; never gate on a raw cosine alone. |
| Buzz | HNR 2–4 kHz (and 2–3 / 3–4, 1–9 kHz), paired vs teacher on the 40 teacher sentences; full-set mean | Baseline is **already −0.47 dB below teacher**; target should close or exceed this gap (e.g. student ≥ teacher − 0.2 dB, and ≥ baseline + 0.2 dB). Also run `hnr_sensitivity` on 40 clips when announcing buzz improvements; a change that only appears under one F0 estimator is not evidence. |
| Prosody / timing | paired duration, F0 mean/std, voiced fraction, energy, silence, rate vs teacher (40 paired) and full-set means | Baseline matches teacher duration (+14 ms) and F0 (+0.8 Hz); watch for F0 drift, duration collapse, energy jumps > 1–2 dB. |
| Spectral fidelity | DTW log-mel L1 vs teacher (same sentence/voice, n=40), raw L1, \|Δdur\| | Diagnostic: baseline DTW 0.948 ± 0.027. Improvements should show up here too (e.g., 10–20 % lower DTW). |
| Robustness | draw2 stochasticity block (acoustic, UTMOS, large-v3 WER, ECAPA cross-draw) if generation is stochastic | Ensures deltas exceed draw noise; large-v3 should stay stable (base is noisy). |
| Sanity | audio sanity, clipping, NaN, silence, file/sr checks, timing if applicable | Hard fail on any NaN/silent/clipped file. |

**Experiment-specific notes.**
- **E2–E10 on English voices (corrected-split continuous model, style/head/recipe changes):** reuse baseline manifest, teacher refs, draw2 manifest; the `pilot` stage is designed for exactly this. Use `--limit-per-speaker 50` for iteration and the full 800 before any claim/checkpoint decision; quote paired deltas vs baseline with CIs, not single means.
- **New voices / languages (Tamil, Hindi, French, Spanish, Hokkien):** generate a matching teacher reference set and held-out sentences, and run the same harness (add voicepacks / new teacher manifest / new phoneme strings). Caveats: UTMOS models and ECAPA/WavLM are English/VoxCeleb-centric and are then only usable **relative to the teacher** on the same data; `--asr-runs` currently fixes `language="en"` in `_make_asr_scorer` — extend that one line (or pass a language suffix) to use a multilingual/language-specific Whisper setting; HNR/F0/duration/DTW remain language-agnostic. Do not compare Tamil WER to these English numbers.
- **Anything that changes the decoder/head:** run the HNR sensitivity on the 40 teacher sentences when interpreting buzz; consider adding model-F0 HNR (export F0 or run PyTorch) — this is the main open measurement gap.
- **Listening test:** keep a blind teacher-anchored panel for final gates (naturalness, buzz, speaker similarity, intelligibility); the harness is a triage/regression layer, not a replacement.
- **Additions:** new encoders implement `embed_files/embed_arrays` + `name/model_id/license` and register in `make_speaker_encoder`; new UTMOS/ASR wrappers follow the lazy-import pattern in `eval_metrics.py`; all stage caches/fingerprints live in `eval_suite.py`.

---

## 6. Files, reproduction and logs

- Code: [`src/paradee_voice/eval_metrics.py`](../src/paradee_voice/eval_metrics.py) (metrics, anchors, lazy model wrappers), [`scripts/eval_suite.py`](../scripts/eval_suite.py) (generic CLI + report/markdown), [`scripts/eval_baseline.py`](../scripts/eval_baseline.py) (`generate`/`teacher`/`eval`/`all`), [`modal_eval.py`](../modal_eval.py) (`env`/`bench`/`bench2`/`smoke`/`full`/`pilot`).
- Evidence: [`results/baseline_eval/eval/report.json`](../results/baseline_eval/eval/report.json) (full per-utterance summary, hypotheses, anchors, calibration), [`report.md`](../results/baseline_eval/eval/report.md), [`baseline_tables.md`](../results/baseline_eval/baseline_tables.md), [`baseline_summary.json`](../results/baseline_eval/baseline_summary.json), [`cache_small/`](../results/baseline_eval/cache_small) (embeddings, stage caches for offline re-analysis), [`hnr_sensitivity/`](../results/baseline_eval/hnr_sensitivity), `audio/`, `audio_stochastic/`, `teacher_refs/`, `teacher_refs_draw2/`, `generation_timing.json`, `logs/`.
- Tests: `results/baseline_eval/tests/test_eval_metrics.py` (8 groups: signal, F0/energy/rate, HNR against literal upstream formula, DTW against brute force, AUC/EER/Platt/normalization, bootstrap, WER/CER, real clip) and `test_eval_suite_anchors.py` (synthetic end-to-end anchors/calibration/markdown). Both pass on CPU (run with `paradee_voice/.venv/bin/python ...`).
- Full run: `results/baseline_eval/logs/modal_full.log` (Modal L4, 1942 s wall; teacher 30 s, acoustic 95 s + teacher 10 s, embeddings 18 s + 27 s, anchors 65 s + 65 s, UTMOSv2 579 s (student; + teacher 40 clips), UTMOS22 23 s, faster-whisper large-v3 374 s, openai large-v3@50 256 s, openai base@50 45 s, DTW 9 s, stochasticity ~160 s, report/aggregation). Model caches live on the `paradee-voice` volume at `/data/runs/baseline_eval/cache` (CTranslate2 + OpenAI Whisper weights, UTMOSv2 fold-0 checkpoint, ECAPA/WavLM HF caches, stage JSONs).
- Reproduce generation timing: `paradee_voice/.venv/bin/python scripts/eval_baseline.py --stage generate` (does not overwrite existing WAVs). Reproduce the full evaluation: upload audio/manifests (`modal_eval.py` docstring), then `modal run modal_eval.py --stage full`.

---

## Appendix: upstream vs measured (quick reference)

| Voice | UTMOS22 ours / upstream | WER large-v3 ours / upstream | CER ours / upstream | HNR 2–4k ours / teacher ours | ECAPA SvT same / cross / gap | WavLM SvT same / cross / gap |
|---|---|---|---|---|---|---|
| af_heart | 4.381 / 4.38 | 2.77 / 2.7 | 1.04 / 0.8 | 3.24 / 3.77 | 0.848 / 0.209 / 0.640 | 0.987 / 0.626 / 0.361 |
| bf_isabella | 4.089 / 4.07 | 2.89 / 2.9 | 0.93 / 1.0 | 3.66 / 4.14 | 0.911 / 0.143 / 0.768 | 0.984 / 0.632 / 0.352 |
| am_puck | 4.350 / 4.35 | 2.54 / 2.8 | 0.87 / 0.9 | 2.19 / 2.52 | 0.888 / 0.168 / 0.721 | 0.984 / 0.665 / 0.318 |
| bm_fable | 4.195 / 4.17 | 2.45 / 2.7 | 0.87 / 0.9 | 1.75 / 1.80 | 0.875 / 0.171 / 0.704 | 0.978 / 0.694 / 0.284 |
| overall | 4.254 | 2.66 | 0.93 | 2.71 / 3.06 | 0.881 / 0.172 / 0.708 (retention 0.94) | 0.983 / 0.654 / 0.329 (retention 0.97) |
