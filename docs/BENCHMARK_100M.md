# Benchmark: our 7m-LCV vs 100M Pocket TTS vs open-Supertonic 2 (and fastdec)

**Question (user):** against the **100M Pocket TTS** (the full Kyutai model), is our
7m better? If not, train better. Also compare the **fastdec** decoder and check the
other codecs. No 100M-class model is shipped; our published model is the 7m-LCV
(`sivasub987/paradee-voice-pocket-7m`, CC-BY-4.0, 64 MB).

## 1. Setup

- **LCV acted set:** first **30** reader-disjoint CC0 test readers; reference = first
  6 s; 5 held-out sentences; same text/seed for all models.
- **Real probe:** 4 public speakers (`3752, 2803, 2086, 251`); `ref_main`; 5
  held-out sentences; same text/seed.
- **Identity:** ECAPA and WavLM cosine to the reference (`gen_same`), plus
  normalized score against the same-speaker anchor / cross-speaker baseline
  (mean of `anchor_same` and `real_diff` shown for context). Higher is better.
- **Naturalness:** UTMOS22 / UTMOSv2 on the 4-speaker real set (20 clips/model).
  No human MOS; no WER in this table (ASR spot-checks were clean; fastdec ASR clean).
- **Models:** our 7m-LCV (LCV 628 voices, 2.32 h, 1000 steps); our clean s500
  (LCV + 5 clean long refs); 100M Kyutai Pocket TTS (`english_2026-10`, stock);
  open-Supertonic 2 (115M, 44.1 kHz, `fdemelo/open-supertonic2-pytorch`, encoders
  only, no refinement); fastdec decoder attached to our 7m-LCV.

## 2. Identity results

### LCV acted, 30 readers

| Model | Params / license | ECAPA gen / norm | WavLM gen / norm |
|---|---|---:|---:|
| **Our 7m-LCV** | 16.6M total / CC-BY-4.0 | .457 / .523 | .936 / .895 |
| Our clean s500 (LCV+5 long refs) | 16.6M / CC-BY-4.0 | .456 / .521 | .937 / .897 |
| Our LibriTTS s500 (LCV+LibriTTS 7.1 h, step 500) | 16.6M / CC-BY-4.0 | .446 / .506 | .933 / .883 |
| Our LibriTTS s1500 (best valid; step 1500) | 16.6M / CC-BY-4.0 | .409 / .456 | .918 / .848 |
| **Pocket 100M** | 100M / CC-BY-4.0 gated | **.552 / .656** | **.945 / .918** |
| open-Supertonic 2 | 114.5M / OpenRAIL-M | .201 / .163 | .856 / .672 |

(anchor_same ECAPA .793, WavLM .971; real_diff .089 / .628)

### Real probe, 4 speakers

| Model | ECAPA gen / norm | WavLM gen / norm | UTMOS22 / UTMOSv2 |
|---|---:|---:|---:|
| **Our 7m-LCV** | .547 / .769 | .952 / 1.042 | 4.30 / 3.01 |
| Our clean s500 | .537 / .746 | .954 / 1.056 | 4.31 / 3.05 |
| Our LibriTTS s500 | .546 / .769 | .952 / 1.045 | — |
| Our LibriTTS s1500 (best valid) | .511 / .689 | .949 / 1.033 | — |
| **Pocket 100M** | **.660 / 1.027** | **.960 / 1.095** | **4.37 / 3.35** |
| open-Supertonic 2 | .288 / .207 | .915 / .815 | **4.47 / 3.55** |

(anchor_same ECAPA .665, WavLM .947; real_diff .157 / .739)

## 3. Findings (honest)

1. **100M is better than our 7m — clearly on ECAPA, modestly on WavLM/UTMOS.**
   - LCV: +.095 ECAPA (norm +.133), +.009 WavLM (norm +.023).
   - Real: +.113 ECAPA (norm +.258), +.008 WavLM (norm +.053), +.07 UTMOS22 /
     +.34 UTMOSv2.
   - So **“if not better, train better” applies**: the gap is real, but much smaller
     than the 6× parameter difference for WavLM/naturalness; ECAPA/speaker identity
     is where the 100M wins.
2. **Our 7m is the closest compact cloner** in this comparison: 16.6M total,
   64 MB fp32, on-device CPU RTF ~0.12; clean s500 ≈ old 7m. **Training more with
   LibriTTS-R did not improve our harness**: step 500 neutral (LCV .446 vs .457;
   real .546 vs .547), step 1500 (best valid, loss 1.0804) **worse** (LCV .409,
   real .511; WavLM .918/.949); step 2000 valid 1.0858 worse still. So the
   LCV+LibriTTS mix/2000 steps is **not adopted**; our published 7m-LCV remains
   the best checkpoint for this harness. The 100M is 235 MB fp32 class and not
   shipped.
3. **open-Supertonic 2 is the most natural (UTMOS 4.47/3.55) but clones our test
   voices less well** (ECAPA .201/.288; WavLM .856/.915) despite 115M. Its claimed
   WavLM .875 on 229 held-out VCTK speakers is consistent with our WavLM .86–.92;
   the ECAPA gap and our acted/real probes show it is not a drop-in win. It is also
   OpenRAIL-M, with some non-commercial encoder training data — not a licence
   escape from Pocket. Could still be a useful **teacher** for naturalness.
4. **fastdec-7m**: attach works on our 7m-LCV (drifting base), but it **hurts
   identity and naturalness** for a small size/speed gain — see §4.
5. **Codec analysis:** our 16.6M is 12.37M Mimi + 4.25M flow LM; alternatives you
   sent are larger or more restrictive (MOSS Nano 22M Apache, WideCodec 3.7 GB
   Apache, BiCodec NC-SA in 0.5B, Supertonic 115M OpenRAIL). Details and exact
   parameter breakdown: [`CODEC_OPTIONS.md`](CODEC_OPTIONS.md).

## 4. fastdec-7m comparison (on our 7m-LCV)

`fdemelo/pocket-tts-fastdec-7m`: 2.05M causal conv decoder, 8.2 MB, CC-BY-4.0;
replaces the Mimi decoder (2.61M) while keeping the Mimi encoder. Attached to our
model: total **16.61M → 16.04M** (−0.57M), generation on this CPU ~10–14% faster
(news .52→.46 s, old .88→.76 s, sg .54→.46 s, user .51→.44 s). Same prompts/seed:

| Ref | Stock ECAPA / WavLM | Fast ECAPA / WavLM | Stock UTMOS22/v2 | Fast UTMOS22/v2 | ASR |
|---|---|---:|---:|---:|---|
| newsreader long | .567 / .985 | .483 / .975 | 4.40 / 3.64 | 4.18 / 2.61 | clean |
| old storyteller long | .495 / .952 | .383 / .947 | 4.00 / 2.64 | 3.71 / 2.27 | clean |
| SG auntie long | .523 / .919 | .388 / .847 | 3.83 / 2.93 | 3.11 / 2.00 | clean |
| user 15 s (private) | .336 / .956 | .314 / .943 | 3.99 / 3.42 | 3.84 / 2.71 | clean |

**Verdict:** fastdec is a real speed/decoder-trim path for very low-power CPUs
(its target is Raspberry Pi), but **on our model it is worse for cloning and
naturalness**; do not use it as the default. It was trained for the refl 7m base;
our base is drifting, so retraining the fast decoder on our weights/latents could
reduce the gap, but it is not worth shipping before that. Keep the stock Mimi
decoder for quality; offer fastdec only as an optional low-power mode with warnings.

## 5. Train better (running)

- **LibriTTS-R + LCV 7m:** LCV 628 voices (2.32 h) + LibriTTS-R train.clean.100
  subset (86 speakers, 5.67 h; CC-BY-4.0), **7.11 h train**, 2000 steps, batch
  8×8, lr 5e-5, from official 7m; valid = LCV 132 + LibriTTS 478. `run_dir`:
  `/data/runs/pocket_libritts_7m`; log `results/pocket_libritts_train.log`.
- Goal: improve general-voice (real) identity without losing LCV; evaluate at
  checkpoints and final on the same LCV 30 + real 4 harness; results appended here
  and to the model card. (No 100M-class model shipped.)
- Next if the gap remains: identity/prompt-consistency objective; larger clean
  corpus (HiFiTTS-2 / full LibriTTS-R); distill 100M/Supertonic naturalness or
  use 100M only as teacher; compact encoder/tokenizer work (`CODEC_OPTIONS.md`).

## 6. Reproduce

Scripts: `scripts/gen_pocket_eval.py` (LCV/real generation for 100M or local config),
`scripts/eval_supertonic.py`, `scripts/eval_generated_identity.py`,
`eval_supertonic`/`gen_pocket_eval`/
`eval_generated_identity` Modal stages in `modal_app.py`. Raw reports:
`results/bench100m/`, `results/fastdec/`, `results/eval_fastdec/`.
