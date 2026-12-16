# Real-Speaker External Probe — Phase-1 Offline Continuous ONNX Prototype on LibriTTS-R

Status: **complete (research external-validity probe)**. Date: 2026-12-15.
Task: `task-8` (real-speaker external probe). Owner: `real-speaker-probe`.
Artifacts: [`results/real_speaker_probe/`](../results/real_speaker_probe/README.md) ·
Code: [`scripts/real_speaker_prepare.py`](../scripts/real_speaker_prepare.py),
[`scripts/real_speaker_synthesize.py`](../scripts/real_speaker_synthesize.py),
[`scripts/real_speaker_eval.py`](../scripts/real_speaker_eval.py),
[`scripts/real_speaker_posthoc.py`](../scripts/real_speaker_posthoc.py),
[`scripts/real_speaker_figures.py`](../scripts/real_speaker_figures.py),
[`modal_real_eval.py`](../modal_real_eval.py).

> **One-paragraph verdict.** On six unseen real speakers (LibriTTS-R dev.clean, CC BY 4.0), the
> Phase-1 offline ONNX prototype (9.39 MB int8 bundle, single-reference cloning) produces
> **intelligible, natural-sounding speech** (faster-whisper large-v3 WER **0.95%**, CER 0.29%;
> UTMOS22-strong **4.365**, UTMOSv2 3.414 — at or above the real-speech anchors) but **does not
> clone identity**. With the Phase-1 primary encoder (ECAPA) the generated target-vs-reference
> similarity is **0.201 per clip / 0.218 centroid** against a **real same-speaker upper anchor of
> 0.676 / 0.821** and a **real different-speaker floor of 0.141**: normalized identity transfer is
> **0.076** (all-other-speaker floor) and **0.012** (gender-matched floor), versus **0.235 / 0.213**
> for an apples-to-apples synthetic Kokoro control run with the same code, runtime and target
> sentences. Per-speaker transfer is highly uneven: two speakers show partial transfer (ECAPA
> same-gender-normalized 0.58 and 0.33), one is at floor, and two are **below** the same-gender
> cross-speaker floor. WavLM is much more lenient (generated-vs-reference 0.828 vs floor 0.662;
> normalized 0.670 all-floor / 0.535 gender-matched) but its gender-matched false-accept rate on
> generated clips is 21%, so most of that margin is "same gender/recording style", not individual
> identity. Both encoders rank the six speakers consistently (r = 0.89). Additional real-domain
> gaps: male F0 transfers well but female F0 is under-shot by 13–19%; generated rate is a near-fixed
> ~152 words/min that does not follow reference rate (duration ratio **1.184**); HNR is 1.2 dB
> below real speech; spectral centroid is ~650 Hz brighter than real speech (close to the Kokoro
> teacher's, not the real reference's). The Phase-1 synthetic result therefore **overstates
> real-speaker identity transfer**, while intelligibility/naturalness proxies do not detect the
> failure. This is a research probe; cloned real-speaker outputs must not be released.

---

## 1. Question and scope

Phase-1 trained the continuous-conditioning pilot on **28 synthetic Kokoro voices** and evaluated
on four unseen synthetic dev/test voices. Its headline identity result (ECAPA target-vs-reference
**0.443 per clip / 0.483 centroid** on synthetic test voices, cross-voice floor 0.168, teacher
0.916; dev 0.218) says nothing about *real human* speakers: real recordings add channel/room
variation, natural disfluency and pitch/rate diversity, and real same-speaker ECAPA similarity is
itself lower than Kokoro's same-voice similarity. This probe asks:

1. What does the **current offline ONNX prototype** (`models/continuous_pilot/synthesis_int8.onnx`
   + `models/encoder/encoder_int8.onnx`, runtime `ParadeeVoice(backend='continuous')`) do on
   **real unseen speakers** when cloned from a single 7 s reference?
2. How do real-speaker identity, intelligibility, naturalness and acoustic descriptors compare
   with **anchors measured in the same real domain**, with the **synthetic control** under the same
   protocol, and with the **published Phase-1 numbers**?
3. Is the failure the same as in synthetic data (speaker-dependent weak transfer), and what is the
   concrete **domain gap**?

Not in scope: human listening/MOS, real-speaker training (Phase-1b), voice design, direction,
emotion/events, other languages, or release of cloned voices.

## 2. Data, provenance and consent

**Corpus:** LibriTTS-R `dev.clean` (subset of the 40-speaker dev set), Hugging Face repo
[`mythicinfinity/libritts_r`](https://huggingface.co/datasets/mythicinfinity/libritts_r),
pinned revision `0d1718db351207d5a493135a62d5ed8cc4733830`; two of four parquet shards downloaded
with SHA-256 verification:
`dev.clean-00000-of-00004.parquet` (`9a28bb17…`), `dev.clean-00001-of-00004.parquet` (`1e6518ed…`).
**Licence:** CC BY 4.0. **Citation:** Koizumi et al. (2023), *LibriTTS-R: A Restored Multi-Speaker
Text-to-Speech Corpus*, Interspeech 2023; derived from LibriTTS (Zen et al., 2019) / LibriSpeech
(Panayotov et al., 2015), read from LibriVox public-domain audiobooks. Speaker gender and LibriVox
reader names were verified against LibriSpeech `SPEAKERS.TXT`
([`s3prl/librispeech_metadata`](https://huggingface.co/datasets/s3prl/librispeech_metadata),
sha256 `3350f093…`); all six speakers are in the `dev-clean` subset.

**Consent caveat (important).** LibriVox readers consented to public distribution of their
recordings, **not explicitly to voice cloning**. LibriTTS-R is suitable for research evaluation
under CC BY 4.0 with attribution, but these cloned outputs are a **research external-validity
probe**, must not be released or attributed to the speakers, and any product use requires a
consent/disclosure review (see [`docs/LICENSING.md`](LICENSING.md) §LibriTTS/-R; the data-eval
research note lists LibriTTS-R as "commercial-clean, no cloning consent").

**Speakers (6, 3 M / 3 F; ≥153 dev.clean utterances each, selected before listening):**

| Speaker | Gender | LibriVox reader | rows | clean ref (`ref_main`) | anchors |
|---|---|---:|---:|---|---:|
| `3752` | M | Mark Welch | 272 | `3752_4943_000009_000000`, 6.96 s | 20 |
| `2803` | M | aquielisunari | 186 | `2803_154328_000038_000000`, 6.92 s | 20 |
| `2086` | M | Nicodemus | 153 | `2086_149220_000004_000005`, 6.96 s | 20 |
| `2035` | F | Sharon Bautista | 209 | `2035_147961_000032_000001`, 7.00 s | 20 |
| `5895` | F | iamartin | 190 | `5895_34615_000013_000004`, 7.16 s | 20 |
| `1988` | F | Ransom | 211 | `1988_147956_000002_000001`, 6.96 s | 20 |

- **Reference clips:** one natural single utterance per speaker (`ref_main`, 6.92–7.16 s), plus,
  for four speakers (`3752`, `2803`, `2035`, `1988`): a natural ~3 s clip (`ref_short`,
  2.96–3.00 s), a natural ~10 s clip (`ref_long`, 9.88–10.08 s), and noisy versions derived from
  `ref_main` — white Gaussian noise at 10 dB / 5 dB SNR (`ref_noisy10`, `ref_noisy5`), and a
  competing speaker at 10 dB SIR (`ref_speech10`, another selected speaker's clean reference).
  Exact utterance IDs, transcripts, noise seed and interference speakers are in
  `results/real_speaker_probe/data/dataset_provenance.json`.
- **Real anchors:** 20 held-out LibriTTS-R utterances per speaker (120 total; 3–12 s, evenly spaced
  across the sorted utterance list, **disjoint from all reference-condition source utterances**).
  These supply the real same-speaker upper reference and real different-speaker lower reference.
- **Target sentences:** the first 20 rows of upstream
  [`vendor/paradee/training/data/heldout_200.jsonl`](../vendor/paradee/training/data/heldout_200.jsonl)
  (`held_000`–`held_019`), using the upstream G2P **phoneme strings** (no re-G2P) — identical
  targets/texts/phonemes to the Phase-1 compact ONNX pilot (`results/onnx_pilot/manifest.jsonl`,
  verified by assertion). Held-out prompt texts are WikiText-derived research-only prompts (see
  `docs/LICENSING.md`); target audio here is synthetic, not redistributed real audio.
- **Synthetic control:** the same 8 Kokoro voices as the Phase-1 compact ONNX pilot
  (`af_nicole`, `am_michael`, `bf_alice`, `bm_lewis` dev; `af_bella`, `am_fenrir`, `bf_emma`,
  `bm_george` test), each cloned from its **single `ref_0.wav`** (5.45–13.62 s) and rendered on the
  same 20 targets with the same runtime/script. This deliberately mirrors the real single-reference
  protocol; the synthetic teacher anchor is the Kokoro render of the same target vs the same
  `ref_0` (teacher audio from `/data/runs/onnx_pilot_eval/teacher`, 160 clips).

Sizes: **380 generated clips** (120 real primary = 6×20; 100 real sensitivity = 4×5 targets×5 extra
conditions; 160 synthetic) + 120 real anchors + 26 real reference clips + 8 synthetic refs + 160
teacher renders = **694 clips** evaluated. All audio is 24 kHz mono PCM16 WAV.

## 3. Protocol

1. **Enrolment + synthesis:** `ParadeeVoice(backend='continuous', model_dir='models/continuous_pilot',
   assets_dir='assets/paradee_v13')`; `clone_voice(ref)` computes the 290-d feature (compact ONNX
   encoder embedding of the 16 kHz log-mel + explicit acoustic descriptors); `speak(phonemes=...,
   speed=1.0)` runs the int8 synthesis ONNX graph. Model SHA-256: synthesis_int8
   `c11c5800…`, encoder_int8 `d7ca59bc…`; 380/380 clips synthesized, RTF 0.060 on CPU, 0 NaN/Inf,
   0 clipped, peaks ≤ 0.795 (`results/real_speaker_probe/synthesis_report.json`).
2. **Evaluation on Modal L4** (`modal_real_eval.py --stage eval`, 1044 s, ≤3600 s budget): ECAPA
   (`speechbrain/spkrec-ecapa-voxceleb`) and WavLM-Base-Plus X-Vector
   (`microsoft/wavlm-base-plus-sv`); faster-whisper `large-v3` (beam 5, English, temperature 0,
   normalised WER/CER); UTMOS22-strong (`tarepan/SpeechMOS:v1.2.0`, 5 reps for UTMOSv2
   `sarulab-speech/UTMOSv2` fusion_stage3 fold0); librosa.pyin F0, upstream-definition HNR 2–4 kHz,
   spectral centroid/rolloff/flatness/tilt, duration/speaking rate, clipping/NaN.
3. **Identity protocols** (all raw cosines are encoder-specific and read against the same encoder's
   anchors):
   - *trial*: each clip/utterance vs its own reference and vs every other speaker's reference;
     anchors are the real anchor utterances treated identically (and the teacher targets for the
     synthetic domain); pooled same/diff trials give ROC-AUC, EER, Platt calibration.
   - *pairwise*: all real-anchor pairs within vs across speakers (and teacher pairs).
   - *per-clip / centroid*: mean cosine of generated clips to the reference; cosine of the
     generated centroid to the reference; cross-voice floor = generated clips vs other speakers'
     references.
   - *normalized similarity*: `(raw − diff_mean)/(same_mean − diff_mean)`; 0 = cross-speaker mean,
     1 = same-speaker mean. Reported against both the **all-other-speaker floor** and the stricter
     **gender-matched cross-speaker floor** (`scripts/real_speaker_posthoc.py`), since generated
     voices tend to preserve gender/pitch register.
   - *decision calibration*: Platt `P(same speaker | cosine)` fitted on anchor trials, then applied
     to generated clips; fraction with P>0.5, fraction above the real-anchor EER threshold and the
     1%-FPR threshold; false-accept control = generated clips vs other speakers' references.
4. **Reproduce:** see [`results/real_speaker_probe/README.md`](../results/real_speaker_probe/README.md).
   Commands run: `python3 scripts/real_speaker_prepare.py --out results/real_speaker_probe/data` →
   `.venv/bin/python scripts/real_speaker_synthesize.py --root results/real_speaker_probe` →
   `modal volume put -f …` (data, audio, synthesis_report) →
   `modal run modal_real_eval.py --stage eval --utmos-reps 5 --n-boot 1000 --acoustic-workers 12`
   (preflight `--stage smoke` passed in 95 s; `eval_smoke/`) →
   `scripts/real_speaker_posthoc.py`, `scripts/real_speaker_figures.py`.

**Calibration is the main methodological point.** Raw ECAPA on real speech is not on the synthetic
scale: real same-speaker cross-sentence cosine is **0.676** (trial) / **0.658** (pairwise) vs
**0.861 / 0.862** for Kokoro same-voice; real different-speaker floor is **0.162** vs **0.119**
synthetic; real same-gender different-speaker floor is **0.195** vs opposite-gender **0.139**
(WavLM: same-gender 0.687 vs opposite 0.508). A raw 0.30 therefore means "~24% of the synthetic
identity margin" but only "~2% of the real, gender-matched margin".

## 4. Anchors and calibration (same encoder, same protocol)

| Encoder / domain | Anchor type | Same mean | Different mean | Gap | ROC-AUC / EER | Pairwise same / diff |
|---|---|---:|---:|---:|---|---|
| ECAPA / **real** | real utterances vs own ref (trial) | **0.676** | **0.162** (same-gender 0.195, opp. 0.139) | 0.514 | 0.993 / **4.2%** | 0.658 / 0.157 |
| ECAPA / synthetic | Kokoro teacher targets vs ref_0 (trial) | **0.861** | **0.119** (same-gender 0.140, opp. 0.103) | 0.742 | 1.000 / **0.0%** | 0.862 / 0.121 |
| WavLM / **real** | real utterances vs own ref (trial) | **0.950** | **0.579** (same-gender 0.687, opp. 0.508) | 0.371 | 0.993 / **5.0%** | 0.948 / 0.573 |
| WavLM / synthetic | Kokoro teacher targets vs ref_0 (trial) | **0.975** | **0.596** (same-gender 0.706, opp. 0.515) | 0.379 | 0.992 / **3.1%** | 0.978 / 0.588 |

- Real anchors: 120 same / 600 different trials; 1,140 same / 6,000 different pairwise.
  Synthetic: 160 same / 1,120 different trials (each target vs the 7 other voice refs); 1,520
  same / 11,200 different pairwise. EER thresholds: ECAPA real trial 0.340 (pairwise 0.316), synthetic 0.725;
  WavLM real 0.897, synthetic 0.945. TPR at 1% FPR: ECAPA real 0.942, synthetic 1.000; WavLM real
  0.867, synthetic 0.731.
- The real domain is harder for ECAPA (same-speaker 0.676 vs 0.861; EER 4.2% vs 0%): natural
  cross-sentence variation and recording conditions reduce same-speaker similarity, so synthetic
  anchors are optimistic. WavLM has a high real cross-speaker floor (0.579) driven strongly by
  gender (0.687 same-gender vs 0.508 opposite-gender), so its raw scores need gender-matched
  controls.
- **Published Phase-1 anchors (for reference):** compact ONNX pilot (5-ref centroid protocol,
  overall dev+test) ECAPA 0.302 per-clip / 0.328 centroid, cross-voice 0.179, teacher 0.918
  (test 0.413 / 0.446; dev 0.191 / 0.210); ECAPA-conditioned PyTorch model test 0.443 / 0.483,
  cross-voice 0.168, teacher 0.916, dev 0.218; baseline upstream teacher-anchor pairwise
  0.903 / 0.182 (ECAPA) and 0.983 / 0.648 (WavLM). Our single-ref synthetic control reproduces
  the compact ONNX pilot closely (ECAPA **0.293 / 0.318**, cross 0.157, teacher 0.861), validating
  the protocol against the published number.

## 5. Speaker identity: generated target vs reference

### 5.1 Real unseen speakers (primary, 6 speakers × 20 held-out targets)

| Speaker | G | ECAPA gen per-clip | ECAPA gen centroid | ECAPA other refs (floor) | ECAPA real anchor | ECAPA norm. (all / same-gender) | WavLM gen per-clip | WavLM gen centroid | WavLM other refs | WavLM real anchor | WavLM norm. (all / same-gender) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `3752` | M | 0.007 | 0.008 | 0.147 | 0.719 | **−0.233 / −0.243** | 0.747 | 0.755 | 0.681 | 0.958 | 0.358 / −0.154 |
| `2803` | M | 0.026 | 0.028 | 0.149 | 0.562 | **−0.330 / −0.526** | 0.723 | 0.730 | 0.689 | 0.935 | 0.499 / 0.053 |
| `2086` | M | 0.350 | 0.375 | 0.099 | 0.791 | **0.320 / 0.326** | 0.922 | 0.930 | 0.642 | 0.967 | 0.869 / 0.842 |
| `2035` | F | 0.204 | 0.226 | 0.164 | 0.800 | 0.060 / −0.061 | 0.796 | 0.805 | 0.643 | 0.970 | 0.626 / 0.441 |
| `5895` | F | 0.243 | 0.267 | 0.164 | 0.675 | 0.121 / −0.008 | 0.871 | 0.882 | 0.668 | 0.950 | 0.783 / 0.640 |
| `1988` | F | 0.376 | 0.402 | 0.126 | 0.511 | **0.596 / 0.577** | 0.906 | 0.916 | 0.649 | 0.921 | 0.952 / 0.959 |
| **overall** | | **0.201** [0.174, 0.228] | **0.218** | **0.141** | **0.676** | **0.076 / 0.012** | **0.828** [0.813, 0.841] | **0.836** | **0.662** | **0.950** | **0.670 / 0.535** |

- **ECAPA (Phase-1 primary encoder):** generated-vs-reference **0.201 per-clip / 0.218 centroid**
  vs real same-speaker anchor **0.676 / 0.821** and real different-speaker floor **0.141**. The
  identity margin transferred is **7.6%** against the all-other-speaker floor and **1.2%** against
  the gender-matched floor (per-speaker mean 0.011; mean over all-cross 0.089). 45/120 generated
  clips (37.5%) score **below** the real different-speaker mean; only 18.3% exceed the real
  gender-matched EER threshold (0.366) — and 7.5% of same-gender cross-speaker trials do too.
- **WavLM:** generated-vs-reference **0.828** vs anchor **0.950** and floor **0.662**. Its raw and
  all-floor normalized values (0.670) look much better, but against the gender-matched floor the
  margin is **0.535** (per-speaker mean 0.464), and 21.3% of generated-vs-same-gender-other-ref
  trials also exceed P>0.5 (25.0% of own-ref trials) — the encoder's real-speech cross-speaker
  floor is high (0.687 same-gender), so most of the apparent similarity is shared gender / channel
  / style, not individual identity.
- **Both encoders agree on which speakers work:** per-speaker same-gender-normalized scores
  correlate **r = 0.89** across the six speakers; order is `1988` > `2086` > `5895` > `2035` >
  `3752` > `2803` on ECAPA (WavLM: `1988` > `2086` > `5895` > `2035` > `2803`/`3752`). Two speakers
  show genuine partial transfer (`1988`, `2086`), one is near floor (`5895`), one weak (`2035`),
  and two collapse below the same-gender cross-speaker floor (`3752`, `2803`). Per-clip ECAPA and
  WavLM scores correlate r = 0.884 on the 120 real clips.
- **Decision calibration (real anchors):** ECAPA Platt `P(same)` mean **0.081**; only **1.7%** of
  generated clips have P>0.5 (cross-voice false accepts 0.2%); 23.3% pass the real trial EER
  threshold (0.340), 15.0% pass the real 1%-FPR threshold (0.379). Gender-matched calibration:
  P(same) mean 0.088, 1.7% > 0.5, 18.3% above the threshold vs 7.5% for same-gender cross-speaker
  pairs. WavLM: P(same) mean 0.178, 18.3% > 0.5, 30.0% above its EER threshold (0.897) vs 14.2% of
  cross-reference trials; gender-matched 25.0% vs 21.3%. The generated same-vs-cross separation is
  weak: AUC 0.610 (ECAPA) / 0.782 (WavLM), and AUC(real same-speaker anchor > generated same) =
  **0.979** (ECAPA) / 0.963 (WavLM) — real same-speaker pairs almost always outscore generated
  clips.
- **Generated centroid vs real anchor centroid:** 0.057 (`3752`), 0.156 (`2803`), 0.380 (`2086`),
  0.200 (`2035`), 0.352 (`5895`), 0.373 (`1988`) on ECAPA — again only the better speakers are
  closer to the real voice than to unrelated voices.
- **Qualitative failure mode:** for `3752` and `2803` the generated voice is *less* similar to the
  target reference than the target is to other male speakers (ECAPA gen-vs-own-ref 0.007 / 0.026
  vs same-gender other refs 0.187 / 0.179); WER and UTMOS for these clips are nevertheless near
  perfect (e.g. `real/3752/held_017`: ECAPA −0.047, WER 0.0%, UTMOS22 4.45). This is the central
  disconnect: **clean, natural, intelligible speech in a generic/partly prior voice**, not a clone.

### 5.2 Synthetic control (8 Kokoro voices × 20 targets, single `ref_0`, same runtime/code)

| Voice | split | ECAPA gen per-clip | ECAPA centroid | ECAPA teacher anchor | ECAPA cross floor | ECAPA norm. (all / same-gender) | WavLM gen per-clip | WavLM teacher anchor | WavLM cross floor |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `af_bella` | test | 0.368 | 0.407 | 0.864 | 0.166 | 0.346 / 0.345 | 0.912 | 0.968 | 0.615 |
| `am_fenrir` | test | 0.651 | 0.699 | 0.876 | 0.113 | 0.700 / 0.704 | 0.950 | 0.983 | 0.634 |
| `bf_emma` | test | 0.219 | 0.234 | 0.821 | 0.165 | 0.101 / −0.026 | 0.669 | 0.988 | 0.683 |
| `bm_george` | test | 0.382 | 0.413 | 0.878 | 0.116 | 0.320 / 0.299 | 0.846 | 0.968 | 0.597 |
| `af_nicole` | dev | 0.184 | 0.197 | 0.847 | 0.172 | 0.090 / 0.105 | 0.805 | 0.968 | 0.655 |
| `am_michael` | dev | 0.005 | 0.005 | 0.872 | 0.199 | −0.071 / −0.070 | 0.730 | 0.970 | 0.661 |
| `bf_alice` | dev | 0.400 | 0.444 | 0.853 | 0.137 | 0.357 / 0.273 | 0.829 | 0.983 | 0.710 |
| `bm_lewis` | dev | 0.134 | 0.145 | 0.874 | 0.187 | 0.062 / 0.057 | 0.725 | 0.971 | 0.643 |
| **overall** | | **0.293** | **0.318** | **0.861** | **0.157** | **0.235 / 0.213** | **0.808** | **0.975** | **0.650** |

- Synthetic transfer is also speaker-dependent (same pattern as Phase-1): `am_fenrir` 0.699
  centroid, `bf_alice` 0.444, `af_bella` 0.407 vs `am_michael` 0.005, `bm_lewis` 0.145. Our
  single-ref run reproduces the published compact ONNX pilot (0.302/0.328 overall; test
  0.413/0.446; dev 0.191/0.210), so the real/synthetic comparison uses one protocol.
- Calibrated on teacher anchors: ECAPA P(same) mean 0.105; **11.3%** of synthetic generated clips
  have P>0.5 (cross-voice false accepts 0%); 0% exceed the very strict synthetic EER threshold
  (0.725). WavLM: 8.1% > 0.5 under the all-other-voice calibration (cross 0.9%); 9.4% > 0.5
  (same-gender cross 0.8%) under the gender-matched calibration. So even in the synthetic domain, only ~1 in 9 clips
  would be accepted as the target speaker by a real-anchor-calibrated ECAPA system; on real
  speakers that falls to **~1 in 60** (1.7%), and to ~0 against the gender-matched threshold
  (18.3% vs 7.5% pass rate at the 5%-EER operating point).
- WavLM behaves differently in the two domains: raw similarity is similar (0.828 real vs 0.808
  synthetic) while ECAPA drops from 0.293 to 0.201; under gender-matched normalization WavLM's
  transfer is *higher* on real (0.535 vs 0.380). We read this as WavLM being more sensitive to
  coarse traits (gender, pitch register, speaking style, recording type) that TTS preserves, and
  less to fine-grained identity; ECAPA is the stricter, Phase-1-primary measure. Neither encoder
  places generated clips near the same-speaker anchor.

### 5.3 Reference-length and noisy-reference sensitivity (4 speakers × 5 targets)

| Condition | ECAPA gen vs cond. ref | ECAPA real anchor vs cond. ref | ECAPA gen vs clean ref | ECAPA norm. (cond. anchors) | WavLM gen vs cond. ref | WavLM real anchor vs cond. ref | WavLM gen vs clean ref | WavLM norm. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean ~7 s (`ref_main`) | 0.156 | 0.648 | 0.156 | −0.034 | 0.801 | 0.946 | 0.801 | 0.639 |
| clean ~3 s (`ref_short`) | 0.120 | 0.559 | 0.127 | −0.008 | 0.792 | 0.927 | 0.811 | 0.666 |
| clean ~10 s (`ref_long`) | 0.139 | 0.694 | 0.136 | −0.101 | 0.800 | 0.957 | 0.806 | 0.621 |
| AWGN 10 dB (`ref_noisy10`) | 0.073 | 0.491 | 0.179 | −0.067 | 0.726 | 0.899 | 0.737 | 0.519 |
| AWGN 5 dB (`ref_noisy5`) | 0.061 | 0.442 | 0.190 | −0.106 | 0.696 | 0.868 | 0.720 | 0.505 |
| competing speaker 10 dB SIR (`ref_speech10`) | 0.109 | 0.580 | 0.154 | −0.154 | 0.813 | 0.939 | 0.800 | 0.656 |

- **Reference length:** 3 s vs 7 s vs 10 s changes generated identity only marginally (ECAPA
  gen-vs-ref 0.156 → 0.120 / 0.139; WavLM 0.801 → 0.792 / 0.800). The 3 s reference also lowers the
  real-anchor ceiling (0.648 → 0.559), i.e. part of the drop is the harder reference, not the
  cloner. A 10 s reference does **not** improve generated identity (0.139 vs 0.156), even though
  real anchors improve (0.694).
- **Noisy reference:** AWGN lowers the reference's own ECAPA/ WavLM match (real anchors vs noisy
  ref: 0.491 / 0.442 ECAPA; 0.899 / 0.868 WavLM), as expected. Against the **clean** reference,
  ECAPA generated identity is actually unchanged or slightly higher (0.179 / 0.190 vs 0.156
  baseline — noisy references did not hurt ECAPA-measured identity; the acoustic descriptors react
  to noise but the compact encoder dominates); WavLM shows a small degradation (0.737 / 0.720 vs
  0.801). Competing-speaker interference at 10 dB SIR has the least effect (ECAPA gen-vs-clean
  0.154; WavLM 0.800). Since identity is at/near floor for all clean conditions, the probe cannot
  show a meaningful identity loss from short/noisy references — the model has little identity to
  lose. **Intelligibility and naturalness are robust** across all reference conditions: WER 1.15%–
  1.72% (the clean `ref_main` subset is 1.44% on the same 5 targets); UTMOS22 4.34–4.38 and UTMOSv2
  3.34–3.41 (no meaningful change). Noisy *reference* audio is not passed through to the output.

## 6. Intelligibility — faster-whisper large-v3 (normalised WER/CER)

| Group | n | WER (95% CI) | CER |
|---|---:|---|---:|
| **Real generated, primary** | 120 | **0.95%** [0.46, 1.43] | 0.29% |
| Real generated, sensitivity (5 extra reference conditions) | 100 | 1.32% [0.80, 1.92] | 0.87% |
| Synthetic control generated | 160 | 1.04% [0.61, 1.54] | 0.46% |
| **Real anchors (LibriTTS-R utterances, real-speech ASR floor)** | 120 | **2.24%** [1.52, 3.00] | 0.70% |
| Synthetic teacher (Kokoro renders, synthetic reference) | 160 | 2.14% [1.50, 2.81] | 0.95% |

- Real generated per-speaker WER: `3752` 0.86%, `2803` 0.86%, `2086` 1.14%, `2035` 1.14%,
  `5895` 0.86%, `1988` 0.86%. **107/120** clips have WER 0; errors are confined to three target
  sentences: `held_001` (one clip: "Type Ia" → "type IS"), `held_004` (6 clips: "Ten priests… and
  90 (moderate) socialists…" → "10 priests … 90 … socialists"), `held_008` (6 clips: "20 C
  type 'Desert Gold' cars" → "20C-type desert gold cars"). They are number/formatting/rare-word
  normalisation issues, not intelligibility failures; **0 clips have WER ≥ 0.5** and none are empty.
- WER is *below* both the real-speech anchor (2.24%) and the Kokoro teacher renders (2.14%) because the 20 held-out sentences are
  clean, read-style WikiText sentences, whereas the LibriTTS-R anchors contain natural
  disfluencies/restarts and the teacher renders contain the same rare-number issues. The baseline
  upstream model scored 2.66% WER on all 200 held-out sentences; on this 20-sentence subset the
  generated audio is at least as intelligible as real read speech. **Intelligibility is not the
  bottleneck.**
- Sensitivity by reference condition (5 targets, 4 speakers, 20 clips each): `ref_main` 1.58%,
  `ref_short` 1.44%, `ref_long` 1.72%, `ref_noisy10` 1.15%, `ref_noisy5` 1.15%,
  `ref_speech10` 1.15%.

## 7. Naturalness — UTMOS22-strong and UTMOSv2 (1–5)

| Group | n | UTMOS22-strong mean [95% CI] | UTMOSv2 mean [95% CI] |
|---|---:|---|---|
| **Real generated, primary** | 120 | **4.365** [4.343, 4.388] | **3.414** [3.386, 3.443] |
| Real generated, sensitivity | 100 | 4.353 [4.323, 4.384] | 3.386 [3.357, 3.416] |
| Synthetic control generated | 160 | 4.389 [4.375, 4.402] | 3.424 [3.396, 3.454] |
| Real anchors (real speech) | 120 | 4.269 [4.234, 4.302] | 3.256 [3.208, 3.303] |
| Real clean reference clips | 6 | 4.301 [4.189, 4.413] | 3.291 [3.038, 3.516] |
| Synthetic teacher (Kokoro) | 160 | 4.210 [4.149, 4.276] | 3.419 [3.358, 3.486] |
| Synthetic reference clips | 8 | 4.179 [3.841, 4.397] | 3.498 [3.164, 3.742] |

- Real generated clips are rated **above** real-speech anchors and above the Kokoro teacher on
  UTMOS22 (4.365 vs 4.269 / 4.210) and similarly on UTMOSv2 (3.414 vs 3.256 / 3.419). Per-speaker
  UTMOS22 is uniform (4.306–4.415). Reference clips with added noise score 1.30–2.20 (as expected
  for the noisy references themselves), while the generated audio from those references stays
  4.34–4.38.
- Both predictors rate generated speech as natural and clean; **neither detects that the voice is
  not the target speaker**. This replicates the known limitation that UTMOS-style proxies reward
  clean TTS and do not measure speaker fidelity. Baseline upstream UTMOS22 on the full 200-sentence
  audit was 4.254 (UTMOSv2 3.353), i.e. the pilot's naturalness matches the released baseline.

## 8. Acoustic diagnostics — F0, HNR, duration, spectrum

| Group | n | dur (s) | F0 mean (Hz) | F0 std (Hz) | voiced frac | HNR 2–4k (dB) | centroid (Hz) | rolloff85 (Hz) | tilt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real generated, primary | 120 | 6.84 | 155.0 | 40.1 | 0.72 | **2.38** | **2336** | 4162 | −2.15 |
| Real anchors (real speech) | 120 | 6.34 | 170.5 | 35.9 | 0.71 | **3.57** | **1687** | 2949 | −2.54 |
| Real clean reference clips | 6 | 6.99 | 167.6 | 32.6 | 0.73 | 4.28 | 1555 | 2733 | −2.78 |
| Real reference clips, all conditions | 26 | 6.82 | 161.1 | 31.9 | 0.70 | 2.60 | 2623 | 4883 | −2.22 |
| Synthetic control generated | 160 | 6.84 | 162.6 | 34.6 | 0.69 | 2.01 | 2490 | 4444 | −2.00 |
| Synthetic teacher | 160 | 7.81 | 156.1 | 30.4 | 0.56 | 2.36 | 2526 | 4604 | −1.81 |
| Synthetic reference clips | 8 | 6.76 | 159.1 | 27.4 | 0.55 | 2.26 | 2508 | 4558 | −1.80 |

- **F0 transfer is register-dependent.** Per-speaker mean F0 (generated / real anchor): `3752`
  125.6 / 124.6; `2803` 120.9 / 114.8; `2086` 135.3 / 136.3 (male F0 transfers within 1–6 Hz);
  `2035` 197.1 / 243.8; `5895` 189.4 / 217.4; `1988` 161.9 / 186.0 (female F0 under-shot by 13–19%,
  pulled toward a lower/neutral register). Across speakers gen F0 correlates with the reference
  (r = 0.98 vs reference F0; r = 0.995 vs anchor mean; RMSE 29.1 / 24.4 Hz, mean |Δ| 23.8 / 17.8 Hz).
  Gender is preserved; female pitch height is not. Synthetic control behaves similarly (r = 0.81,
  RMSE 25.2 Hz; e.g. `bm_lewis` 95→135 Hz, `bf_emma` 185→202 Hz).
- **HNR (buzz):** generated real clips are 1.19 dB below real anchors (2.38 vs 3.57 dB), and
  synthetic generated clips 0.35 dB below teacher (2.01 vs 2.36). Generated audio is therefore more
  buzzy *relative to real speech* than relative to Kokoro. Per-speaker real gen/anchor HNR: `3752`
  1.68/1.09, `2803` 1.55/2.65, `2086` 1.74/2.23, `2035` 3.88/5.98, `5895` 3.45/5.71, `1988`
  1.97/3.78.
- **Spectral domain shift:** generated real-speaker audio has 2336 Hz centroid vs 1687 Hz for real
  anchors and 1555 Hz for the clean references (+38% brighter), and tilt −2.15 vs −2.54/−2.78;
  the synthetic control matches its teacher closely (2490 vs 2526 Hz, −2.00 vs −1.81). The output
  timbre is in the **Kokoro-teacher domain, not the real recording domain** — the model learned a
  house recording style.
- **Speaking rate is a house tempo, not transferred:** generated duration averages 6.84 s against
  an expected 5.85 s from the speakers' real reading rate → **duration ratio 1.184** overall
  (`3752` 1.145, `2803` 0.975, `2086` 1.297, `2035` 1.347, `5895` 1.072, `1988` 1.269; expected
  from 20 real anchors' words/s; using the single reference's implied rate gives ~1.13 overall).
  Generated rate is essentially constant at **149–156 words/min** (~152 wpm) regardless of the
  reference speaker's rate (146–211 wpm): fast readers are slowed down (1.35×), slow readers are
  matched (0.98×). The synthetic control shows the same pattern (gen 6.84 s vs teacher 7.81 s,
  ratio 0.895; per-voice 0.65–1.03; published 0.891). Duration is only weakly conditioned.
- **Sanity:** 380 generated clips, 0 NaN/Inf, 0 clipped (peak ≥ 0.99), 0 silent, max peak 0.795,
  durations 2.68–11.05 s. (Energy dB means differ between generated and real clips because peak /
  loudness normalisation differs; not a comparability claim.)

## 9. Failure examples (real primary; full lists in `eval/failure_examples.json`)

**Lowest ECAPA identity (all with WER 0 and UTMOS22 4.2–4.5):**

| Clip | Speaker | Target | ECAPA | WavLM | WER | UTMOS22 |
|---|---|---|---:|---:|---:|---:|
| `real/2803/held_010` | 2803 (M) | She described it as "an upbeat song." | −0.050 | 0.748 | 0.0% | 4.34 |
| `real/3752/held_017` | 3752 (M) | After telling Thalaba to turn to the darker powers… | −0.047 | 0.701 | 0.0% | 4.45 |
| `real/3752/held_007` | 3752 (M) | The gateway was opened on December 4, 1924, by the Viceroy… | −0.035 | 0.734 | 0.0% | 4.22 |
| `real/3752/held_003` | 3752 (M) | The ashes were later taken to Veluvana… | −0.027 | 0.769 | 0.0% | 4.46 |

The worst-identity speaker (`3752`) has mean ECAPA 0.007 and 10/20 clips below 0, yet mean WER
0.71% and mean UTMOS22 4.40. The failure is **invisible to intelligibility and naturalness
metrics** — only speaker-verification encoders expose it.

**Highest WER** (all number/format issues, ≤12.5%): `real/2086/held_004` 12.5% ("Ten priests…" →
"10 priests … 90 socialists"; the reference is "Ten priests of the Evangelical Lutheran Church of
Finland and 90 (moderate) socialists were executed also."); `held_008` 8.0% across six speakers
("20 C type 'Desert Gold' cars" → "20C-type desert gold cars"); `held_001` 6.7% ("Type Ia" →
"type IS"). No clip exceeds 50% WER; no empty hypotheses.

**Lowest UTMOS:** `real/2035/held_004` UTMOS22 3.92, `real/5895/held_015` 4.02, `real/2035/held_004`
UTMOSv2 3.14; the same `held_004` sentence is hardest for both ASR and UTMOS — a text/pronunciation
difficulty, not a voice failure.

**Sensitivity failures:** no new failure modes; across all six reference conditions, WER stays
≤1.72%, UTMOS22 4.34–4.38, and identity remains in the same weak band (ECAPA gen-vs-condition-ref
0.061–0.156). The "high-identity" speakers in the post-hoc table are `1988` and `2086`; the
low-identity ones are `3752` and `2803` (their generated clips are closer to other male speakers'
references than to their own).

## 10. Domain gap — real vs synthetic (same runtime, same targets, same code)

| Metric | Real unseen speakers | Synthetic control | Real upper anchor | Synthetic upper anchor |
|---|---:|---:|---:|---:|
| ECAPA gen-vs-ref per-clip | **0.201** | **0.293** | 0.676 (real same-speaker) | 0.861 (teacher) |
| ECAPA gen-vs-ref centroid | 0.218 | 0.318 | 0.821 | 0.923 |
| ECAPA cross-voice floor | 0.141 | 0.157 | — | — |
| ECAPA normalized (all-cross) | **0.076** | **0.235** | 1.0 | 1.0 |
| ECAPA normalized (same-gender floor) | **0.012** | **0.213** | 1.0 | 1.0 |
| ECAPA % generated clipping P(same)>0.5 | 1.7% (cross 0.2%) | 11.3% (cross 0.0%) | — | — |
| WavLM gen-vs-ref per-clip | 0.828 | 0.808 | 0.950 | 0.975 |
| WavLM cross-voice floor | 0.662 | 0.650 | — | — |
| WavLM normalized (all-cross) | 0.670 | 0.559 | 1.0 | 1.0 |
| WavLM normalized (same-gender floor) | 0.535 | 0.380 | 1.0 | 1.0 |
| faster-whisper WER | **0.95%** | 1.04% | 2.24% (real speech floor) | 2.14% (teacher) |
| UTMOS22-strong | **4.365** | 4.389 | 4.269 (real speech) | 4.210 (teacher) |
| UTMOSv2 | 3.414 | 3.424 | 3.256 | 3.419 |
| HNR 2–4 kHz (dB) | 2.38 | 2.01 | 3.57 (real speech) | 2.36 (teacher) |
| duration ratio | 1.184 (vs real rate) | 0.895 (vs teacher) | — | — |
| spectral centroid (Hz) | 2336 | 2490 | 1687 (real speech) | 2526 (teacher) |
| F0 mean (Hz) / vs-ref RMSE | 155.0 / 29.1 | 162.6 / 25.2 | 170.5 | 156.1 |

**What the domain gap is (and is not):**

1. **Identity — the main gap.** On the Phase-1 primary metric (ECAPA, all-other-speaker floor) the
   prototype transfers **0.076** of the real identity margin versus **0.235** on synthetic voices —
   roughly one third. Under the stricter gender-matched calibration it transfers **0.012** real vs
   **0.213** synthetic, i.e. essentially nothing on average. The absolute drop (0.201 vs 0.293
   raw) understates the gap, because real same-speaker ECAPA similarity is itself much lower
   (0.676 vs 0.861). The published synthetic test number (0.443 per clip for the ECAPA-conditioned
   model) and compact ONNX pilot (0.302 per clip) therefore **do not transfer to real speakers**;
   real performance is closer to the *hard dev-voice* synthetic level in raw score and well below
   it in normalized identity. The model's synthetic result was already "partial transfer, not a
   cloner"; on real speakers it is mostly **no identity transfer on average**, with 2/6 speakers
   showing partial transfer.
2. **It is speaker-dependent, as in synthetic data — but not the same speakers.** Both encoders
   agree (r = 0.89) that `1988` and `2086` transfer partially (same-gender-normalized ECAPA 0.58 /
   0.33; WavLM 0.96 / 0.84), `5895` is near floor, `2035` weak, and `3752`/`2803` collapse below
   the same-gender cross-speaker floor. This heterogeneity is consistent with the synthetic
   pattern (e.g. `am_fenrir` 0.65 vs `am_michael` 0.005); with only 6 speakers and one reference
   each, we cannot yet predict which real voices will transfer.
3. **Encoder disagreement (calibration lesson).** WavLM gives a much rosier picture (normalized
   0.670 all-floor / 0.535 gender-matched; 25% of generated clips pass a gender-matched P>0.5
   threshold) than ECAPA (0.076 / 0.012; 1.7% pass). The gap is largely a **floor effect**: WavLM's
   real same-gender cross-speaker similarity is 0.687, so generated clips that preserve gender and
   coarse style score high without identifying the individual; its false-accept rate at P>0.5 is
   21.3%. Raw WavLM on real speech must not be read on the synthetic scale, and any future gate
   should report both encoders plus same-gender floors. ECAPA (Phase-1 primary) is the more
   conservative and discriminative real-speech measure here.
4. **Intelligibility and naturalness are not the gap.** WER 0.95% (below real-speech floor and
   teacher), UTMOS22 4.365 (above real anchors), UTMOSv2 3.414 (at teacher/real level): the
   generated speech is clean, intelligible, natural-sounding, and in the synthetic-teacher
   acoustic domain. **Neither ASR nor UTMOS flags the clone failure**; any release gate must use a
   calibrated speaker-verification test.
5. **Attribute/descriptor gaps.** Male F0 transfers well; female F0 is under-shot 13–19% (house
   pitch register compresses toward the training mean). Speaking rate is a near-fixed ~152 wpm
   (duration ratio 1.184; fast speakers slowed 1.35×) rather than following reference rate.
   Generated audio is ~1.2 dB buzzier than real speech (HNR 2.38 vs 3.57 dB) and ~650 Hz brighter
   (spectral centroid 2336 vs 1687 Hz), matching Kokoro's timbre more than the real recording's.
   These are the "domain gap" signatures: the model carries a synthetic house voice, tempo and
   recording style; it only partially moves F0/timbre toward the real reference.
6. **Reference robustness.** Short (3 s) and long (10 s) references do not change the picture
   (identity 0.120–0.156 ECAPA; WER/UTMOS stable); noisy references lower the reference's own
   match but do not further degrade ECAPA-measured generated identity vs the clean reference (WavLM
   shows a small 0.80→0.72 drop). With identity at floor, reference-length/noise robustness cannot
   rescue or meaningfully worsen cloning; intelligibility is robust.

**Implication for Phase-1 claims / Phase-1b.** The external probe confirms the internal synthetic
finding — the prototype is not a usable zero-shot cloner — and sharpens it: (a) synthetic-only
identity numbers overstate real identity transfer (normalized 0.235 → 0.076, same-gender 0.213 →
0.012); (b) the binding limits are real-speaker data/conditioning capacity and a synthetic
house-voice/tempo/timbre prior, not the ONNX export, intelligibility or waveform quality;
(c) speaker-verification gates must use real-speaker anchors (same-gender floors, calibrated
P(same), per-speaker reporting), because WER/UTMOS are insensitive and raw cross-encoder cosines
mislead. Recommended next steps: train/adapt on real speakers (Phase-1b), evaluate with the
same protocol plus human listening, and treat reference length/noise robustness as secondary until
identity transfer moves off the floor.

## 11. Caveats

- **Small, one-corpus sample:** 6 unseen speakers from LibriTTS-R dev.clean (read US-English
  audiobook speech, 24 kHz, studio/restored audio). No spontaneous speech, telephony/noisy
  channels, accented/non-English speakers; accent balance is not controlled. 6 speakers / 20
  targets is enough to reject a cloner claim, not to estimate population transfer precisely.
- **Single clean ~7 s reference** is the offline runtime's enrolment protocol; Phase-1 published
  numbers used 5-reference averaging. Our synthetic control uses the same single-reference
  protocol (and reproduces the published compact ONNX level), but published 5-ref numbers are
  quoted, not re-run.
- **Anchors are dataset utterances from the same speakers/corpus**, not a separate enrollment
  session; they include natural cross-sentence variation (ECAPA real same 0.676, not ~0.9), which
  is exactly why they are the right upper reference. Same-gender floors are stricter and should be
  read alongside the all-other-speaker trial floor.
- **Encoders are VoxCeleb-trained research models** (ECAPA SpeechBrain; WavLM-Base-Plus-SV);
  raw cosines are encoder/protocol-specific, and WavLM's real cross-speaker floor is high.
- **No human MOS/listening.** UTMOS/Whisper are proxies; no naturalness or similarity listening
  test was run.
- **Prompt text:** held-out target sentences come from upstream `heldout_200` (WikiText-derived
  research-only prompts) and include numbers/rare names; WER/CER use upstream normalisation
  (lowercase, non-alphanumeric→space, digits kept) for every group. `held_004`/`held_008`/`held_001`
  drive essentially all errors.
- **Consent/licensing:** LibriTTS-R is CC BY 4.0 (attribute Koizumi et al. 2023); readers did not
  explicitly consent to voice cloning. Outputs are research artifacts; do not release clones,
  do not attribute them to the speakers, and obtain legal/consent review before any product use.
- **Task scope:** Phase-1 offline ONNX prototype as exported on 2026-12-15 (`synthesis_int8` sha
  `c11c5800…`, `encoder_int8` sha `d7ca59bc…`); no model/training-code changes were made for this
  probe.

## 12. Artifacts, audio samples, and reproducibility

- Full metrics: [`results/real_speaker_probe/eval/report.json`](../results/real_speaker_probe/eval/report.json)
  and auto-generated tables [`report.md`](../results/real_speaker_probe/eval/report.md);
  per-clip [`per_clip.jsonl`](../results/real_speaker_probe/eval/per_clip.jsonl); hypotheses
  [`hypotheses.jsonl`](../results/real_speaker_probe/eval/hypotheses.jsonl); failure examples
  [`failure_examples.json`](../results/real_speaker_probe/eval/failure_examples.json);
  gender-matched calibration [`posthoc_same_gender.json`](../results/real_speaker_probe/eval/posthoc_same_gender.json).
  Preflight (`--stage smoke`): [`eval_smoke/`](../results/real_speaker_probe/eval_smoke/).
- Figures: [`figures/`](../results/real_speaker_probe/figures/) — identity domain gap,
  WER/UTMOS, F0 transfer, reference sensitivity.
- **Audio samples** (all under `results/real_speaker_probe/`):
  - references: `data/refs/3752/ref_main.wav`, `data/refs/1988/ref_main.wav`,
    `data/refs/2035/ref_short.wav`, `data/refs/3752/ref_noisy5.wav`, `data/refs/1988/ref_long.wav`
  - real anchors (same-speaker upper): `data/real_anchor/1988/ua_000.wav`, …
  - generated real (primary): `audio/real/3752/held_000.wav` (weak identity), `audio/real/1988/held_000.wav`
    (best transfer), `audio/real/2086/held_004.wav` (worst WER), `audio/real/2803/held_010.wav`
    (lowest ECAPA)
  - sensitivity: `audio/sensitivity/3752/ref_short/held_000.wav`,
    `audio/sensitivity/2035/ref_noisy5/held_000.wav`, `audio/sensitivity/1988/ref_long/held_000.wav`
  - synthetic control: `audio/synth/af_bella/held_000.wav`, `audio/synth/am_michael/held_000.wav`
  - manifests: `data/probe_manifest.jsonl`, `data/real_anchor_manifest.jsonl`,
    `data/heldout_targets.jsonl`, `data/dataset_provenance.json`, `synthesis_report.json`
- Artifacts are also on the Modal volume `paradee-voice` under
  `/data/runs/real_speaker_probe/{data,audio,eval,eval_smoke,synthesis_report.json}`; the eval
  report/embeddings were fetched back to `results/real_speaker_probe/eval/`.
- Reproduce end-to-end: see [`results/real_speaker_probe/README.md`](../results/real_speaker_probe/README.md).
  Local synthesis is deterministic ONNX Runtime CPU; evaluation runs in
  [`modal_real_eval.py`](../modal_real_eval.py) (L4, 1044 s) reusing the baseline-eval caches.

---

## Addendum (Phase 2): does speaker-consistency training transfer to real speakers?

The main probe above evaluates the **Phase-1** compact ONNX bundle
(`synthesis sha c11c5800…`). After Phase-2's ECAPA speaker-consistency training
(see [PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md)), the same 6 real speakers
and 20 held-out sentences were re-synthesised from the same single ~7 s
references with the Phase-2 bundle (`models/continuous_spk`, `synthesis_int8`
8.80 MB; 120 clips, 0 failures, RTF 0.035; `results/real_speaker_probe_phase2/`).
Identity was re-scored against the same real-reference and real-anchor
embeddings (`scripts/real_phase2_identity.py`,
`results/real_speaker_probe_phase2_identity_report.json`).

| Real primary (6×20, single ref) | Phase-1 bundle | Phase-2 speaker-loss bundle |
|---|---:|---:|
| ECAPA gen-vs-ref per-clip | 0.201 | 0.199 |
| ECAPA real diff / generated cross floor | 0.162 / 0.141 | 0.162 / 0.139 |
| ECAPA normalized (0 = real diff, 1 = real anchor) | **0.076** | **0.073** |
| ECAPA generated-same vs generated-cross AUC / EER | 0.610 / 35.8% | 0.621 / 35.8% |
| ECAPA per-speaker same (6 speakers) | .007/.026/.350/.204/.243/.376 | .037/.039/.342/.204/.225/.350 |
| WavLM gen-vs-ref per-clip | 0.828 | 0.837 |
| WavLM normalized | 0.670 | **0.694** (generated-cross variant .447 → .482) |
| WavLM generated-same vs cross AUC / EER | 0.782 / 30.2% | 0.802 / 27.5% |

**Conclusion.** The Phase-2 speaker-consistency loss improved synthetic test
identity substantially (ECAPA 0.443 → 0.495 per clip), but this **does not
transfer to real speakers**: ECAPA real identity is unchanged (normalized .076
→ .073; raw same .199 vs .201) and two speakers move up while others move down
(3752 .007→.037, 2803 .026→.039, but 5895 .243→.225, 1988 .376→.350). WavLM
shows a small improvement (.670 → .694 normalized; AUC .782 → .802) but its
gender-matched false-accept rate remains high and it is the less
speaker-discriminative encoder. The synthetic improvement is therefore
**within-domain/synthetic-manifold adaptation**, not generalisable speaker
cloning. Real-speaker identity remains the binding gap; the next step is
real-speaker training/adaptation with real-speaker, gender-matched anchored
evaluation, not further synthetic-only optimisation.

*Method note:* the normalized values above follow the main report's convention
`(gen_same − real_diff_mean) / (real_anchor_same − real_diff_mean)`; a variant
using the generated cross floor is shown in parentheses for comparison. Both
give the same conclusion.
