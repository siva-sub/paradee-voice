# Prior-project lessons for Paradee Voice

*Evidence review of the Paradee Tamil, Paradee-Hokkien, Maya-transfer and Malay
multi-voice work, prepared 15 Dec 2026 for the new Paradee Voice project.*

Scope: the user's prior implementations at the workspace root (`README.md`,
`PLAN*.md`, `QWEN_TO_KOKORO.md`, `HOKKIEN_*.md`, `RECIPE.md`, `modal_app.py`,
`scripts/`, `experiments/`, `out/`, `comparison*/`, `release_hk/`, `malay_mv/`), the
published [Tamil](https://huggingface.co/sivasub987/paradee-tamil-tts) and
[Hokkien](https://huggingface.co/sivasub987/paradee-hokkien-tts) repositories, and
vendored upstream Paradee. **V** = verified/recomputed here
(`paradee_voice/vendor/research/prior/evidence/verification.json`, `.../probes/`),
**D** = documented but not re-run, **U** = unverified or contradicted. No model was
retrained and no listening test was re-run.

## Bottom line: eight rules the prior work earned

1. **One provenance per training row.** `dur`, `F0`, `N`, `t_en` and audio must come
   from one teacher forward pass on the same text. Mismatched pseudo-intermediates
   produced the withdrawn Maya MV4; a wrong-teacher re-render produced Hokkien
   gibberish while DTW looked acceptable.
2. **A style row is 48 floats, not a speaker.** Paradee's table is only `32 + 16`
   learned dims per voice inside ~7.88M shared parameters. Rows do not generalise to
   unseen speakers, and a voice cannot be cloned by swapping rows.
3. **To add a voice, train a real teacher for it, then distil real intermediates.**
   Every extra voice came from a per-voice Kokoro teacher/voicepack, thousands of
   sentences and mixed fine-tuning. Design voices are a synthetic corpus strategy,
   not real-person cloning.
4. **If the target exposes no aligned intermediates, build a Kokoro-shaped teacher
   first (MAS), never fabricated targets.** Maya 2 and OmniVoice Hokkien needed
   this; Qwen3-TTS could not teach Tamil at all.
5. **DTW, UTMOS, periodicity/HNR/VUV and single-render ASR missed real failures.**
   Text-matched ASR on one bench, listening and provenance/spectral checks caught
   them.
6. **Evaluate with controls, CIs and seeds.** The Hokkien minimal-pair gate failed on
   the original Maya recordings too; a 0.0002 CER gap was called a match; ONNX
   students are stochastic (same input twice differs by 0.05–0.13 abs).
7. **Vocabulary, token order and G2P are part of the model.** `ɭ→l` was baked into
   teacher training; the corrected 4-voice release shipped without its corrected
   vocab/config; removing space tokens moved CER 0.20→0.88.
8. **Zero-shot cloning and emotion are not implemented anywhere prior.** `voice` is
   an integer index; Malay emotion controls are post-hoc `f0_scale`/`energy`/`rate`
   multipliers. Paradee Voice claims need new mechanisms and evidence.

---

## 1. Timeline and outcomes (2026)

| When | Experiment | Recorded outcome (evidence) |
|---|---|---|
| 6 Dec | Maya-2-first plan: Kayal teacher + forced alignment + Paradee v1.1 | Plan only; set harmonic-head renderer, blind-AB primary metric, "published CERs not comparable" (D) |
| 10–11 Dec | Kokoro-Tamil adapter; Track A single voice (`ta_female`) | Load fix: F0≈5 noise → 213 Hz. 12k prompts → **20.71 h**, 11,468 rows, 23 shards. DTW: text 0.77, dec_A 0.428, GAN 0.474/0.498, vhead 0.510/0.500; dur MAE 0.139 fr, F0 RMSE 60 Hz. Head-check 1.9e-7; int8 **8.49 MB**, 31.7× RT (Modal)/27.4× local. Probe HNR 2.06 vs teacher 1.84 dB. FLEURS-100 CER **6.37%** vs teacher 6.38%, MMS 6.42%, Indic Tiny 7.30% (V) |
| 11 Dec | MV2 (`ta_female`, `ta_male`); style 1→2, mixed fine-tune on 41.5 h | Probe F0 291/188 Hz; 43–46× RT; same 8.49 MB; **no per-voice CER** (D/V) |
| 11 Dec | Maya POC → pseudo-intermediate **MV4** (Kayal/Siddhant rows 2–3) | 2×4,000 clips (7.62/7.81 h); renders **"unrecognizable"**, withdrawn 21:25; Maya rows HF energy 0.0003/0.0007, F0 173/152 Hz, peak 0.955 (V) |
| 12 Dec | Qwen3-TTS-0.6B Tamil cloning POC | 3 sentences: 16.1/16.2/63.9 s vs expected 3.9/6.7/6.2 s; CER 1.095/0.873/0.717; rambling. Rejected: no Tamil support (D) |
| 12 Dec | Corrected route: kikiri Maya teachers + `ɭ=26`/`ʉ=27` G2P + Rasa180 + MV180 → **MV4180** | Maya teachers 3 ep Stage 1 / 5 ep Stage 2 (joint-epoch OOM → pre-joint); prefix bug → 40 s renders → fixed; checks 4.10/4.08 s; probe F0 292/181/242/214 Hz; **no per-voice CER/listening/similarity** (D/V) |
| 12–13 Dec | Hokkien teacher (OmniVoice corpus → kikiri Kokoro-Hokkien) | 8,349 prompts → 7.91 h; QC mean CER 0.2012, 62 dropped → **8,287** (7,873/414); 3+3 ep. Bench **0.5968/0.3886/0.4303**. Log: 5 `Epoch[1/3]` starts (first four NaN), 4 Stage-2 starts, 179 NaN lines (steps 10–480); final val 0.243 (V/D) |
| 14–15 Dec | Hokkien student + MV3 + publish | Single (42 shards): DTW 0.387→0.419→0.449→0.466→0.4625; CER **0.3727/0.1997/0.2343** (teacher 0.5968/0.3886/0.4303; OmniVoice 0.2889/0.1995/0.2174). MV3 (68 shards, 1→3): DTW 0.407/0.4515/0.4466; CER ref **0.2220**, design_m **0.2402**, design_f **0.2828**; F0 253/170/250 Hz (V) |
| 15 Dec | Malay MV: 14 full source models merged into one ONNX | 14 voices, int8 78.27 MB, 383 voice-indexed tables; 8 bit-exact, Sean ≤1e-5, 5 Kucing ≤3.03e-3; seed-pinned transcript agreement 111/112 (99.1%) vs **56.2% unseeded**; 14× RT (V) |

Upstream Paradee (`paradee_voice/vendor/paradee`) is the reference: 1.2 adds
`(n_voices, 32)`/`(n_voices, 16)` tables, rows initialised from voice 0 and each new
voice trained on 12k sentences (`bf_isabella` furthest: UTMOS 4.06 vs 4.41); 1.3 adds
four more the same way, Hindi degrading most (UTMOS 3.99/3.82 vs 4.29/4.09; WER
21.7/21.6% vs 20.7/19.8%); 1.0→1.1 held UTMOS (4.41→4.39) and WER (5.9%) constant
while HNR moved 1.3→3.9 dB — the buzz was invisible to UTMOS.

---

## 2. Failure post-mortems

### 2.1 Withdrawn MV4: mismatched pseudo-intermediates for Maya voices

**Tried.** Maya 2 exposes no prosody tensors. `maya_to_shards()` (`modal_app.py`)
built each row from student-predicted durations scaled to the Maya clip length,
`t_en` from the **Rasa** teacher's text encoder, crude FFT-autocorrelation `F0`, `N`
calibrated to **Rasa** teacher stats, and real Maya audio (voice tags 2/3).
`expand_voices4()` copied rows 0/1 into rows 2/3; text trained 8k, vhead 30k + GAN 10k.

**Root cause.** Timing, phoneme features and energy describe a *Rasa* teacher reading,
while audio and crude F0 describe Maya. Global duration scaling matches total length,
not phoneme boundaries, so F0/energy frames land on the wrong phones and `t_en` does
not describe the audio. The decoder minimises losses with a degenerate feature→audio
mapping (spectral collapse/smearing), not phoneme-conditioned synthesis; the text side
learns targets that do not match what its decoder sees. Half-wise distillation assumes
one teacher defines all targets; this run mixed three or four.

**Evidence.** `WITHDRAWN.txt`: *"Maya 2 pseudo-intermediate renders were
unrecognizable."* Our matched re-probe of the same `held_1..3` sentences
(`prior/probes/per_voice_matched_probe.json`):

| Row | F0 (Hz) | Periodicity | VUV | HNR (dB) | HF energy ratio | Flatness | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| withdrawn `maya_kayal` | 172.8 | 0.784 | 0.961 | 1.35 | **0.00030** | 0.0008 | **0.955** |
| withdrawn `maya_siddhant` | 151.6 | 0.704 | 0.907 | **0.39** | **0.00070** | 0.0016 | 0.284 |
| corrected `maya_kayal` | 237.8 | 0.729 | 0.894 | 1.28 | **0.00870** | 0.0043 | 0.749 |
| corrected `maya_siddhant` | 215.9 | 0.644 | 0.803 | 0.70 | **0.00760** | 0.0054 | 0.391 |

The withdrawn rows lost roughly an order of magnitude or more of high-frequency
energy, with near-zero flatness and a near-full-scale peak on Kayal. Periodicity, VUV
and HNR stayed normal, so a voicing probe would **not** have rejected them; listening
did. No ASR/CER or loss logs from this run survived.

**Fix.** Fine-tune Kokoro on the Maya audio with kikiri StyleTTS2 (Stage 1 learns MAS
alignment from `(phonemes, audio)`), then dump real intermediates. Both Maya voices
got their own corrected-IPA teacher; Rasa was fine-tuned too (Rasa180); MV4180 trained
on four genuine teacher corpora.

**Rule.** Never fabricate, scale or borrow intermediates from a different model. If
the target exposes no aligned intermediates, train a Kokoro-shaped teacher first;
gate any new voice row with text-matched ASR and listening, not only voicing.

### 2.2 The wrong-teacher re-render (Hokkien CER 0.93)

`ensure_paradee_mv()` runs the Tamil patcher then the MV patcher. The first Hokkien
patcher lacked the Tamil patcher's idempotency marker, so `ensure_paradee()` later
restored the Tamil `load_teacher()`, pairing Hokkien text features with Tamil-teacher
audio. `HOKKIEN_LEARNINGS.md` §3: **CER 0.93** ("random words"), decoder **DTW 0.474**
looked acceptable, probes "voiced"; only text-matched ASR caught it. After the marker
fix + forced regen: DTW 0.387, CER 0.20/0.37. **Rule:** assert teacher hash/path, run
a text-matched ASR check on one shard (expect teacher-level CER, not >0.8) before
decoder training; DTW/probes cannot detect this.

### 2.3 Conversion, checkpoint, tone and tokeniser traps

- **Key naming.** `parametrizations.weight.original0/1` vs `weight_g/v` triggers
  `strict=False`; convs stay random → static noise, F0≈4.9 Hz. Strict remap → F0
  213 Hz, HNR 2.11 dB. Assert strict loads; probe after conversion.
- **Double `module.` prefix.** Reverse-converting Stage-2 gave ~40 s saturated
  durations; strip-then-add once fixed it (4.10/4.08 s). Gate duration ratio
  (~0.5–1.5×); 10× is a bug.
- **Pairing.** Taking the last sorted `epoch_1st_*` after a re-run picked a stale
  checkpoint (CER 0.39→0.44); use `first_stage.pth`/mtime. The published Hokkien
  `train.log` is cumulative across multiple starts; it alone cannot identify the run
  behind `epoch_2nd_00002.pth`.
- **NaN/OOM.** The first four Hokkien starts NaN'd at step 10–480; later runs with the
  documented guard (seed, skip non-finite/`|y_rec|>10`, grad-clip) were finite from
  step 10. Joint epochs OOM on 22–24 GB; extract pre-joint. Save every epoch.
- **Wrong OOD diagnostics.** The fetched `train.log` shows German baseline sentences
  in TensorBoard inference for every run (stale OOD text). Use external check
  renders/bench, not defaults.
- **Suprasegmental token order.** Tone **after** the rhyme gave byte-identical F0 for
  tones 3/5/7; moving it **before** the nucleus made them differ (`HOKKIEN_LEARNINGS`
  §1.3) because the predictor LSTM is causal over expanded frames. Untrained gap rows
  barely moved (cosine 1.000, distance 0.01); zh donor init (tone7←zh2, tone8←zh3,
  nasalised vowels) + `bert_lr=1e-4` fixed it. Put suprasegmentals before the frames
  they colour; give new rows trained donors and adequate LR.
- **Tokenisation.** The `ɭ→l`/`ʉ→u` alias was in teacher training, so the student
  vocab could not fix it; the fix retrained the teacher using unused gap ids 26/27,
  keeping `n_token=178` ("MV180" is run naming). The shipped root `config.json`/
  `vocab.json` still omit ɭ/ʉ, the published quick start aliases them, and no
  corrected vocab file ships. Hokkien by contrast ships `config_hokkien.json`
  (127 symbols, tone ids). Removing space tokens
  (id 16) moved Hokkien held CER 0.20→0.88. Known G2P defects (`C+ng` emitted as
  `n g`, 2.9% of syllables/41 of 125 bench sentences; palatal `-ing` skipping
  `ing→eng`, 0.35%/8) were trained in; fix only with a retrain and version bump
  (`hokkien_g2p.py`'s docstring still says tone-after, contradicting its code).

### 2.4 Metrics that missed failures

| Failure | Looked fine | Caught by |
|---|---|---|
| Pseudo-MV4 Maya rows | Periodicity 0.70–0.78, VUV 0.91–0.96, HNR 1.35, sane durations | Listening; spectral collapse (HF 0.0003–0.0007, flatness ~0.001, peak 0.955) |
| Paradee 1.0 buzz | UTMOS 4.41 vs 4.39; WER 5.9% vs 5.9% | Listening; HNR 1.3 vs 3.9 dB |
| HNR target | Shipped anyway | Tamil student 2.06 vs teacher 1.84; HK teacher check **0.37 dB**, peak 1.0; 3 dB English reference never met |
| Minimal-pair gate | "Students match teachers" | Control failed: original Maya Kayal 9/12, Siddhant 10/12; both fail பல்லி→பள்ளி, மணம்→மனம்; HF card claims all four teachers 10/12 |
| "Matches OmniVoice" | 0.1997 vs 0.1995 held-100 | 0.0002 gap, no CI; eval-25 0.3727 vs 0.2889; overall 0.2343 vs 0.2174 |
| Single-render A/B | Differences attributed to models | Same-input ONNX reruns differ 0.05–0.13 abs; Malay unseeded transcript agreement 56.2% vs 99.1% pinned |
| DTW as progress | 0.39–0.50 across good/bad runs | Wrong-teacher run's 0.474 was inside the good run's 0.387–0.4625 range; DTW can reward mel statistics over content |

Acceptance requires the §4.3 suite, not these sanity checks.

---

## 3. Transferable assets

| Asset | Where | Value for Paradee Voice |
|---|---|---|
| Upstream Paradee 1.0–1.3 | `paradee_voice/vendor/paradee/`; `paradee_voice/assets/paradee_v13/` | Reference architecture, voice tables, `SourceFilterHead2`, losses, `export_paradee_v1_2.py` |
| Tamil pipeline | `modal_app.py`, `scripts/01–12`, `modal_support/patch_paradee*.py`, `configs/` | Prompt/teacher/regen/train/probe/ASR/listening stages; kikiri Maya prep + corrected G2P |
| Hokkien pipeline | `scripts/15_gen_teacher_hokkien.py`, `hokkien_g2p.py`, `16_hk_chart.py`, `patch_paradee_hk.py`; `malay_mv/scripts/build_malay_mv.py` | Tone-first G2P; Kokoro teacher prep (keys, zh-init, guards, mel cache, voicepack); MV3 tagging; weight-merge |
| Checkpoints | HF Tamil `checkpoints_full*` + clean `pytorch/*.pt`; HF Hokkien 3 teachers, 3 kikiri sets, student single/MV3 | Resume or distil from proven teachers; teacher cost is the dominant reusable asset |
| Corpora | HF Hokkien `corpus/` (texts, bench, 13,349-row manifest); Rasa (public); Maya corpora on Modal volume only | Bench design, manifests, prompts; Hokkien audio must be regenerated |
| Eval harness | `scripts/04_eval.py`, `06_listening_test.py`, `07_renderer_probe.py`, `08_asr_eval.py`, `12_bench_chart.py`, `16_hk_chart.py`, `comparison*`, `out/*/probe.json` | CER/bootstrap/fold/PER, blind AB sheet, probe, charts; extend with speaker similarity and RNG pinning |
| Failure archive | `experiments/mv4_maya_withdrawn/`, `samples/maya_*`, `prior/` | Regression fixtures and post-mortem evidence |
| Recipes | `RECIPE.md`, `HOKKIEN_LEARNINGS.md`, `PARADEE_ANALYSIS.md`, `QWEN_TO_KOKORO.md` | Exact hyperparameters, gates, failure narratives (verify dates/numbers against §5) |

Licences: Tamil weights Apache-2.0 (Rasa CC-BY-4.0; Kokoro Apache-2.0); Hokkien
weights CC BY-NC 4.0 (OmniVoice outputs; MoE lexicon CC BY-SA 4.0); eSpeak GPL-3.0
was training-only; Maya Apache-2.0.

---

## 4. Requirements for Paradee Voice

### 4.1 Voice representation and the cloning/design/emotion question

Kokoro-format voicepacks are `(510, 1, 256)` length-indexed trajectories
(`pack[len(ps)-1]`, i.e. `ref[T-3]`) of 128 acoustic + 128 prosodic style; in the
Tamil/Hokkien teachers each row was averaged over 200 utterances. Paradee replaces
them with **one constant learned row per voice** (32 text + 16 decoder dims) inside
shared weights. That is the mechanism behind "voices are a table", and it implies:

- **Rows cannot generalise to unseen speakers; a row-swap cannot clone a voice.**
  No prior model accepts reference audio or a speaker embedding; `voice` is an
  integer. New voices were enrolled: `ta_male` (41.5 h mixed), Hokkien design voices
  (2,500 sentences each + own kikiri teacher), Maya rows (own teacher, ~4k clips);
  upstream trained 12k sentences/voice and still paid a quality cost, worst for the
  furthest voice. Malay's exact 14-voice model needed **383 voice-indexed weight
  tables (78 MB)**: identity lives in the full weights. Row copying (`load_voices`,
  `expand_voices4`, `hk_expand_mv3`) is only initialisation, valid solely when
  followed by mixed fine-tuning on that voice's real teacher data.
- **Zero-shot cloning is new work.** It requires a speaker-encoder/reference-audio
  conditioning path, training with held-out speakers, and similarity/intelligibility
  gates. Until then label voices "enrolled" or "designed", not "cloned from any
  reference".
- **Voice design is a teacher-corpus strategy.** OmniVoice `instruct` produced
  intelligible Hokkien (CER 0.11–0.22) and distinct-enough voices, but design_f
  ended at 250 Hz vs ref 253 Hz (timbre/reading differs, pitch not) and design_m at
  170 vs 153 Hz teacher; Maya F0 also drifted vs POC clips (see §5.1). Transfer is
  not identity-preserving; measure F0/timbre/similarity.
- **Emotion is untrained.** No prior model has an emotion input; Malay presets are
  linear `f0_scale`/`energy`/`rate` fitted to Suarify expression exports. Trained
  emotion conditioning needs labelled data, architecture and listening tests.

Keep the 48-float table for a small enrolled set; add broader per-voice capacity or
a speaker encoder only with held-out-speaker evidence; use weight-level merge when
exact preservation matters (Malay: 78 MB for 14 voices, ~9× a single 8.5 MB model,
14× real-time on one thread).

### 4.2 Teacher, data and training

- **Teacher-first:** pick a target-language teacher that exposes (or can be
  fine-tuned to expose) durations/F0/energy/phoneme features; bench it before
  distilling. Audio-only teachers (Maya, OmniVoice) need a kikiri Kokoro teacher;
  unsupported-language models (Qwen3-TTS) are not teachers.
- **Real intermediates only:** one forward pass per row; CPU-canonical re-render
  with fixed seeds; assert teacher identity; no cross-model borrowing/calibration.
- **Per-voice data:** ~2,500 sentences (~2 h) for a *design* voice with its own
  teacher; 7,900–11,500 (8–20 h) for primary voices; upstream 12k/voice. Hold out
  100 in-distribution + a standard external set; ASR-QC (HK: mean 0.201, drop
  >0.45); reject silence/clipping/duration outliers.
- **G2P as versioned artefact:** dictionary + exceptions + coverage ≥98%; never
  alias unknown characters; training and inference tokenisation identical; version
  config/vocab with weights; retrain the teacher for corrected phoneme inventories.
- **Training defaults:** text 8k → dec_A 50k → GAN mel×10 5k → mel×3 5k → vhead 40k
  (`--fine-stft --harm-weight 2 --mod-weight 5`) → GAN 15k; MV: copy rows, text 8k /
  vhead 30k / GAN 10k on mixed shards. Guards: seed, skip non-finite/`|y_rec|>10`,
  grad clip; save every epoch; pre-joint extraction on OOM; keep `first_stage.pth` +
  chosen Stage-2 for voicepack. Verify with one-shard ASR, probe, strict loads and
  symbol asserts (`ç==78`, `ɭ==26`, `ʉ==27`). Do not optimise DTW.
- **Matched-source/teacher-in-the-loop** is an untested upstream upgrade; treat it as
  an experiment if decoder quality plateaus.

### 4.3 Evaluation (minimum acceptance suite)

1. Text-matched ASR on one fixed bench, one judge, per split + overall, paired
   bootstrap; inspect worst sentences; never compare card numbers.
2. Blind listening (AB/MOS, ≥20 listeners, same texts) — planned as primary in
   `PLAN.md` but never executed or recorded; the largest gap to close.
3. Speaker similarity (ECAPA/WavLM) vs target and corpus-level F0 distributions;
   compare teacher and student; for design voices compare against design target/ref.
4. Teacher-relative probe: HNR, periodicity, VUV, HF energy, flatness, peak/RMS,
   duration ratio; thresholds from the target teacher. Flag spectral collapse,
   peak≥0.99, duration ratio outside ~0.7–1.4.
5. Determinism: pin noise seeds or average ≥3 draws, report variance; single-render
   gaps below ~1 CER point are not interpretable.
6. Controls: teacher, original source recordings, weak baseline; a gate the original
   fails is not a pass (minimal pairs need raw hypotheses and clean-audio controls).
7. Provenance at every stage: teacher hash/path, vocab version, checkpoint run ID,
   one-shard ASR sanity before decoder training.
8. Failure modes: silence/short/long/numeric/code-mix/tonal/retroflex; repeated
   runs; int8 and fp32 export vs PyTorch.

### 4.4 Deployment and publication

- Export fp32 + int8 (per-output-channel int8, fp16 vectors, generated DFT bases);
  check graph vs training code on identical noise per voice and report ONNX-vs-torch
  for both. The "≤4.3e-07" claim is the fp32 graph; int8 changed durations up to
  ~0.1 s and was only length-checked.
- Pin torch for byte-reproducible export; record sha256; report 1-thread RTF and
  size. Targets were partially met (27–32× vs ≥30×; 8.49 MB).
- Normalise/limit loudness: outputs are stochastic and unnormalised; Hokkien student
  peaks reached 0.90–0.95, teacher check 1.0; Malay peaks 0.18–0.81, RMS 0.021–0.069.
- Ship the full contract: weights + exact config/vocab + G2P + inference + token
  order + voice list; test the quick start on the flagship release. Publish teacher,
  checkpoints, corpus texts/manifests, results, recipe and licences. Avoid the Tamil
  card's stale contradictions ("no CER/MOS listening study yet", "single voice",
  "extended 180-token vocab" alongside the four-voice release).
- Propagate licences (NC teacher → NC weights; GPL eSpeak training-only) and voice
  provenance/consent; synthetic design voices are not real people.

---

## 5. Prior claims that are unverified or should be re-tested

1. **Maya voice fidelity (corrected MV4).** No per-voice ASR CER, listening, MOS,
   speaker similarity or corpus-level F0; only short held-clip probe medians and
   minimal pairs. POC F0s (Kayal ~188–192, Siddhant 162; different sentences,
   indicative) sit below corrected teacher/student (~238–248 / ~216–225). Re-test
   full-corpus F0 + ECAPA vs original Maya audio.
2. **Minimal-pair result.** `QWEN_TO_KOKORO.md` records Kayal 9/12, Siddhant 10/12
   (same as originals); the HF card says all four teachers 10/12 with only two
   failures. Re-run with raw hypotheses, larger pairs and clean-audio controls.
3. **"Matches OmniVoice"** (held-100 0.1997 vs 0.1995; overall 0.2343 vs 0.2174):
   no CI; eval-25 0.3727 vs 0.2889. Report paired bootstrap/multi-seed; say "within
   noise on held-100, behind on eval-25".
4. **"Student beats its Kokoro teacher"** (0.2343 vs 0.4303): plausible, but verify
   independent runs, judge/normaliser and error breakdown before generalising.
5. **HNR/speed targets.** 3 dB not met (Tamil 2.06 vs teacher 1.84; HK check 0.37 dB);
   ≥30× met on Modal (31.7×) but not local (27.4×) or MV4 (27.4×). Re-baseline.
6. **Corrected 4-voice reproducibility.** Root config/vocab lack ɭ/ʉ; no config180 on
   HF; quick start aliases; "180-token" is inaccurate (`n_token=178`). Rebuild from
   published assets and run merger minimal pairs before claiming the fix shipped.
7. **No listening study, ECAPA or emotion evaluation** was ever recorded; all
   naturalness/similarity/emotion claims rest on CER/probes/F0.
8. **Hokkien tone diagnostics.** Byte-identical F0 and zh-donor effects are documented
   without saved outputs; G2P still emits `n g` and skips palatal shift. Re-run F0
   dispersion on released teacher/student; compare current vs fixed parser.
9. **Design-voice identity.** "Timbre + reading style, not a person" is supported only
   by CER/F0; design_f is near ref in pitch yet differs in timbre; no similarity
   metric. Re-test if voice design ships.
10. **Teacher CER consistency.** `HOKKIEN_PLAN.md` G4 says 0.6526/0.3949/0.4464 vs
    final 0.5968/0.3886/0.4303 (verified). Tie numbers to checkpoints.
11. **Stochasticity / "matches PyTorch".** ONNX noise is unseeded (same-input reruns
    differ 0.05–0.13); export max-diff is fp32 shared-noise, not int8/independent.
    Re-test int8-vs-torch with pinned seeds and report CER variance.
12. **Matched-source/teacher-in-the-loop** informed the Hokkien plan but was never
    tested; treat as an experiment.
13. **Teacher log/checkpoint provenance.** The published `hk_ref/train.log` is
    cumulative across multiple starts (including unguarded NaN runs and German OOD);
    confirm `epoch_2nd_00002.pth` and val 0.243 come from the intended run.
14. **Scaling voice tables.** "1→3 worked" covers 3 voices; Tamil 4 voices lacked
    per-voice CER; Malay needed full-model merge for 14 exact voices. Re-test quality/
    size at the intended voice count.

---

## 6. Method note

Recomputations and probe runs are reproducible from
`paradee_voice/vendor/research/prior/README.md`; raw evidence is in `.../prior/probes/`
and `.../prior/evidence/`. CER values tagged **V** were recomputed from published
per-sentence JSONs (all match the reported values within rounding); probes used the project's own
`scripts/07_renderer_probe.py`; ONNX checks used `onnxruntime` 1.30 on local int8
files; Hokkien teacher log/check were fetched from the published HF repo on 15 Dec
2026. No model was retrained and no listening test was re-run.
