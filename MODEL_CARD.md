# Paradee Voice — work-in-progress research preview

> **Status: WIP / research preview (non-commercial).** Our **8M ONNX package is
> not a real-speaker zero-shot voice cloner**. A working real-speaker cloning
> path was found in the external Kyutai **Pocket TTS** small models, and we
> trained **our own fine-tuned 7m-LCV checkpoint** on 628 LCV train voices
> (Phase 6–7): it clones real speakers and the private test voice, at lower
> WER/UTMOS than the base and with a smaller identity margin than an ideal
> cloner. The external/derivative weights are not redistributed; the full raw
> private recording is not published, while the consented reference and clone
> comparison is public in [`samples/user_voice/`](samples/user_voice/). Details,
> metrics and negative results below and in [`docs/`](docs/).
>
> **Latest (16 Dec 2026): on-device voice encoding + local cloning.** `scripts/ondevice_voice.py` records → gate → encodes a voice state on your own device (~1–1.6 MB) → clones locally, offline (7m-LCV, 64 MB; CPU RTF 0.12; encode 1.8–5.7 s). Gate rejects short/echoey refs; auto-window picks 10–20 s. Clean long-ref demo: UTMOS 4.40/3.64, ECAPA .567/WavLM .985; private user 15 s clone: ECAPA .336, UTMOS 3.99/3.42. See [`samples/ondevice_voice/`](samples/ondevice_voice/) and [`docs/ONDEVICE_VOICE.md`](docs/ONDEVICE_VOICE.md). Per-voice adaptation (5–30 min, desktop GPU) recipe in the guide; no audio leaves the device.<br><br>
> **Echo on cloning page traced to Breeze reference audio.**
> Breeze short target refs UTMOS22 1.99–3.61 and direction refs 1.66–3.77 were
> reverberant; Pocket clones inherited the echo. v3 was 4.07–4.45; clean user
> 15 s clone 4.187. Echoey refs removed from the public clean gallery
> ([`samples/compact_clone_clean/`](samples/compact_clone_clean/)); old
> `samples/compact_clone/` is withdrawn. Target adaptation used those echoey
> refs and must be re-run with a UTMOS22≥3.8/UTMOSv2≥2.6/ASR gate. Report:
> [`docs/ECHO_REGRESSION_AND_REFERENCE_QUALITY.md`](docs/ECHO_REGRESSION_AND_REFERENCE_QUALITY.md).
> The clean gallery uses Breeze long refs (UTMOS 3.74–4.40), official 18m long
> clones (4.13–4.41), our 7m-LCV newsreader long clone (4.40/3.64), and the user
> 15 s demo; identity/mechanics/levers remain in
> [`docs/COMPACT_CLONING_AND_DIRECTION.md`](docs/COMPACT_CLONING_AND_DIRECTION.md)
> and [`docs/LITERATURE_COMPACT_CLONING_AND_DESIGN.md`](docs/LITERATURE_COMPACT_CLONING_AND_DESIGN.md).<br><br>
> **Target-voice cloning + mechanics:** Our own
> **Pocket 7m-LCV** clones Breeze target references (old storyteller ECAPA .51,
> newsreader .46; official 18m .62/.48; unseen designed voices .39–.60), while
> the 8M style-vector base stays .00–.17. Longer 10–14 s references help some
> weak targets (SG .16→.25; 18m warm .25→.32); target-adapted 7m (LCV 628 + 29
> Breeze clips) was mixed/negative (SG .16→.24, news .46→.43, haughty .19→.16).
> Direction via reference clips transfers partially; no WORLD/PSOLA. The report
> explains the mechanics (in-context latents vs 32+16-d bottleneck) and levers
> for improving ours (per-voice 5–30 min adaptation, 200 h+ data, identity
> reward, longer refs, compact 2m/7m no-encoder packaging, caption→reference
> design generator) — **absence of an existing small joint system is a research
> gap, not proof of impossibility**. See [`samples/compact_clone/`](samples/compact_clone/),
> [`docs/COMPACT_CLONING_AND_DIRECTION.md`](docs/COMPACT_CLONING_AND_DIRECTION.md),
> [`docs/LITERATURE_COMPACT_CLONING_AND_DESIGN.md`](docs/LITERATURE_COMPACT_CLONING_AND_DESIGN.md).<br><br>
> v2 intonation was WITHDRAWN (echo/breakdown) and replaced by the clean v3 fix.**
> Root cause: phase-vocoder time-stretch + WORLD F0 resynthesis (UTMOS22 collapsed to
> 1.2–1.8 vs base 4.0–4.45; even safer WORLD/Praat PSOLA degraded UTMOSv2 to 1.9–2.6).
> **v3** removes time-stretch and all F0 resynthesis: base TTS speed + voice choice +
> rate/energy/whisper + energy-only text emphasis; base intonation preserved.
> UTMOS22 within ±0.18 of base and ASR clean on 12 held-out cases; no F0-contour changes.
> Samples: [`samples/compact_control_v3/`](samples/compact_control_v3/); report:
> [`docs/COMPACT_INTONATION_V3.md`](docs/COMPACT_INTONATION_V3.md); literature:
> [`docs/LITERATURE_PROSODY_EDITING_ARTIFACTS.md`](docs/LITERATURE_PROSODY_EDITING_ARTIFACTS.md);
> withdrawn v2 archived in [`samples/compact_control_v2/`](samples/compact_control_v2/).
> Still reference-only: Breeze (3.5B) / OmniVoice (0.6B); **no new-language compact TTS
> yet** (Mandarin/Cantonese/Singlish planned).<br><br>
> A compact **voice direction/design controller**
> (0.54M, trained from scratch) is paired with our 8M base = **8.43M params /
> 10.56 MB**; Breeze TTS 2 (3.5B) and OmniVoice (0.6B) are **reference-only** and
> not shipped. **Breeze TTS 2 voice design/direction reference samples** and a
> **multilingual status gallery** (our 8M models for en/ta/nan/ms; references for
> zh/yue/Singlish) are published. From-scratch Mandarin/Cantonese/Singlish TTS
> is planned, not done. See [`docs/COMPACT_VOICE_CONTROL.md`](docs/COMPACT_VOICE_CONTROL.md),
> [`docs/MULTILINGUAL_TRAINING_PLAN.md`](docs/MULTILINGUAL_TRAINING_PLAN.md),
> [`samples/compact_control/`](samples/compact_control/),
> [`samples/breeze_tts/`](samples/breeze_tts/), [`samples/multilingual/`](samples/multilingual/).

Paradee Voice explores how far an **8M-parameter, fully-offline** extension of
[Paradee-8M](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3) can go
toward reference-conditioned voice cloning, natural-language voice design,
voice direction, emotion and paralinguistic events. This repository is the
Phase-1→4 research preview: a reproduced baseline, a working continuous
conditioning prototype, an ONNX runtime, honest evaluations on synthetic and
real speakers, and a documented list of what failed.

- 🤗 Model checkpoint: **https://huggingface.co/sivasub987/paradee-voice**
- 💻 Code & docs: **https://github.com/siva-sub/paradee-voice**
- 🎧 Static sample gallery: **https://huggingface.co/spaces/sivasub987/paradee-voice-demo**
- 🎙️ Working real-voice cloning demo (external Pocket TTS): [`samples/pocket_tts/`](samples/pocket_tts/)
- 🎧 Working samples: [`samples/`](samples/) (synthetic, CC0, and consented own-voice comparisons; see below)
- 🎛️ Compact direction/design prototype: [`samples/compact_control/`](samples/compact_control/)
- 🎨 Breeze TTS 2 design/direction reference: [`samples/breeze_tts/`](samples/breeze_tts/)
- 🌏 Multilingual status: [`samples/multilingual/`](samples/multilingual/)
- 📊 Evidence: [`results/evidence/`](results/evidence/) and [`docs/`](docs/)
- 📄 Model card: [`MODEL_CARD.md`](MODEL_CARD.md)

## On-device voice encoding + local cloning (16 Dec 2026)

- **Tool:** `scripts/ondevice_voice.py` (`gate`, `encode`, `speak`, `list`,
  `remove`). Local 7m-LCV config; `HF_HUB_OFFLINE=1`; no network, no upload; state
  `~1.0–1.6 MB` under `~/.paradee_voice/voices/`; reference audio not copied (hash
  + metrics only).
- **Echo prevention:** gate 8–30 s (recommend 10–20 s), speech ≥.40, clipping
  ≤.5%, flatness ≤.30, echo ≤.85, optional UTMOS22 ≥3.8; auto-window for longer
  recordings; no DSP. Rejects Breeze short/direction refs and 7.45 s user ref;
  passes 15.15 s user, long clean refs; 65 s user → 15.0 s window.
- **Measured:** encode 15.15 s user 5.7 s; encode 9.84 s clean news 1.8 s;
  speak 4.24 s in 0.50 s (RTF 0.12, CPU); clean news output UTMOS 4.40/3.64,
  ECAPA .567/WavLM .985; private user 15 s output UTMOS 3.99/3.42, ECAPA .336,
  WavLM .956; ASR clean; no echo.
- **Tune model:** zero-shot encode ≠ training. Per-voice 5–30 min clean speech
  (desktop GPU, full FT/LoRA) is the exact-match route; clean target-adapt run
  (LCV 628 + 5 quality-gated long refs) launched; results replace contaminated
  target-adapt numbers. Compact packaging (7m no-encoder+states, 2m int8) and
  caption→reference design generator remain next steps.
- **Samples:** [`samples/ondevice_voice/`](samples/ondevice_voice/); guide:
  [`docs/ONDEVICE_VOICE.md`](docs/ONDEVICE_VOICE.md); echo:
  [`docs/ECHO_REGRESSION_AND_REFERENCE_QUALITY.md`](docs/ECHO_REGRESSION_AND_REFERENCE_QUALITY.md).

## Compact target-voice cloning, target adaptation and mechanics (16 Dec 2026)

- **Why v3 didn’t match targets:** it selected one of 4 base voices; target
  identity .00–.17. Architecture limit of 32+16-d style vectors; 8M continuous
  cloning also failed (LCV norm .015; real .002).
- **Working compact cloner:** our Pocket 7m-LCV (6.9M flow-LM+decoder; 16.6M
  total incl. Mimi; 64 MB fp32) clones in-context. Breeze targets ECAPA/WavLM:
  old storyteller .51/.97, newsreader .46/.94, warm .23/.84, haughty .19/.97,
  SG .16/.85; official 18m .62/.48/.25/.26/.13. v3 base .00–.17. Unseen designed
  voices: 7m-LCV .39–.60 (haughty .21); 18m .29–.64.
- **Longer references:** Breeze voice-clone long refs (10–14 s) of the same
  target; short→long clone target ECAPA: ours SG .16→.25, news .46→.49; 18m warm
  .25→.32, news .48→.54; old 18m .62→.53; haughty worse (.19→.14) where long-ref
  drift was .49. Reference quality/identity drift matters; user voice 7.45→15.15 s
  earlier .415→.563.
- **Target adaptation (real training, mixed/negative):** 7m from official on
  657 rows (628 LCV + 29 Breeze target/direction); 1000 steps; best valid step
  250 (1.1175; 500 1.1192; 750 1.1265). Seen: SG .16→.24, news .46→.43, old
  .51→.52, warm .23→.21, haughty .19→.16; held-out changes ≤.03. 29 short clips
  insufficient; next: per-voice 5–30 min adaptation, 200 h+ corpora, identity
  reward.
- **Direction with cloning:** styled reference clips of the target voice drive
  delivery (serious/excited/whisper/sad/playful/fast); F0/rate/LEVEL transfer
  partially; identity drops under heavy style (Breeze direction refs already
  drift .28–.72). Keep neutral voice ref + style ref/controller; no WORLD/PSOLA.
- **Mechanics / path:** Pocket has no speaker-encoder bottleneck; reference→12.5
  Hz latents→KV state→causal backbone+flow head→Mimi. Levers: reference
  length/quality, target data, capacity (18m>7m), identity/prompt-consistency
  objective, reference/style separation, compact packaging (7m no-encoder+states,
  2m int8 ~12 MB), caption→reference design generator. **Not “no one has done it
  → impossible”; it is an engineering gap with measurable levers.**
- **Samples:** [`samples/compact_clone/`](samples/compact_clone/); reports:
  [`docs/COMPACT_CLONING_AND_DIRECTION.md`](docs/COMPACT_CLONING_AND_DIRECTION.md),
  [`docs/LITERATURE_COMPACT_CLONING_AND_DESIGN.md`](docs/LITERATURE_COMPACT_CLONING_AND_DESIGN.md);
  target-adapted weights private (`local_pocket_weights/targets_s250/`).
- **Compactness:** 2m 11.7M/45 MB; 7m 16.6M/64 MB; 18m 27.9M/107 MB. 7m-LCV is
  the current compact clone; ≤12 MB needs 2m int8 or 7m no-encoder+states.

## v3 clean fix — echo/breakdown removed (16 Dec 2026)

- **What was wrong:** v2 used `librosa` phase-vocoder time-stretch + WORLD/pyworld
  F0-contour resynthesis with aggressive range/emphasis/question edits. UTMOS22
  fell to **1.2–1.8** (base 4.0–4.45); v2 SG-auntie misheard “meh”→“Matt”.
  Even safer WORLD or Praat PSOLA resynthesis scored UTMOSv2 1.9–2.6; no-WORLD
  base-speed + energy/whisper stayed near base (UTMOS22 4.08–4.49, UTMOSv2
  3.1–3.5). Literature: phase-vocoder phasiness, WORLD over-voicing/non-transparency
  (Morrison et al. 2020; Morise & Watanabe 2018), natural stress ≈ +1–2 st / +50%
  duration / +2.2 dB (Eriksson & Heldner 2015).
- **v3:** no phase-vocoder stretch; native base `speed`; no F0 resynthesis;
  controller voice choice + rate + energy + soft whisper; `*word*`/`**word**`/
  `[em]`/ALL-CAPS energy emphasis (~+40%); question/exclamation energy; base
  punctuation intonation preserved. **UTMOS22 within ±0.18 of base on all 12
  held-out cases**; UTMOSv2 similar; ASR clean (SG “meh”→“ma”). No echo.
- **Trade-off:** no F0 contour/range/final changes and no new timbres; v3 is
  cleaner but less individually expressive than Breeze. Durable fix: train
  in-model per-frame F0/N/emphasis conditioning + caption→48-d style encoder;
  from-scratch Mandarin/Cantonese/Singlish next.
- **Samples:** [`samples/compact_control_v3/`](samples/compact_control_v3/);
  report: [`docs/COMPACT_INTONATION_V3.md`](docs/COMPACT_INTONATION_V3.md);
  literature: [`docs/LITERATURE_PROSODY_EDITING_ARTIFACTS.md`](docs/LITERATURE_PROSODY_EDITING_ARTIFACTS.md);
  ablation: `results/variant_probe/utmos.json`, `results/v3_probe/utmos.json`.
  v2 is archived/withdrawn.

## Compact intonation, voice modulation & text emphasis — v2 (WITHDRAWN, 16 Dec 2026)

- **Package:** same 8M English base + **0.54M controller v2** (trained from
  scratch; 17 design + 15 direction Breeze reference clips + 12 new expressive
  held-out cases) = **8.43M params / ~10.6 MB**.
- **New:** utterance-level **F0 range / final-contour** targets and text
  features; **WORLD/pyworld F0-contour editing**; text frontend with
  `*word*`/`**word**`/`[em]`/ALL-CAPS emphasis (+2.8 st F0, +~60% energy),
  question rises (+2.8 st over clause), exclamation boosts, comma continuation,
  content-word modulation; calibrated style range expansion.
- **Held-out expressive eval (12 cases):** F0 range increased in 8/12 (SG auntie
  5.48→6.76 st; haughty 3.02→4.22; news 4.53→5.28); final contours moved in
  intended directions in most; raw design-expressive pitch MAE 2.86 st, rate
  .30 w/s, range .60 st, final 1.67 st; direction-expressive pitch 3.05 st.
  Small-n; no human MOS; **base TTS not retrained; 4 English voices; emphasis
  timing approximated; no learned emotion/events**.
- **Samples:** [`samples/compact_control_v2/`](samples/compact_control_v2/)
  (Breeze reference vs neutral base vs v2; emphasis highlighted); report:
  [`docs/COMPACT_INTONATION_V2.md`](docs/COMPACT_INTONATION_V2.md); code:
  `scripts/prosody_*.py`; controller: `models/voice_control_v2/`.
- **Next:** train the 8M TTS itself with expressive/design data (typed
  emotion/event rows + caption→48-d style encoder over 200–500+ speakers);
  from-scratch Mandarin/Cantonese/Singlish. Breeze/OmniVoice remain reference-only.

## Compact voice direction & design (16 Dec 2026)

- **Package:** our 8M English ONNX base (8.46 MB, 4 English voices) + a
  **0.54M controller trained from scratch** (2.1 MB ONNX) = **8.43M params /
  10.56 MB**; within the 8–12M / ≤12 MB target.
- **What it does:** natural-language description → one of 4 base voices +
  pitch/pace/energy/whisper controls; natural-language direction on a chosen
  base voice. Demo renders blend learned controls with keyword priors.
- **Raw eval (small-n pilot):** design voice acc 1.00, whisper acc 1.00, pitch
  MAE 3.11 st, rate MAE 0.48 w/s, energy MAE 3.04 dB (n=11); direction pitch MAE
  8.13 st (n=2). Whisper large-v3: 11/11 design and 7/7 direction/demo clips
  intelligible; light Singaporean-auntie design degraded. No human MOS.
- **Not achieved:** new timbres / Breeze-level free-form design, learned
  emotion/event TTS, Chinese/Cantonese/Singlish base. Breeze TTS 2 is the quality
  reference (research/non-commercial; not shipped); OmniVoice is reference only.
- **Samples:** [`samples/compact_control/`](samples/compact_control/) (Breeze
  reference vs base vs ours); Breeze reference gallery:
  [`samples/breeze_tts/`](samples/breeze_tts/).
- **Reports:** [`docs/COMPACT_VOICE_CONTROL.md`](docs/COMPACT_VOICE_CONTROL.md),
  [`docs/LITERATURE_VOICE_DIRECTION_EXPRESSION.md`](docs/LITERATURE_VOICE_DIRECTION_EXPRESSION.md),
  [`docs/LITERATURE_VOICE_DESIGN.md`](docs/LITERATURE_VOICE_DESIGN.md).
- **Multilingual:** our compact models exist for English/Tamil/Hokkien/Malay;
  Mandarin (Kokoro-82M-v1.1-zh teacher), Cantonese and Singlish/Manglish are
  **not trained yet** — plan and reference samples in
  [`docs/MULTILINGUAL_TRAINING_PLAN.md`](docs/MULTILINGUAL_TRAINING_PLAN.md)
  and [`samples/multilingual/`](samples/multilingual/). OmniVoice (0.6B) and
  Breeze (3.5B) are too big to ship; no OmniVoice LoRA was trained.

## What actually works

1. **Upstream Paradee-8M v1.3 baseline reproduced** on 800 held-out clips
   (4 English voices): UTMOS22-strong **4.254**, UTMOSv2 **3.353**,
   faster-whisper large-v3 WER **2.66%** / CER 0.93%; int8 ONNX **8.463 MB**,
   ~20× real time on one CPU thread (quiet host: RTF 0.050). Upstream card
   quality matches; the upstream 3.9 dB HNR claim was **not** reproduced
   (student 2.71 dB vs teacher 3.06 dB).
2. **Offline continuous conditioning prototype (Phase-2 best checkpoint).**
   A 578k compact log-mel speaker encoder + 98 explicit acoustic descriptors
   condition the frozen-format text/decoder core through small adapters, with
   ECAPA speaker-consistency training. On **synthetic Kokoro speakers** unseen
   by the base model (corrected speaker-disjoint test split):
   - ECAPA target-vs-reference **.495 per clip** (.483→.540 with speaker loss;
     cross-voice floor .200; teacher anchor .918); dev .252;
   - UTMOS22 **4.392**, UTMOSv2 **3.451**, large-v3 WER **1.04%** (20 sentences
     per voice, not the baseline 200-sentence protocol);
   - independent WavLM anchor improved .833 → .842; AUC/EER .795/25.8%;
   - ONNX int8: synthesis **8.80 MB** + encoder **0.59 MB** = **9.39 MB**;
     synthesis 26.5× RT on one thread in a quiet Modal container; encoder ONNX
     cosine 1.0000 to PyTorch; compact ONNX test path ECAPA .446 per clip.
   - Deterministic `[speed=...]` / `[pause=...]` tags work; unsupported tags are
     rejected, never read aloud.
3. **A working `[speed]`/`[pause]`-capable offline clone API** (`ParadeeVoice`)
   and ONNX runtime are in this repo; see [Quickstart](#quickstart).

## User reference vs clone (consented publication)

The project owner provided their own voice for testing and explicitly asked for
the reference + clone comparison to be public so others can hear it:

- **Side-by-side page:** [`samples/user_voice/comparison.html`](samples/user_voice/comparison.html) (audio players; also in the HF Space gallery)
- **Reference 7.45 s:** [`samples/user_voice/reference_7p45s.wav`](samples/user_voice/reference_7p45s.wav) · **15.15 s:** [`samples/user_voice/reference_15p15s_concat.wav`](samples/user_voice/reference_15p15s_concat.wav)
- **Our own fine-tuned 7m-LCV, same words:** [`samples/user_voice/our_7m_lcv_samewords.wav`](samples/user_voice/our_7m_lcv_samewords.wav)
- **Best private clone (external Pocket TTS 18m + 15.15 s ref), same words:** [`samples/user_voice/official_18m_15p15s_samewords.wav`](samples/user_voice/official_18m_15p15s_samewords.wav)
- **Reference → our clone in one file:** [`samples/user_voice/05_samewords_ref_then_our_7m_lcv.wav`](samples/user_voice/05_samewords_ref_then_our_7m_lcv.wav)

The reference was transcribed with Whisper large-v3 and clones are generated
from that exact transcript, so words/timing/timbre can be compared directly.
Metrics (held-out sentences): our 7m-LCV ECAPA .277 / normalized .406, WER
5.14%, UTMOS22 4.187; official 18m + 15 s ref ECAPA .366 / ≈.563, WER 5.14%,
UTMOS22 4.042; anchor .612 — partial, not identity-grade.

**Consent/terms:** the project owner's own voice, published at their explicit
request for research comparison only. Do **not** impersonate or reuse this
voice, including for training third-party voice-cloning models; research
preview, non-commercial (CC-BY-NC-4.0); removal on request. The full raw
recording and unrelated private artifacts are not published.

## Our own fine-tuned real-cloning checkpoint (Phase 7)

We fine-tuned official Pocket TTS 7m on **628 LCV train voices / 2.32 h**
(reader-disjoint; no user voice) for 1000 steps; best validation at step 250
(64 MB fp32; 16.6M total params incl. Mimi). This is **our own trained
checkpoint** (a fine-tune, not from scratch):

| Model | LCV ECAPA / norm | Real ECAPA / norm | User ECAPA / norm | LCV WER / UTMOS22 | 2086 WER / UTMOS22 | User WER / UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|
| Phase-2 base (8M ONNX) | .095 / .015 | .133 / .002 | −.038 / −.152 | 1.38% / 4.335 | 1.14% / 4.418 | 0.86% / 4.361 |
| Official Pocket TTS 7m | .459 / .531 | .548 / .821 | .282 / .415 | 5.75% / 4.181 | 4.29% / 4.312 | 5.43% / 4.215 |
| **Ours 7m-LCV (step 250)** | **.451 / .521** | **.520 / .768** | **.277 / .406** | **5.98% / 4.124** | **4.00% / 4.222** | **5.14% / 4.187** |
| Official Pocket TTS 18m | .487 / .570 | .561 / .852 | .336 / .510 | 6.32% / 4.197 | 5.43% / 4.315 | 5.14% / 4.042 |

Our checkpoint **clones real speakers** and matches official 7m within noise
(slightly lower identity, small real-speaker WER gains), but does **not** beat
the official small models; official 18m remains best identity (user .510, ≈.563
with 15 s ref). It is a fine-tune from pretrained Pocket TTS, not from scratch;
from-scratch needs ~400k steps on ~2000 h. Weights are **private/experimental**
(derivative of gated CC-BY-4.0 weights, not redistributed); configs, logs,
metrics and a CC0 demo (`samples/pocket_tts/ours7m_lcv_clone_mrs_jones.wav`) are
published. Full report: [`docs/PHASE7_OWN_FINETUNE.md`](docs/PHASE7_OWN_FINETUNE.md).

## Working real-speaker cloning path (Phase 6, external model)

Our 8M ONNX package does **not** clone real speakers. A literature review
([`docs/LITERATURE_REVIEW_REAL_CLONING.md`](docs/LITERATURE_REVIEW_REAL_CLONING.md))
identified Kyutai **Pocket TTS** small models as the only sub-20M cloning
evidence; benchmarked on our exact harness, they clone real speakers:

| Model | Params / fp32 | LCV ECAPA / norm | Real ECAPA / norm | User ECAPA / norm | LCV WER / UTMOS22 |
|---|---:|---:|---:|---:|---:|
| Our Phase-2 base (8M ONNX) | 8.46M / 9.39 MB int8 | .095 / .015 | .133 / .002 | −.038 / −.152 | 1.38% / 4.335 |
| Pocket TTS 2m (external) | 11.7M total / 45 MB | .349 / .377 | .468 / .665 | .135 / .154 | 7.36% / 3.601 |
| Pocket TTS 7m (external) | 16.6M total / 64 MB | .459 / .531 | .548 / .821 | .282 / .415 | 5.75% / 4.181 |
| Pocket TTS 18m (external) | 27.9M total / 107 MB | .487 / **.570** | .561 / **.852** | .336 / **.510** | 6.32% / 4.197 |

- **Working demo:** [`samples/pocket_tts/`](samples/pocket_tts/) — a **CC0
  LibriVox character voice** reference ("Mrs Jones", *Silver Box*, reader Beth
  Thomas; research character demo, not an impersonation) + 2m/7m/18m clones;
  `python run_pocket_demo.py --reference ... --text ...`.
- The user's own voice is **partially cloned** for the first time: 18m + 15.15 s
  reference ECAPA .366 (≈.563 normalized; anchor .612), WER 5.14%, UTMOS22
  4.042. The consented reference clips and comparison clones are public in
  [`samples/user_voice/`](samples/user_voice/); the full raw recording remains
  private.
- Quality trade-off: 7m/18m give WER 4.3–6.3% and UTMOS22 4.0–4.3 (base:
  1.4%/4.34). 7m is the best quality/size balance; 18m the best identity.
- Pocket TTS is **external**: MIT code, CC-BY-4.0 gated weights, official
  weights **not redistributed**, PyTorch CPU, 45–107 MB fp32; not our 8M ONNX
  package. Full report: [`docs/PHASE6_POCKET_TTS.md`](docs/PHASE6_POCKET_TTS.md).

## Phase-5 LCV benchmark (2026-12-16, negative)

Using the CC0 subset of [`RPGForgeAI/librivox-character-voices`](https://huggingface.co/datasets/RPGForgeAI/librivox-character-voices)
(3,713 voices / 18.8 h), we built a reader-disjoint corpus of **888 real
character voices** (449 train readers / 2.32 h; 96 dev; 97 test) with reference =
first 6 s and target = disjoint remaining speech:

- **Baseline on 60 unseen readers:** natural/intelligible (UTMOS22 4.335,
  WER 1.38%) but identity near chance — ECAPA **.095** vs real anchor **.791**
  (normalized **.015**).
- **Text-only LCV adaptation:** best real identity movement so far (normalized
  .035; cross-dataset .002→.059; user −.038→−.015) but WER 5.86%, UTMOS22 3.465.
- **Real decoder fine-tuning at 30× Phase-4 speakers:** still collapses
  intelligibility (WER 100–102%, UTMOS22 1.27–1.31), teacher-forced or
  student-consistent. Frozen-core adapters also degrade quality (WER 4.43%,
  UTMOS22 2.829) with no identity gain.

**Conclusion:** the real-speaker gap is not just data scale; it is structural
(alignment, F0/N, decoder/conditioning, style bottleneck). No LCV-trained
checkpoint is shipped. Full report: [`docs/PHASE5_LCV.md`](docs/PHASE5_LCV.md).

## What does **not** work (honest limits)

- **Real human speakers are not cloned by our 8M ONNX package.** On 6 unseen
  LibriTTS-R speakers the base ONNX prototype scored ECAPA **.201 per clip** vs real anchor .676 and
  cross-voice floor .141 (normalized identity **.076**); the Phase-2 bundle did
  not improve it (.199 / .073). It is intelligible and natural (WER 0.95%,
  UTMOS22 4.365) — which is exactly why ASR/UTMOS are not cloning gates.
- **Our 8M package did not clone the private test voice.** The consented
  own-voice recording scored ECAPA −.034…+.014 with the base package. It is
  partially cloned by the external Pocket TTS path (18m + 15.15 s ref ≈.563
  normalized; 7m ≈.493) and by our fine-tuned 7m-LCV (normalized .406). The
  reference clips and comparison clones are published with consent in
  [`samples/user_voice/`](samples/user_voice/); the full raw recording remains
  private.
- **Naive real-audio fine-tuning failed.** A 15-speaker / 240-utterance
  (~20 min) real corpus with approximate Whisper+G2P alignment was built; every
  real-decoder variant destroyed intelligibility (WER 46–153%, UTMOS22 1.2–1.6)
  even when ECAPA identity rose. Real-trained checkpoints are not published.
- **Voice design** is a feature-level prototype only (template captions, 20
  training speakers; seen-template attribute composite .65, held-out phrasing
  .32; audio eval cut at timebox). No free-form design claim.
- **Direction, emotion and paralinguistic events are not trained.** The parser
  and API reject unsupported controls explicitly.
- **No human listening/MOS study** has been done. No Tamil/Hokkien port yet.
- **Licensing:** weights are a **research-only, non-commercial preview**
  (CC-BY-NC-4.0), not the commercial-clean track. See [Licensing](#licensing).

## Working samples (synthetic voices only)

These are the samples that demonstrate working behaviour. All speech is
**synthetic Kokoro voice identity**, not human voices, and the user's own voice
is **not** included.

- **Upstream baseline** — fixed `af_heart` voice:
  [`samples/phase1/baseline_af_heart_held000.wav`](samples/phase1/baseline_af_heart_held000.wav)
- **Phase-2 continuous clone of synthetic test voices** (single 3–10 s
  reference; target sentence `held_000`, disjoint from the reference):
  - `af_bella`: [reference](samples/phase2/ref_af_bella.wav) → [clone](samples/phase2/spk_onnx_clone_af_bella_held000.wav) (ECAPA .478)
  - `am_fenrir`: [reference](samples/phase2/ref_am_fenrir.wav) → [clone](samples/phase2/spk_onnx_clone_am_fenrir_held000.wav) (ECAPA .687)
  - `bf_emma`: [reference](samples/phase2/ref_bf_emma.wav) → [clone](samples/phase2/spk_onnx_clone_bf_emma_held000.wav) (ECAPA .257)
  - `bm_george`: [reference](samples/phase2/ref_bm_george.wav) → [clone](samples/phase2/spk_onnx_clone_bm_george_held000.wav) (ECAPA .363)
  - teacher anchor: ~.916; cross-voice floor .211; these are **partial**
    timbre transfer, not successful cloning.
- **Phase-1 vs Phase-2 progress** and **speed/pause controls**:
  `samples/phase1/`, and `samples/phase2/README.md`; `runtime_clone_af_bella_hello.wav`,
  `runtime_clone_af_bella_speed_pause.wav`.

See [`samples/SAMPLES.md`](samples/SAMPLES.md) for a table and what each clip
demonstrates.

## Quickstart

### From this GitHub repo (CPU, offline after setup)

```bash
git clone https://github.com/siva-sub/paradee-voice
cd paradee-voice
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py \
  --reference samples/phase2/ref_af_bella.wav \
  --text "Hello. This is a research preview of Paradee Voice." \
  --out demo.wav
```

`run_demo.py` uses the compact ONNX encoder + synthesis graph in `models/`
and the G2P from the upstream `paradee` package. No network is needed at
inference after the environment is installed.

```python
from paradee_voice import ParadeeVoice
m = ParadeeVoice(backend="continuous", model_dir="models/continuous_spk",
                 assets_dir="assets/paradee_v13")
voice = m.clone_voice("samples/phase2/ref_af_bella.wav", name="synthetic_demo")
audio = m.speak("Hello, how are you today?", voice=voice)
# deterministic tags: "[speed=slow] Take your time. [pause=500ms] Done."
```

### From the Hugging Face model repo

```bash
hf download sivasub987/paradee-voice --local-dir paradee-voice-model
cd paradee-voice-model
pip install -r requirements.txt
python run_demo.py --reference samples/phase2/ref_af_bella.wav \
  --text "Hello from the research preview." --out demo.wav
```

The HF repo mirrors the model files (`continuous_spk/`, `encoder/`,
`continuous_pilot/` int8), config, source and samples. Weights are
CC-BY-NC-4.0; code is Apache-2.0 (see [Licensing](#licensing)).

Reference requirements: a 3–10 s clean 24 kHz/mono WAV (the runtime resamples
other rates); English only; no real-person cloning consent is granted by this
preview. Do not upload other people's voices.

## Model files

| Path | Description |
|---|---|
| `models/continuous_spk/synthesis_int8.onnx` | **Best Phase-2** synthesizer, 8,797,801 B (inputs `input_ids`, `speed`, `features[290]` → waveform) |
| `models/continuous_spk/synthesis.onnx` | fp32 synthesizer (35,990,747 B; HF only) |
| `models/encoder/encoder_int8.onnx` | Compact log-mel encoder, 591,197 B (0.59 MB) |
| `models/encoder/encoder.onnx` | fp32 encoder, 2,314,854 B (HF only) |
| `models/continuous_pilot/synthesis_int8.onnx` | Phase-1 comparison checkpoint (HF) |
| `assets/paradee_v13/config.json` | vocab/config needed by the runtime |
| `samples/` | synthetic reference + generated clips |
| `src/paradee_voice/` | API, ONNX runtime, tag parser, voice files, training/eval helpers |
| `scripts/` | data prep, training, oracle, mapping, export, evaluation scripts |
| `docs/` | full research report, architecture, roadmap, experiments, licensing, limitations |
| `results/evidence/` | selected measured reports |

Weights are **not** a clean commercial release. `models/continuous_spk` is
derived from Paradee-8M v1.3 (Apache-2.0) and Kokoro-82M synthetic teacher
outputs (Apache-2.0), with ECAPA/VoxCeleb-based speaker-consistency training and
a compact encoder distilled from ECAPA; the ECAPA/VoxCeleb encoder is
evaluation/training-only and **not shipped**, but the compact encoder and weights
are treated as research-only. See [Licensing](#licensing).

## Evaluation summary

Full reports: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md),
[`docs/BASELINE_EVALUATION.md`](docs/BASELINE_EVALUATION.md),
[`docs/REAL_SPEAKER_PROBE.md`](docs/REAL_SPEAKER_PROBE.md),
[`docs/PHASE2_EXPERIMENTS.md`](docs/PHASE2_EXPERIMENTS.md),
[`docs/PHASE3_EXPERIMENTS.md`](docs/PHASE3_EXPERIMENTS.md),
[`docs/PHASE4_EXPERIMENTS.md`](docs/PHASE4_EXPERIMENTS.md).

| Model | Synthetic test ECAPA (per clip) | Real 6-speaker ECAPA | Real normalized | WER | UTMOS22 |
|---|---:|---:|---:|---:|---:|
| Teacher (Kokoro-82M) | .916 | — | — | 2.62% (40 refs) | 4.445 |
| Upstream Paradee-1.3 baseline (fixed voices) | — | — | — | 2.66% (200/voice) | 4.254 |
| Phase-1 continuous | .443 | .201 | .076 | 0.95% real / 1.07% synthetic | 4.365 |
| **Phase-2 + speaker loss** | **.495** | **.199** | **.073** | **1.04%** synthetic | **4.392** |
| Phase-4 real-audio fine-tune | — | .178* | — | **132.6%** | **1.27** |

\* ECAPA rose while intelligibility collapsed — identity metrics alone are
misleading; WER/UTMOS/listening gates are mandatory. Real speakers were not
cloned by any version.

## Documentation map

- [`docs/RESEARCH.md`](docs/RESEARCH.md) — literature/source-code synthesis, architectures, teachers, data, licensing, risks
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — exact Paradee shapes/conditioning map, proposed architecture, revisions
- [`docs/EXPERIMENTAL_ROADMAP.md`](docs/EXPERIMENTAL_ROADMAP.md), [`TRAINING_STRATEGY.md`](docs/TRAINING_STRATEGY.md)
- [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md), [`ABLATION_RESULTS.md`](docs/ABLATION_RESULTS.md), [`BENCHMARKS.md`](docs/BENCHMARKS.md)
- [`docs/BASELINE_EVALUATION.md`](docs/BASELINE_EVALUATION.md), [`REAL_SPEAKER_PROBE.md`](docs/REAL_SPEAKER_PROBE.md), [`PRIVATE_VOICE_TEST.md`](docs/PRIVATE_VOICE_TEST.md)
- [`docs/PHASE2_EXPERIMENTS.md`](docs/PHASE2_EXPERIMENTS.md), [`PHASE3_EXPERIMENTS.md`](docs/PHASE3_EXPERIMENTS.md), [`PHASE4_EXPERIMENTS.md`](docs/PHASE4_EXPERIMENTS.md)
- [`docs/VOICE_DESIGN_PROTOTYPE.md`](docs/VOICE_DESIGN_PROTOTYPE.md), [`MULTILINGUAL_PORTING.md`](docs/MULTILINGUAL_PORTING.md)
- [`docs/LICENSING.md`](docs/LICENSING.md), [`KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md), [`DELIVERABLES.md`](docs/DELIVERABLES.md)

## Status / roadmap (WIP)

Done: baseline reproduced; style-space and oracle analysis; corrected
speaker-disjoint synthetic pilot; ONNX export + runtime; real-speaker probe;
multi-vector, speaker-loss, F0-loss ablations; feature-level voice-design
prototype; real-domain diagnostics; a first real-audio training pipeline.

Next gates:
1. Real-speaker training with **hours of speech and hundreds of speakers**,
   phoneme-level forced alignment (MFA/CTC), better F0/energy targets, and
   WER/UTMOS/listening gates.
2. Joint/consistent text+decoder training and/or a permitted real-cloning
   teacher or larger decoder; the native 32+16-d style space is also a ceiling
   (oracle real .47 vs anchor .68).
3. E5 design audio evaluation, direction/emotion/events, Tamil/Hokkien port.

## Licensing

- **Code** in this repository: Apache-2.0 (see [`LICENSE`](LICENSE)).
- **Model weights and synthetic audio** (`models/`, `samples/`): **CC-BY-NC-4.0**,
  research preview only, non-commercial (see [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md)).
  This is the research-only track because of ECAPA/VoxCeleb-derived training and
  synthetic teacher provenance; it is **not** the commercial-clean track.
- **Not included / not redistributed:** the full raw user voice recording and
  unrelated private clips (the short consented reference clips and comparison
  clips are public in `samples/user_voice/`); LibriTTS-R audio or real-speaker clones; the ECAPA/WavLM/Whisper/
  UTMOS evaluation models; any non-commercial teacher weights/outputs; upstream
  Kokoro voicepacks. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
  [`docs/LICENSING.md`](docs/LICENSING.md).
- Do not use this preview to clone a person without their explicit consent; do
  not present synthetic Kokoro voices as real people or as Kokoro/hexgrad
  endorsement. Commercial use requires the clean-track rebuild described in
  `docs/LICENSING.md` and counsel review.

## Citation / attribution

- Paradee: Sahil Mahendrakar, *Paradee: Distilling Kokoro-82M into an
  8M-Parameter Single-Voice Text-to-Speech Model* (2026), Apache-2.0,
  https://github.com/sahilmahendrakar/paradee.
- Kokoro-82M: hexgrad, Apache-2.0, https://huggingface.co/hexgrad/Kokoro-82M.
- Evidence & evaluation: SpeechBrain ECAPA, WavLM, Whisper, UTMOS22/UTMOSv2,
  faster-whisper, misaki/spaCy/num2words, ONNX Runtime, NumPy, librosa,
  soundfile — see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

*Built as a research preview, 2026-12-16. Work in progress; negative results
are part of the result.*
