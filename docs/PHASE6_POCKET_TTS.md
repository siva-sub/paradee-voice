# Phase-6 — a working real-speaker cloning path: Kyutai Pocket TTS benchmark

**Status:** 2026-12-16. **Positive result for real-speaker cloning**, using an
external open model; our own 8M ONNX package still does **not** clone real
speakers. Companion docs: [LITERATURE_REVIEW_REAL_CLONING.md](LITERATURE_REVIEW_REAL_CLONING.md),
[PHASE5_LCV.md](PHASE5_LCV.md), [PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md),
[BENCHMARKS.md](BENCHMARKS.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## 1. What changed

The literature survey ([LITERATURE_REVIEW_REAL_CLONING.md](LITERATURE_REVIEW_REAL_CLONING.md))
concluded that no 8–12M peer-reviewed system clones real speakers with our
32+16-d style interface/source-filter decoder, and that the only sub-20M
cloning evidence is Kyutai's **Pocket TTS** small models (18.2M / 6.9M / 1.9M
flow-LM+decoder, 11.7–27.9M total parameters including the Mimi codec). Pocket
TTS clones from an **in-context reference audio prompt** (no reference
transcript, no speaker encoder) with a continuous-latent flow-matching model
and 12.5 Hz Mimi codec, trained on ~2,000 h HiFiTTS-2.

We benchmarked the official `pocket-tts` 4.0.1 package and its English small
models on our exact real-speaker harness. **They clone real speakers.**

## 2. Setup

- Models: `english_larger-baseline_2026-10`, `english_7m_2026-10`, `english_2m_2026-10`
  (official Kyutai weights, gated repo `kyutai/pocket-tts`, loaded via
  `TTSModel.load_model`). CPU inference; no per-speaker fine-tuning; no
  inference-time optimisation; one reference clip; no reference transcript.
- LCV: 60 unseen test readers, reference = first 6 s of the CC0 clip, 5 heldout
  probe sentences; same anchors/floors as Phase 5.
- Real: 6 LibriTTS-R speakers + LCV 251/6345 + user `siva` (private), 20
  heldout sentences each; reference = `ref_main.wav` (7.45 s for user; 15.15 s
  concatenated test below); same anchors/floors as Phase 4/5.
- Metrics: exact same ECAPA/WavLM identity normalization, faster-whisper
  large-v3 WER/CER, UTMOS22/UTMOSv2, F0/HNR as Phases 2–5.

## 3. Identity: the first working real-speaker cloning

| Model | Total params / fp32 file | LCV ECAPA same / norm | LCV WavLM norm | Real-speaker ECAPA same / norm | Real WavLM norm | User ECAPA same / norm |
|---|---:|---:|---:|---:|---:|---:|
| **Phase-2 base (our 8M ONNX)** | 8.46M / 9.39 MB int8 | .095 / **.015** | .429 | .133 / **.002** | .587 | −.038 / −.152 |
| **Pocket TTS 2m** | 11.7M / 45 MB | .349 / .377 | .800 | .468 / .665 | .925 | .135 / **.154** |
| **Pocket TTS 7m** | 16.6M / 64 MB | .459 / .531 | .873 | .548 / .821 | .989 | .282 / **.415** |
| **Pocket TTS larger-baseline** | 27.9M / 107 MB | .487 / **.570** | .900 | .561 / **.852** | 1.024 | .336 / **.510** |

- LCV anchor same .791 (ECAPA), real anchor .658, user anchor .612; LCV real
  cross floor .085, real .128, user .048. (The larger-baseline label is 15.6M LM + 2.6M
  decoder; total params above include the Mimi codec/other modules.)
- Real-speaker normalized identity is **.67–.85** for 2m–larger-baseline (vs .002 base);
  every one of the 8 held-out LibriTTS/extra speakers clones (ECAPA .44–.64),
  while the user is partially cloned (.15 → .51 with 7.45 s reference).
- **Longer reference helps the user:** concatenating `ref_main + ref_alt`
  (15.15 s) raises user ECAPA gen-same from .282→.326 (7m) and .336→.366 (larger-baseline);
  normalized ≈ **.493** (7m) and **.563** (larger-baseline). This matches Pocket TTS
  guidance of 10–20 s clean reference.
- LCV subgroups for larger-baseline are uniform: female .574 / male .567; acted .577 /
  read .564; adult .581 / young .561 / old .569 / child .520 (n=4). Cloning is
  not limited to a demographic slice.

## 4. Quality: a real trade-off, not free

| Model | LCV UTMOS22 / UTMOSv2 | LCV WER / CER | Real 2086 UTMOS22 / WER | User siva UTMOS22 / WER |
|---|---:|---:|---:|---:|
| Phase-2 base | **4.335 / 3.386** | **1.38% / 0.88%** | **4.418 / 1.14%** | **4.361 / 0.86%** |
| Pocket TTS 2m | 3.601 / 2.450 | 7.36% / 2.23% | 3.778 / 7.43% | 3.708 / 8.00% |
| Pocket TTS 7m | 4.181 / 3.031 | 5.75% / 1.81% | 4.312 / 4.29% | 4.215 / 5.43% |
| Pocket TTS larger-baseline | 4.197 / 3.094 | 6.32% / 1.92% | 4.315 / 5.43% | 4.042 / 5.14% |

- 2m is intelligible but noisier (UTMOS 3.6–3.8, WER 7–8%).
- **7m is the best quality/size balance**: UTMOS 4.18–4.31, WER 4.3–5.8%,
  cloning .53 LCV / .82 real / .415–.493 user.
- **larger-baseline gives the best identity** (.57 LCV / .85 real / .510–.563 user) with
  similar quality to 7m (WER 5.1–6.3%, UTMOS 4.04–4.20).
- Both are less accurate/natural than our Phase-2 base (WER 1.4%, UTMOS 4.34)
  but they actually clone; Phase-2 is the better generic TTS, Pocket is the
  working cloning path. CPU generation is fast (~0.5–0.75 s for ~4.3 s audio
  on this host, plus ~0.7 s prompt state), fully offline after weights load.

## 5. Why this works and our 8M path did not

- **In-context audio prompt instead of a 16-d style bottleneck.** The reference
  is carried as a cached latent prompt/state; there is no 32+16-d squeeze and no
  speaker-encoder OOD gap.
- **End-to-end continuous-latent flow matching + Mimi codec**, not a
  source-filter harmonic/noise decoder conditioned on teacher-forced real
  F0/N/asr; no reference transcript or external alignment is needed.
- **2,000 h HiFiTTS-2** (LibriVox, ~5k speakers) vs our 2.32 h / 449 readers,
  and a training objective that directly models speech latents.
- Our Phase-4/5 failures (WER 46–102% for real decoders) are therefore
  architectural/conditioning failures, as the literature review predicted.

## 6. Constraints, licensing and packaging

| Item | Pocket TTS 2m | 7m | larger-baseline |
|---|---:|---:|---:|
| Official LM+decoder params | 1.9M | 6.9M | 18.2M |
| Total safetensors params (incl. Mimi) | 11.7M | 16.6M | 27.9M |
| fp32 weights on disk | 45 MB | 64 MB | 107 MB |
| Runtime | PyTorch 2.5+, CPU offline | same | same |

- **Licences:** `pocket-tts` code is MIT; official weights are **CC-BY-4.0**
  (gated repo `kyutai/pocket-tts`; request access; do **not** redistribute the
  weights in our repos). Training data HiFiTTS-2 (CC BY 4.0); voices have their
  own licences. We do **not** redistribute Pocket TTS weights or voices; we
  benchmark/link the official model and publish our own CC0-reference demo
  outputs with attribution. Citation: Kyutai Pocket TTS / CALM
  (arXiv:2509.06926), https://github.com/kyutai-labs/pocket-tts,
  https://huggingface.co/kyutai/pocket-tts.
- **Not our 8–12M ONNX package:** fp32 models are 45–107 MB, and runtime is
  PyTorch, not our 0.59 MB encoder + 8.8 MB ONNX synthesis. 2m has 11.7M total
  params and is the plausible candidate for int8/ONNX compression towards
  ≤15 MB, but no such compressed build has been made/validated here.
- **Ethics:** the reference demo uses a **CC0 LibriVox character voice**
  (`yJXnC3u3DhUBQYykKyy6g`, "Mrs Jones" from *Silver Box*, reader Beth Thomas)
  and is labelled a research demonstration, not an impersonation. The user's
  private voice and its clones are **not published**; keep them private and
  delete on request. Do not clone other people without consent.

## 7. Recommendation / next steps

1. **Use Pocket TTS 7m or larger-baseline as the real-cloning path now** (research preview),
   with Phase-2 ONNX retained as the small generic TTS. 7m for WER/UTMOS balance,
   larger-baseline for best identity; give the user a 10–20 s clean reference for best
   personal results.
2. **Packaging/size:** evaluate Pocket 2m/7m quantization (int8/4-bit), ONNX or
   CTranslate2 export, or distillation of larger-baseline/7m into our 8–12M ONNX runtime.
   Only 2m is close to the 12M-parameter constraint; weights would need
   compression to approach 12–15 MB.
3. **If in-house 8M cloning is required:** port the in-context continuous-latent
   flow-matching recipe (no style bottleneck, no teacher-forced F0/N) and train
   on LibriTTS-R (585 h, 2,456 speakers) / HiFiTTS-2 / MLS; exact alignments;
   speaker-prompt audio. Pocket TTS larger-baseline/7m (CC-BY-4.0) is a permitted teacher
   for distillation subject to licence review.
4. **User voice:** current best private clone larger-baseline with 15.15 s concatenated
   reference: ECAPA .366 (normalized ≈.563), WavLM .945, WER 5.14%,
   UTMOS22 4.042; 7m: ECAPA .326 (≈.493), WavLM .896, WER 5.43%, UTMOS 4.215.
   Private clips are in `samples/private_voice/pocket_{2m,7m,larger-baseline}` (7.45 s ref)
   and `pocket_{7m,larger-baseline}_15sref`; not published.
5. **Next benchmarks:** default 100M English Pocket TTS (quality/identity
   ceiling), multi-reference prompting, VCTK/Expresso cross-domain, human
   listening; and quantized 2m size/latency.

## 8. Artifacts

- Scripts: `scripts/gen_pocket_eval.py` (generation), `scripts/eval_generated_identity.py`
  (external-audio identity harness), `run_pocket_demo.py` (local clone demo),
  `requirements-pocket.txt`; Modal stages `eval_generated_identity`.
- Reports: `results/eval_pocket_{2m,7m,larger-baseline}_report.json`,
  `results/lcv_audio_metrics_pocket{2m,7m,larger-baseline}20.json`,
  `results/real_audio_metrics_pocket{2m,7m,larger-baseline}.json`; private user concat
  reports `results/eval_pocket_usercon{7m,larger-baseline}.log`.
- Public demo: `samples/pocket_tts/` (CC0 reference + 2m/7m/larger-baseline clones);
  private user clips under `samples/private_voice/`.
- Generated audio remains on the private Modal volume `/data/runs/pocket_eval`
  and `/data/runs/pocket_user`; only aggregate metrics and the CC0 demo are
  published.
