# Published research preview (WIP) — links and contents

**Published:** 2026-12-16. **Track:** research-only preview / work in progress.
**Not a product and not a real-speaker cloner.** Weights and synthetic samples
are **CC-BY-NC-4.0**; code is **Apache-2.0**. See
[LICENSING.md](LICENSING.md) and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## Links

| Where | URL |
|---|---|
| GitHub repository | https://github.com/siva-sub/paradee-voice |
| GitHub WIP release | https://github.com/siva-sub/paradee-voice/releases/tag/v0.1.0-wip |
| Hugging Face model (checkpoint + model card) | https://huggingface.co/sivasub987/paradee-voice |
| Hugging Face static sample gallery | https://huggingface.co/spaces/sivasub987/paradee-voice-demo |
| Upstream Paradee-8M v1.3 | https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3 |

## What was published

### GitHub (`siva-sub/paradee-voice`)
- `README.md` (WIP overview, quickstart, samples, metrics, limits),
  `MODEL_CARD.md`, `CITATION.cff`.
- `src/paradee_voice/` (API, ONNX runtime, tag parser, voice files, models,
  evaluation helpers), `scripts/` (corpus prep, training, export, oracle,
  mapping, real eval), `tests/` (21 tests).
- `docs/` — full research report, architecture, roadmap, training strategy,
  experiment log, ablations, benchmarks, baseline audit, real-speaker probe,
  Phase-2/3/4 experiments, voice-design prototype, private-voice test,
  licensing, limitations, deliverables, publishing notes.
- `models/continuous_spk/synthesis_int8.onnx` (8.80 MB), `models/encoder/encoder_int8.onnx`
  (0.59 MB), metadata; `assets/paradee_v13/config.json`.
- `samples/phase1/`, `samples/phase2/` (synthetic Kokoro voices only; refs +
  generated clips + demo output), `samples/SAMPLES.md`.
- `results/evidence/` — selected measured reports.
- `requirements.txt`, `run_demo.py`, `.gitignore`.
- Release tag `v0.1.0-wip` with notes and links.

### Hugging Face model (`sivasub987/paradee-voice`)
- `models/continuous_spk/`: `synthesis_int8.onnx` (8.80 MB), `synthesis.onnx`
  (fp32, 36 MB), `meta.json`.
- `models/encoder/`: `encoder_int8.onnx` (0.59 MB), `encoder.onnx` (fp32),
  `meta.json`.
- `models/continuous_pilot/synthesis_int8.onnx` (Phase-1 comparison).
- `assets/paradee_v13/config.json`, `src/`, `run_demo.py`, `requirements.txt`.
- `samples/phase1/`, `samples/phase2/`, `samples/SAMPLES.md`.
- `docs/` and `results/evidence/`.
- Model card (`README.md`) with `license: cc-by-nc-4.0`, `work-in-progress`,
  `research-only`, base models `sahilmahendrakar/Paradee-8M-v1.3` and
  `hexgrad/Kokoro-82M`, metrics and limitations.
- `LICENSE` (CC-BY-NC-4.0), `LICENSE_CODE_Apache-2.0.txt`,
  `LICENSE_WEIGHTS.md`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`.

### Hugging Face static Space (`sivasub987/paradee-voice-demo`)
- Static gallery (`index.html`) of working synthetic-voice samples: baseline
  `af_heart`, Phase-2 clones for `af_bella`, `am_fenrir`, `bf_emma`,
  `bm_george` with references, speed/pause control sample, published-package
  smoke test, metrics table and honest limitations.
- **No fixed/automatic Gradio inference**: HF currently requires a PRO
  subscription to host Gradio/Docker Spaces on free CPU; the static gallery is
  free and shows the working samples. Local interactive inference is
  `run_demo.py` (validated from a fresh clone and from an HF download).

## Phase-5 LCV update (2026-12-16)

Added to the GitHub/HF docs and evidence: [PHASE5_LCV.md](PHASE5_LCV.md) and
`results/evidence/lcv/` with the LCV reader-disjoint benchmark (60 unseen
readers; baseline ECAPA normalized .015, WER 1.38%, UTMOS22 4.335), text-side
and decoder-side real fine-tuning at 449 training readers/2.32 h, and its
negative result (real decoders still WER ~100%; text-only WER 5.86%/UTMOS 3.465;
frozen-core WER 4.43%/UTMOS 2.829). LCV scripts (`select_lcv.py`,
`lcv_download.py`, `prepare_lcv_corpus.py`, `merge_lcv_shards.py`,
`lcv_repair.py`, `eval_lcv.py`, `lcv_metrics.py`) and Modal stages are included.
Dataset: https://huggingface.co/datasets/RPGForgeAI/librivox-character-voices
(CC0 LibriVox drama + CC-BY LibriTTS-R/VCTK; **not redistributed**; no
impersonation of readers). LCV-trained checkpoints remain experimental and are
**not** uploaded or shipped. No LCV clips, real-reader clones or user audio are
published.

## Phase-6 Pocket TTS update (2026-12-16)

Added [PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md) and
[LITERATURE_REVIEW_REAL_CLONING.md](LITERATURE_REVIEW_REAL_CLONING.md), the
Pocket TTS benchmark results (`results/eval_pocket_{2m,7m,larger-baseline}_report.json`,
`eval_pocket_usercon*` logs) and a working external cloning demo:

- `samples/pocket_tts/` — CC0 LibriVox reference (`yJXnC3u3DhUBQYykKyy6g`,
  "Mrs Jones" from *Silver Box*, reader Beth Thomas) + 2m/7m/larger-baseline Pocket TTS
  clones; research character-voice demo, **not an impersonation**.
- `run_pocket_demo.py`, `requirements-pocket.txt`, `scripts/gen_pocket_eval.py`,
  `scripts/eval_generated_identity.py`.
- Result: Pocket TTS 7m/larger-baseline clone real speakers (LCV ECAPA normalized
  .531/.570 vs base .015; real .821/.852 vs .002; user .415/.510 with 7.45 s
  reference, ≈.493/.563 with 15.15 s) at WER ~4–6%, UTMOS22 ~4.0–4.3.
  **Pocket TTS weights are official CC-BY-4.0 gated weights and are NOT
  redistributed**; code is MIT; not our 8M ONNX package. The user's private
  voice clones remain unpublished. See Phase-6 report.

## User's own consented voice comparison (published 2026-12-16)

At the project owner's explicit request, the reference clips and clone
comparison for their own voice are now public:

- `samples/user_voice/` (GitHub + HF model repo + HF Space gallery): 7.45 s and
  15.15 s reference clips, same-words clones (our fine-tuned 7m-LCV, official
  Pocket TTS 7m/larger-baseline), held-out-sentence clones, reference→clone single files,
  and `comparison.html`.
- Terms/consent: reference recording of the project owner, published for
  research comparison only; do **not** impersonate or reuse this voice,
  including for training third-party voice-cloning models; samples/weights are
  research preview, non-commercial (CC-BY-NC-4.0); removal on request. The full
  raw recording and unrelated private artifacts are **not** published.
- Public pages: https://github.com/siva-sub/paradee-voice/tree/main/samples/user_voice
  and https://huggingface.co/spaces/sivasub987/paradee-voice-demo.
- Docs updated: [PRIVATE_VOICE_TEST.md](PRIVATE_VOICE_TEST.md),
  [LICENSING.md](LICENSING.md), [THIRD_PARTY_NOTICES.md] (repo root).

## Phase-7 our own fine-tune (2026-12-16)

Added [PHASE7_OWN_FINETUNE.md](PHASE7_OWN_FINETUNE.md), configs
(`configs/pocket_model_7m.yaml`, `configs/pocket_ours_7m.yaml`), the LCV-to-
Pocket manifest builder, training code path (`pocket_ours_train` Modal stage),
log and metrics (`results/evidence/pocket_ours/`), and a CC0-reference demo
(`samples/pocket_tts/ours7m_lcv_clone_mrs_jones.wav`). Result: our own 7m-LCV
checkpoint clones real speakers at near-official quality (LCV ECAPA .451/.521;
real .520/.768; user .277/.406; WER 4.0–6.0%, UTMOS22 4.12–4.22), but does not
beat official 7m and is a fine-tune, not from scratch. **Weights are private/
experimental (derivative of gated CC-BY-4.0 Pocket TTS) and are not published**;
user private clips `samples/private_voice/ours7m_s250/` are not published.

## What is **not** published

- The **full raw** user voice recording and unrelated private artifacts (the
  short reference clips and clone comparison are now published with explicit
  consent in `samples/user_voice/`; do not impersonate or reuse the voice).
- LibriTTS-R raw audio, speaker identities/transcripts beyond metadata, or any
  real-speaker clones.
- Real-audio-trained checkpoints from Phase 4 (they failed intelligibility;
  WER 46–153%). Not shipped and not uploaded.
- ECAPA/VoxCeleb, WavLM, Whisper, UTMOS models, or Kokoro voicepacks.
- Full training corpora, teacher audio, large baseline/probe audio sets, or
  cloned upstream research repositories (`vendor/`). Selected evidence reports
  are included; the full local results remain in the working project/volume.
- Any commercial-clean release: this is the **research-only** track.
- Any Pocket TTS weights or voice-cloning assets; only links, code, our CC0
  reference demo outputs and the consented user-voice comparison
  (`samples/user_voice/`) are published. Other private clips
  (`samples/private_voice/`) are not published.

## Verification performed

- Fresh `git clone` of the GitHub repo → `run_demo.py` generates audio with the
  bundled int8 models (3.17 s sample, peak 0.355).
- `hf download sivasub987/paradee-voice --local-dir ...` → `run_demo.py` generates
  audio (3.08 s sample, peak 0.344).
- HF model page and Space page return HTTP 200; sample audio URLs resolve.
- Static Space gallery audio players point to uploaded synthetic samples.
- Tests: 21/21 on Modal, 15 local parser/voice/API tests.

## Updating the preview

```bash
# rebuild curated release dirs (see scripts/curate_release.py if present or the dist/ layout)
# GitHub
cd dist/github && git add -A && git commit -m "..." && git push origin main
gh release edit v0.1.0-wip -R siva-sub/paradee-voice --notes "..."

# Hugging Face model
hf upload sivasub987/paradee-voice dist/hf . --type model --commit-message "..."

# Static Space gallery
hf upload sivasub987/paradee-voice-demo dist/static_space . --type space --commit-message "..."
```

## Privacy / takedown

The private voice test was performed with the user's explicit consent for
testing only. Raw audio and clones remain in the private working project and
Modal volume (`/data/runs/private_voice`), not in any public repo. Remove them
on request. No LibriTTS-R speaker is identified or attributed; no real-speaker
clones are published.

## Known issues / WIP caveats

- Model weights are research-only and not commercial-clean (ECAPA-derived
  training; synthetic Kokoro teacher; research prompts).
- No interactive hosted demo (free HF CPU Spaces do not host Gradio/Docker).
- The model does not clone real speakers; the user's own voice was not cloned;
  real-audio fine-tuning failed at the current data scale.
- No human MOS/listening; UTMOS/WER are proxies.
- E5 voice design is feature-level only; direction/emotion/events are not trained.
