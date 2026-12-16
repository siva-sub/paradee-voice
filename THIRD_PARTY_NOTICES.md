# Third-party notices and provenance

Paradee Voice is a research preview. It builds on, evaluates with, or derives
from the following projects. Nothing here implies endorsement by the upstream
authors.

## Model / teacher / base

- **Paradee-8M v1.3** — Sahil Mahendrakar, Apache-2.0, code and released weights,
  https://github.com/sahilmahendrakar/paradee and
  https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3. Our core is derived
  from and initialised from this checkpoint; the upstream baseline int8 ONNX is
  also evaluated in our reports (not shipped in `models/`).
- **Kokoro-82M** — hexgrad, Apache-2.0, https://huggingface.co/hexgrad/Kokoro-82M.
  The 28 English Kokoro voices were used as synthetic teachers; voice identities
  are synthetic personas, and named-voice cloning is R&D only, not an
  endorsement or a claim about real people.
- **misaki** — hexgrad, Apache-2.0 (G2P, English); **spaCy** (MIT), **num2words**
  (LGPL-2.1; used by the upstream `paradee` package; keep as a separate
  dependency, do not statically bundle). Upstream `paradee` G2P fallback is
  Apache-2.0.
- **WikiText-103 / upstream heldout prompts** — CC BY-SA 3.0 / GFDL; research
  prompts used in training/evaluation; **not redistributed** in this repo.
- **Kokoro voicepacks** — Apache-2.0; not redistributed here; voice-likeness
  review is required before any commercial or named-voice release.

## External working cloning path — Kyutai Pocket TTS (Phase-6, not shipped/redistributed)

- **Pocket TTS** — Kyutai Labs, code MIT,
  https://github.com/kyutai-labs/pocket-tts; official English small weights
  **CC-BY-4.0**, gated at https://huggingface.co/kyutai/pocket-tts (request
  access; do not re-upload). Paper: CALM, arXiv:2509.06926. Training data:
  HiFiTTS-2 (NVIDIA; CC BY 4.0, LibriVox) plus voice prompts with their own
  licences (https://huggingface.co/kyutai/tts-voices). We benchmark the official
  weights and publish our own **CC0 LibriVox reference** demo outputs with
  attribution (Beth Thomas / LibriVox; "Mrs Jones" from *Silver Box*); **no
  Pocket TTS weights or voices are redistributed**, and the user's private
  voice/clones are not published. Pocket TTS is an external research model and
  not part of our Apache-2.0 code / CC-BY-NC-4.0 weights package. Do not use it
  to impersonate readers or real people.

- **Phase-7 derivative checkpoint:** our fine-tuned Pocket TTS 7m (`ours7m-LCV`,
  trained on CC0 LCV train readers) is a derivative of the gated CC-BY-4.0
  Pocket TTS weights. It is kept private/experimental and is **not
  redistributed**; any redistribution must satisfy CC-BY-4.0 attribution and the
  official gated terms. Configs, scripts, logs/metrics and our CC0-reference
  demo output are published without weights.

## Breeze TTS 2 reference samples (research/non-commercial; not shipped)

- `samples/breeze_tts/` and Breeze reference clips in `samples/compact_control/`
  are outputs of **Breeze TTS 2** (BreezeBlue / RESONIA, INC.), used here as a
  research/non-commercial reference/teacher for the compact controller. They are
  governed by the **BreezeBlue Research and Non-Commercial License**; no
  commercial rights are granted; Breeze weights are not redistributed; no
  impersonation or reuse of real voices. User-voice Breeze outputs are kept
  private and are not in the public repo.
- Our controller (`models/voice_control/`) was trained from measurements of
  these research outputs, not from Breeze weights. Research prototype only.

## OmniVoice reference samples (CC-BY-NC; not shipped)

- `samples/multilingual/reference/` contains reference outputs of
  `k2-fsa/OmniVoice` (code Apache-2.0; weights CC-BY-NC; Higgs tokenizer terms)
  used only to check multilingual coverage. OmniVoice weights (0.6B) are not
  redistributed or shipped. No OmniVoice LoRA was trained.

## Project owner's own voice (consented publication)

- The 7.45 s and 15.15 s reference clips and reference-vs-clone comparison in
  `samples/user_voice/` are the project owner's own recording, published at
  their explicit request for research comparison. Do **not** impersonate or
  reuse this voice, including for training third-party voice-cloning models;
  research preview, non-commercial (CC-BY-NC-4.0); removal on request. The full
  raw recording is not published. No third-party human voice is included.

## Training / evaluation tools (not shipped as model weights)

- **SpeechBrain ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`) — Apache-2.0
  code; trained on VoxCeleb1+2 (research-only). Used for training-time speaker
  consistency, the compact-encoder distillation target, and evaluation; not
  shipped. Our compact encoder and speaker-loss weights are therefore treated
  as research-only.
- **WavLM X-Vector** — Microsoft; code MIT; weights CC BY-SA 3.0; VoxCeleb
  fine-tune; evaluation-only, not shipped.
- **Whisper large-v3 / faster-whisper** — MIT; used for WER/CER and approximate
  word alignment in the Phase-4 experiments; not shipped.
- **UTMOS22-strong (SpeechMOS v1.2.0)** and **UTMOSv2** — MIT; evaluation-only.
- **LibriVox Character Voices** (`RPGForgeAI/librivox-character-voices`) —
  3,713 reference clips / 18.8 h from LibriVox dramatic readings; 3,300 clips
  CC0 1.0, 305 LibriTTS-R + 108 VCTK CC BY 4.0. Used for the Phase-5 reader-
  disjoint benchmark and training; **no raw clips or real-reader clones are
  redistributed**. The dataset card asks users not to impersonate the readers.
  Credit: RPGForgeAI and the LibriVox volunteers; LibriTTS-R (Koizumi et al.,
  2023) and VCTK (Yamagishi et al., 2019) for the CC-BY clips.
- **LibriTTS-R dev.clean** — CC BY 4.0, Koizumi et al. (2023), derived from
  LibriTTS/LibriSpeech/LibriVox. Used in the real-speaker probe and Phase-4
  experiments; **raw audio and real-speaker clones are not redistributed**.
  Readers did not explicitly consent to voice cloning; those outputs are
  research-only and must not be attributed to the readers.
- **Demo/reference voices:** only synthetic Kokoro voices are bundled in
  `samples/`. The private own-voice test used an explicitly provided recording
  that is kept private and is not included.
- **ONNX Runtime** (MIT), **NumPy** (BSD-3), **librosa** (ISC), **soundfile**
  (BSD-3, libsndfile LGPL-2.1), **PyTorch** (BSD-3), **torchaudio** (BSD-2),
  **huggingface_hub** (Apache-2.0), **pytest** (MIT), **Modal** (commercial
  compute service used for training/evaluation, not a runtime dependency).
- **Upstream training dependencies** of Paradee/Kokoro (e.g. `openai-whisper`,
  `jiwer`, `datasets`, `phonemizer`/eSpeak optional GPL-3.0) are not bundled in
  the runtime; the runtime uses only the dependencies in `requirements.txt`.

## Licence summary

- Code in this repository: Apache-2.0 (`LICENSE`).
- Model weights and synthetic audio: CC-BY-NC-4.0 (`LICENSE_WEIGHTS.md`).
- This is a research preview; commercial use is not granted. See
  `docs/LICENSING.md` for the full two-track licensing analysis.
