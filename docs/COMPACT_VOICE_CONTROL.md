# Compact voice direction and design — prototype (2026-12-16)

**Question.** Can a compact package (8–12M parameters, ≤12 MB int8/ONNX) do
**voice direction** and **voice design** without shipping a 0.5B–3.5B model?

> **Update (v2):** for text-driven intonation, modulation and emphasis (`*word*`,
> question/exclamation contours, F0 range/final contour, WORLD F0 editing), see
> [`COMPACT_INTONATION_V2.md`](COMPACT_INTONATION_V2.md) and
> `samples/compact_control_v2/`. The v1 prototype below is the baseline.

**Answer (this prototype).** Partly. We trained a **0.54M-parameter, 2.1 MB
controller from scratch** and paired it with our existing **8M Paradee ONNX
base** (8.46 MB): **8.43M parameters, 10.56 MB total**. It gives working
*prosody-level* direction (pace, pitch, energy, whisper) and *catalogue-level*
voice design (gender/accent heuristics → one of the base's four English voices,
plus prosody controls). It does **not** create new timbres or match Breeze TTS 2's
free-form design; that needs a larger design encoder and a much larger speaker
corpus (see §5).

Breeze TTS 2 is used only as a **reference teacher/measurement source** here; its
weights and 3.5B model are not shipped. OmniVoice (0.6B / ~2.7 GB) is also
reference-only and not shipped — too big for the 8–12M target. Tiny-TTS has no
released inference code, no licence, and no `tinytts` package, so it could not be
used as a teacher.

## 1. Package

| component | params | size | notes |
|---|---:|---:|---|
| Paradee 8M English ONNX base | 7,884,786 | 8.46 MB int8 | 4 English voices (`af_heart`, `bf_isabella`, `am_puck`, `bm_fable`) + hi/fr/es |
| compact controller (ONNX) | 541,836 | 2.1 MB fp32 | hashed char/word n-gram features (2048) → MLP 128→64→ two heads |
| **total** | **8,426,622** | **10.56 MB** | within 8–12M / ≤12 MB |

The controller is in `models/voice_control/` (`controller.onnx`, `controller.pt`,
`metrics.json`); renderer is `scripts/control_render.py`; training/data code is
`scripts/control_build.py`; evaluation is `scripts/control_eval.py`.

## 2. What the controller predicts

Input: a natural-language description/instruction (English). Features are hashed
character 3–5-grams + word unigrams/bigrams into 2048 dims. Two small MLP heads:

- **Design head** (description, no reference): `voice_logits[4]` (which of the
  4 base English voices), pitch shift (semitones, relative to corpus gender
  median), rate (words/s), energy offset (dB), whisper probability.
- **Direction head** (instruction on a chosen base voice): pitch shift
  (semitones vs reference), log rate ratio, energy delta (dB), whisper
  probability.

At render time the base TTS first produces a neutral utterance; the predicted
targets are converted into `librosa` time-stretch, pitch-shift, gain and a
lightweight breathiness filter (`scripts/control_render.py`). Outputs are peak
normalised to 0.85 for A/B listening. A small **keyword calibration** blends
hand-set prosody priors with the learned head for the demo renders (the
"calibrated" column below); raw-model metrics are also reported.

## 3. Training data (Breeze TTS 2 reference measurements)

- **Design**: 17 train clips (Breeze TTS 2 designs, en) + 11 held-out design
  prompts; 15 training direction clips (same reference voice with different
  instructions, en) + 2 held-out directions. Two extra Breeze direction refs
  (British newsreader / Singaporean auntie) supplied 12 more direction rows.
- Reference clips are Breeze TTS 2 outputs (research/non-commercial). Only
  **measurements** are used: median F0 (pyin), words/s, RMS dB, whisper keyword,
  voice choice by description; no Breeze weights are used. Breeze outputs are
  reference samples (`samples/breeze_tts/`) and are not part of the package.
- The controller is trained from scratch (PyTorch, 600 epochs, AdamW); data and
  code are reproducible. This is a **small-n pilot** (17/15 train, 11/2 eval):
  treat metrics as indicative, not a benchmark.

## 4. Results (raw controller, held-out)

| task | n eval | voice acc | whisper acc | pitch MAE | rate MAE | energy MAE |
|---|---:|---:|---:|---:|---:|---:|
| design | 11 | 1.00 | 1.00 | 3.11 st | 0.48 w/s | 3.04 dB |
| direction | 2 | — | 1.00 | 8.13 st | 0.07 log-ratio | 1.65 dB |

- Voice selection and whisper-flag detection are exact on this tiny held-out set
  (labels come from description keywords/F0 heuristics, so this is easier than
  free-form design).
- Pitch/rate/energy regression is **approximate**; direction pitch error is high
  (n=2 held out; the model is under-trained for direction).
- No human MOS/native listening. Whisper large-v3 content check on the rendered
  samples (`results/asr_probe_compact.json`): all 11 design outputs and all 7
  direction/demo outputs were intelligible and matched their text; the hardest
  design item (light Singaporean auntie) degraded to “come lost and down first …
  Koki”; whisper outputs remained intelligible. This is a content check, not a
  MOS or style-accuracy evaluation.

**Audible examples** (`samples/compact_control/`):
- Design: 11 held-out descriptions; Breeze reference vs base vs ours.
- Direction: 2 held-out + 5 demo directions; base vs ours vs Breeze reference.
- Per-sample targets, chosen controls and measurements: `results/compact_control_eval.json`.

What works: old/deep/whisper/Singaporean-auntie descriptions visibly move pitch,
rate and breathiness; British/UK male/female descriptions select the UK base
voices; whisper reduces level and adds breath. What does not: "angry", "sad",
"warm" and other subtle directions are only roughly reflected; rate control
often saturates; voice design cannot leave the 4-voice English palette; Chinese
cannot be rendered by this base (no compact Chinese TTS yet).

## 5. Honest limits and what a real compact design/direction model needs

This prototype is **direction/design control over an existing 8M base**, not a
new from-scratch TTS with learned expression. The literature (companion reports)
says:

1. **Breeze-level free-form design is not an 8M capability.** No sub-100M system
   in the survey does natural-language voice design; the compact route is
   **typed attributes → 48-d style** (E5 prototype) with 200–500+ speakers, or
   **design-then-clone** via a large teacher. Our 4 English voices cannot
   represent Breeze's novel timbres.
2. **Typed/emotion rows, not free-form captions, are the realistic 8M route.**
   Per-voice emotion/event rows + shared Δlog-F0/Δlog-energy/Δlog-duration control
   heads + tag tokens, ~0.5–1.5M encoder, CFG dropout 10–15%, total ≤10M.
3. **A true compact design model** needs: a caption encoder trained on 200–500+
   speakers with natural captions (ParaSpeechCaps/LibriTTS-P/TextrolSpeech-class
   data), a style-conditioned student trained from scratch (teacher features),
   and an audio + attribute evaluation harness (≥70% attribute match, diversity
   ≥40 clusters/100, WER +≤1 pt gates). That is a 2–6 week build, not a single
   session.
4. **From-scratch TTS for new languages** is a separate teacher-distillation
   track: Mandarin via `Kokoro-82M-v1.1-zh` (Apache-2.0, 178-token Kokoro shape,
   100 Chinese voices) is the clean next run; Cantonese needs a teacher chain
   (Qwen3-TTS-Cantonese/CosyVoice3 + CC0 CV yue + Jyutping); Singlish needs a
   teacher fine-tuned on consented NSC data (the 710 h kiku shards are ASR data
   with unverified TTS consent). None is shipped yet.

**Licences.** Breeze TTS 2 reference samples: BreezeBlue Research and
Non-Commercial License (research only; not redistributed; no commercial rights).
OmniVoice: CC-BY-NC weights. Our controller code/weights: research prototype;
base English v1.3 is Apache-2.0; our Tamil/Malay/Hokkien checks have their own
terms (see `docs/LICENSING.md`). Do not use Breeze/OmniVoice outputs
commercially.
