# Compact intonation / voice design / text emphasis — v2

8M Paradee English base + 0.54M controller v2 trained from scratch = 8.43M
params / ~10.6 MB. Open `index.html` for Breeze reference vs base vs v2 on 12
held-out expressive texts (questions, exclamations, emphasis markers).

- `design/` and `direction/`: `breeze_*` (external reference), `base_*` (neutral
  8M), `ours_*` (v2 calibrated + emphasis/intontation frontend).
- New: utterance-level F0 range/final-contour targets + text features in the
  controller; WORLD F0-contour editing; `*word*`/`**word**`/`[em]`/ALL-CAPS
  emphasis; question rises, exclamation boosts, comma continuation; content-word
  modulation.
- Controller: `models/voice_control_v2/`; code: `scripts/prosody_*.py`; raw
  metrics: `models/voice_control_v2/metrics.json`; eval: `results/prosody_v2_eval.json`.

Still a compact controller over the 8M base (4 English voices), not a retrained
expressive TTS and not Breeze-level free-form design; demos are calibrated; see
`docs/COMPACT_VOICE_CONTROL.md` and `docs/MULTILINGUAL_TRAINING_PLAN.md`.
