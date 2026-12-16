# Compact design/direction v3 — clean echo/breakdown fix

v3 removes phase-vocoder time-stretch and all F0 resynthesis. Rate uses the base
TTS `speed`; voice design/direction uses voice choice + rate + energy + soft
whisper; text emphasis/question/exclamation use an energy envelope; base
intonation is preserved. UTMOS22 stays within ±0.18 of base on all 12 held-out
cases; ASR clean (SG "meh"→"ma"). No F0 contour changes.

- `design/`, `direction/`: `breeze_*`, `base_*`, `ours_*`.
- v2 (withdrawn, echo/breakdown) archived in `../compact_control_v2/`.
- Report: `docs/COMPACT_INTONATION_V3.md`; literature:
  `docs/LITERATURE_PROSODY_EDITING_ARTIFACTS.md`; ablation:
  `results/variant_probe/utmos.json`, `results/v3_probe/utmos.json`.
