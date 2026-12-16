# Compact cloning + direction — Pocket 7m-LCV and references

Target references are Breeze TTS 2 designed voices (external, research/non-commercial,
not people). Clones are our own Pocket 7m-LCV and official Pocket 7m/18m, not Breeze.

- `targets/`: `ref_*` target reference (Breeze design), `basev3_*` = 8M base-voice v3
  (wrong voice), `ours7m_s250_*`, `official7m_*`, `official18m_*` clones.
- `direction/`: Breeze direction refs `d_news_*`/`d_sg_*` (same target voice, six
  deliveries), plus our 7m-LCV and official 18m clones of each prompt on new text.
- `index.html`: identity tables, direction F0/rate/RMS, players and how-to-achieve.

Report: `docs/COMPACT_CLONING_AND_DIRECTION.md`; literature:
`docs/LITERATURE_COMPACT_CLONING_AND_DESIGN.md`. 64 MB fp32 (7m) — not ≤12 MB;
compact quantisation/ONNX and larger-data fine-tuning are future work.
