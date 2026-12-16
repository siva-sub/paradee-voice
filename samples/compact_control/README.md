# Compact voice direction & design prototype

8M Paradee English base (8.46 MB) + 0.54M from-scratch controller (2.1 MB) =
8.43M params / 10.56 MB. Open `index.html` for the A/B page.

- `design/` — 11 held-out descriptions: `breeze_*` reference, `base_*` neutral
  base, `ours_*` compact design.
- `direction/` — held-out + demo: `base_*` neutral, `ours_*` directed, `breeze_*`
  reference where available.
- `reference/` — Breeze held-out design references.
- Controller: `models/voice_control/`; training/eval: `scripts/control_*.py`;
  raw metrics: `models/voice_control/metrics.json`.

**What it is:** prosody/catalogue control over our 8M base (voice selection among
4 English voices, pitch/pace/energy/whisper). **What it is not:** a Breeze-level
free-form voice-design TTS, nor new timbres, nor a Chinese/Cantonese/Singlish
base. Breeze TTS 2 is reference only (research/NC; not shipped). See
`docs/COMPACT_VOICE_CONTROL.md` for metrics, limits, and the P1 design-encoder /
from-scratch language plan.
