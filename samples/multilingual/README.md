# Multilingual status — our compact models + references

- `own/`: our own models: English Paradee 8M base + our Pocket 7m-LCV fine-tune;
  Tamil Paradee MV4; Hokkien Paradee MV3; Malay Paradee compact (14 voices).
- `reference/`: external reference clips (OmniVoice, CC-BY-NC; not shipped, too
  big) for Mandarin/Cantonese/Hokkien/Tamil/Malay/Singlish/Manglish/design.
- `index.html`: players + per-language status + next from-scratch runs.

Target remains 8–12M params, ≤12 MB ONNX. OmniVoice (0.6B) and Breeze (3.5B) are
reference only; no OmniVoice LoRA was trained. See
`docs/MULTILINGUAL_TRAINING_PLAN.md`.
