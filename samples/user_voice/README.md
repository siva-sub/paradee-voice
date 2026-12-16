# User reference vs clone comparison (consented publication)

The project owner provided their own voice recording for testing and explicitly
asked for the reference and clone comparison to be published so others can see
how the models do. Only the two reference clips used for prompting and the
generated comparison clips are included; the full raw recording and unrelated
private artifacts remain private.

- `reference_7p45s.wav` — reference clip 1 (7.45 s)
- `reference_15p15s_concat.wav` — reference clip 2 (15.15 s, two clean segments)
- `our_7m_lcv_samewords.wav` — **our own fine-tuned 7m-LCV** (step 250) saying the
  exact reference words
- `official_18m_15p15s_samewords.wav` — official Pocket TTS 18m with the 15.15 s
  reference, same words (best private clone; external model)
- `official_7m_7p45s_samewords.wav`, `official_18m_7p45s_samewords.wav` — baselines
- `05_...`–`08_...` — reference followed by clone in one file
- `our_7m_lcv_step250.wav`, `official_18m_15p15s.wav`, `official_7m_7p45s.wav`,
  `official_18m_7p45s.wav`, `01_...`–`04_...` — held-out-sentence set
- `comparison.html` — side-by-side page with audio players (also in the HF Space
  gallery)

Metrics on the private voice (20 held-out sentences): our 7m-LCV ECAPA .277 /
normalized .406, WavLM .838, WER 5.14%, UTMOS22 4.187; official 18m + 15.15 s
reference ECAPA .366 / ≈.563, WavLM .945, WER 5.14%, UTMOS22 4.042; anchor .612.
All clones are partial, not identity-grade.

**Consent and terms:** reference recording of the project owner, published for
research comparison at their request. Do not impersonate or reuse this voice
(including for training third-party voice-cloning models). Samples/weights are
research preview, non-commercial (CC-BY-NC-4.0); code Apache-2.0. The full raw
recording is not published; removal on request.

Reports: `docs/PRIVATE_VOICE_TEST.md`, `docs/PHASE6_POCKET_TTS.md`,
`docs/PHASE7_OWN_FINETUNE.md`.
