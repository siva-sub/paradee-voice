# Model weights and synthetic audio licence — CC-BY-NC-4.0

The model weights in `models/` (and in the Hugging Face repository
`sivasub987/paradee-voice`, including `continuous_spk/`, `continuous_pilot/` and
`encoder/`), the synthetic audio clips in `samples/`, and the derived
checkpoints are licensed under the **Creative Commons Attribution-NonCommercial
4.0 International License (CC BY-NC 4.0)**:
https://creativecommons.org/licenses/by-nc/4.0/legalcode

You may share and adapt these materials for non-commercial research and
evaluation, provided you give appropriate attribution, link to the licence, and
indicate changes. You may not use them for commercial purposes, and you may not
use them to clone or impersonate a person without their explicit consent.

Attribution: "Paradee Voice research preview (2026), derived from
Paradee-8M v1.3 (Sahil Mahendrakar, Apache-2.0) and Kokoro-82M synthetic teacher
outputs (hexgrad, Apache-2.0); ECAPA/VoxCeleb-based speaker-consistency training
and compact-encoder distillation were used in research."

This is the **research-only track** of the project. A commercial-clean release
would require rebuilding without ECAPA/VoxCeleb-derived training, with clean
prompts/data/teacher provenance and counsel review (see `docs/LICENSING.md`).

Code in this repository (unless noted) is Apache-2.0; see `LICENSE`.
