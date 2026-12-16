# Licensing and IP Draft — Paradee Voice

**Status:** DRAFT for legal review, 2026-12-15 · **Owner:** data-eval (task-4) · **Companion:** [research review](research/DATASETS_TEACHERS_EVAL_LICENSING.md), evidence ledger [`vendor/research/data/sources.md`](../vendor/research/data/sources.md), catalogues in [`vendor/research/data/`](../vendor/research/data/).
**Scope:** upstream Paradee/Kokoro, this project's code/weights/data, datasets, teacher models, evaluation tools, and redistribution/derivative obligations. **[V]** verified on the primary page; **[S]** secondary/paper; **[U]** uncertain or needs counsel. **This is not legal advice.** Counsel must confirm every item marked [U] before any commercial release.

---

## 1. Posture: two tracks, strict containment

Paradee Voice will be developed and released on **two licence tracks**:

| Track | Purpose | Allowed inputs | Output licence |
|---|---|---|---|
| **Commercial-clean** | Public release, intended commercial deployment | Only assets cleared for commercial use and commercial distillation (permissive / Apache / MIT / CC-BY / CC0 / consented data; no NC teachers or NC-tainted outputs) | Code Apache-2.0; weights Apache-2.0; synthetic corpora CC-BY-4.0 (attribution) |
| **Research-only** | Research previews, NC comparison, Hokkien/Tamil experiments where clean rights do not yet exist | NC/research data and teachers (Breeze TTS 2, OmniVoice, F5, IndexTTS-2, MERaLiON Hokkien, EARS/Expresso/Emilia etc.) | Code Apache-2.0; weights CC-BY-NC-4.0 (or a research licence); corpora CC-BY-NC-4.0; explicit "research only" labelling |

**Containment rules.** (i) Separate namespaces/manifests for each track; a record carries `track`; commercial training jobs refuse any `research_only` or `eval_only` asset (see `provenance_ledger_schema.json`). (ii) No fine-tuning a commercial checkpoint on NC outputs, and no merging NC weights into a commercial checkpoint. (iii) No research-only teacher's *outputs*, *derivatives*, or *judge labels* enter commercial data. (iv) Every release states its track, teacher/data list, consent basis and restrictions. (v) A capability that only works with NC teachers (e.g., top-tier inline events or Hokkien) ships as research-only until clean rights exist.

---

## 2. Upstream: Paradee and Kokoro

### 2.1 Paradee

- **Code and released weights: Apache-2.0** (`paradee_voice/vendor/paradee/LICENSE`; `pyproject.toml`; HF `sahilmahendrakar/Paradee-8M-v1.3`). We may fork, modify, redistribute and commercialise, retaining copyright/Licence/NOTICE notices, marking modified files, and preserving attribution (Apache-2.0 §4).
- **Training code** (`training/`) is in the same Apache-2.0 repository; it depends on `kokoro`, PyTorch, ONNX Runtime, `openai-whisper`, `jiwer`, `datasets`, etc., each under its own licence.
- **Paper** (arXiv:2610.06817) is citable; the paper's text/figures are not automatically Apache-licensed — cite, do not copy figures.
- **G2P:** default English path uses `misaki` (Apache-2.0 [V]); `eSpeak NG` is optional (`paradee[espeak]`) and **GPL-3.0**. Our product must not bundle eSpeak or `phonemizer` (GPL-3.0) in the commercial track; use misaki or a learned/permissive G2P. The Tamil/Hokkien recipes must use our learned G2P, not eSpeak.
- **Prompt corpus:** upstream Paradee trained on **WikiText-103**, whose licence is CC BY-SA 3.0 + GFDL [V]. If we reuse it, the synthetic corpus/derived text may attract share-alike; for the clean track use public-domain/CC0/own prompts (see §4). A small WikiText comparability slice is acceptable only for internal evaluation or if counsel accepts SA compliance for the derived corpus.
- **Voicepacks:** upstream 1.3 ships 8 Kokoro voices (Apache-2.0 weights). Apache grants copyright/patent rights in the weights, **not** personality/likeness/trademark rights in the voice identities (§2.2).

### 2.2 Kokoro-82M (teacher and ancestor)

- **Weights/code Apache-2.0** [V]. **Training data:** "permissive/non-copyrighted audio data and IPA phoneme labels": public-domain audio, Apache/MIT audio, and **synthetic audio from closed TTS models**; explicitly **no** synthetic audio from open TTS models or custom voice clones. CC BY attributions: Koniwa `tnc` (CC BY 3.0), SIWIS (CC BY 4.0). ~1,000 A100-hours. 54 voices / 8 languages; **28 English voices** with grades A–F+ (VOICES.md) [V].
- **What this means for us.** Kokoro outputs may be used as teacher targets under Apache-2.0; no output-use clause or NC restriction was found [V]. **But:** (a) per-voice provenance is undisclosed — voices may derive from closed-TTS synthetic personas or public-domain audio, so *releasing clones of named Kokoro voices is an R&D activity* until voice-likeness review; (b) many voices have only minutes-to-hours of training data (grades D/F+), so teacher quality varies and some outputs may be unstable; (c) Kokoro's data is undisclosed, so overlap with LibriTTS/VCTK evaluation speakers cannot be excluded — probe before claiming external validity; (d) do not imply Kokoro/hexgrad endorsement or use "Kokoro" as our product name.
- **Kokoro-82M-Tamil** (Apache-2.0; fine-tuned on Rasa CC BY 4.0; eSpeak GPL only for G2P) [V]: suitable teacher for the clean Tamil track, with Rasa attribution and eSpeak removed from product.
- **Obligations:** Apache-2.0 NOTICE/licence text for Kokoro and Paradee; misaki Apache-2.0; keep a `THIRD_PARTY_NOTICES.md` with weights/code licences and training-data attributions. Voice names used in demos should be labelled "Kokoro voice identity, synthetic speech".

---

## 3. Our project's code, weights and data (proposed)

| Artefact | Proposed licence | Conditions |
|---|---|---|
| Code (training, eval, export, G2P, runtime glue) | **Apache-2.0** | NOTICE, third-party notices, DCO/CLA if contributors; no GPL/LGPL code linked into the shipped binary (LGPL libs may be separate, dynamically linked, replaceable — counsel to confirm) |
| Commercial-clean weights | **Apache-2.0** | Only clean-track data/teachers; model card lists datasets, teachers, consent basis, evaluation, limitations, prohibited uses; includes Apache/NOTICE |
| Research-only weights | **CC-BY-NC-4.0** (or a research licence) | Explicit "research only, non-commercial"; NC teacher/data attribution; no commercial field-of-use grant |
| Synthetic corpora (clean) | **CC-BY-4.0** (compilation + metadata; audio generated) | Attribute source datasets/teachers; no raw gated dataset redistribution; prompts are PD/CC0/own or cleared; consent/voice notes |
| Synthetic corpora (research) | **CC-BY-NC-4.0** | NC teacher/data attribution; not for commercial use |
| Demo audio / voice presets | Same track as the model | Only consented real voices or synthetic personas; no impersonation; disclosure; attribution |
| Evaluation scripts and reports | Apache-2.0 for our code; reports CC-BY-4.0 | Do not redistribute Breeze benchmark prompts/reference audio or other unlicensed benchmark material; report our own prompts |
| Model card / datasheet | CC-BY-4.0 | Track, sources, consent, teachers, eval, limitations, contact |

**Output copyright.** We do not claim copyright over raw teacher-generated audio beyond what the teacher's licence allows; the synthetic corpus compilation (manifests, prompts, metadata, filtering) can be licensed as above. Do not release a commercial corpus containing NC-teacher outputs or benchmark prompts under CC-BY.

**Voice prompts and consent.** Demo/reference voices must be (i) consented real speakers with written permission for AI synthesis and commercial use (Rasa-style), (ii) synthetic personas generated by a clean teacher (no real-person likeness), or (iii) licensed voice-bank assets. Record consent basis per voice; offer withdrawal/takedown.

---

### 3e. Project owner's own voice comparison (published with consent, 2026-12-16)

- Reference clips (7.45 s, 15.15 s) and clone comparison in `samples/user_voice/`
  are the project owner's own consented recording, published at their explicit
  request for research comparison. **Not** for impersonation or for training
  third-party voice-cloning models; research preview, non-commercial
  (CC-BY-NC-4.0 samples); removal on request. The full raw recording is not
  published. Record consent in the project's provenance ledger; no third-party
  voice or real-reader clone is included.

### 3f. Breeze TTS 2 / OmniVoice reference samples (not shipped)

- `samples/breeze_tts/` and Breeze reference clips under `samples/compact_control/`
  are Breeze TTS 2 outputs under the **BreezeBlue Research and Non-Commercial
  License**: research only, no commercial rights, weights not redistributed.
- `samples/multilingual/reference/` are OmniVoice outputs (weights CC-BY-NC;
  code Apache-2.0; Higgs tokenizer terms): reference only, not shipped.
- The compact controller (`models/voice_control/`) is a research prototype
  trained from measurements of Breeze reference outputs (not Breeze weights);
  do not represent Breeze/OmniVoice samples as our trained model or as
  commercially usable. Tiny-TTS (Scicom) was not used (no licence/code/package).

## 4. Datasets

- **RPGForgeAI/librivox-character-voices** (Phase-5): 3,713 clips / 18.8 h;
  3,300 LibriVox drama clips **CC0 1.0** (public domain recordings; metadata
  released CC0) and 413 LibriTTS-R/VCTK clips **CC BY 4.0** (attribute LibriTTS-R
  and VCTK). Dataset card: do not impersonate the readers. We used only the CC0
  subset for Phase-5 and publish no raw clips/real-reader clones. Treat the
  CC0 subset as clean-track-eligible *for character/reference use* subject to
  the no-impersonation condition and counsel review; CC-BY clips require
  attribution. See [PHASE5_LCV.md](PHASE5_LCV.md).: status, obligations, exclusions

**Commercial-clean / conditional:**

| Asset | Licence | Obligations and caveats | Status |
|---|---|---|---|
| **Rasa (Tamil)** | CC BY 4.0 | Attribute AI4Bharat/IITM; ethics approval; written consent from voice artists for research, commercial release and AI voice synthesis [V]; do not identify artists by name beyond the dataset's public description; cite arXiv:2407.14056; raw audio is gated — redistribute derivatives, not raw data, unless the gated terms allow | **clean; gold standard** |
| **LibriTTS / LibriTTS-R** | CC BY 4.0 | Attribute Zen et al. 2019 / Koizumi et al. 2023; LibriVox public-domain readers; **no explicit cloning consent**; do not imply speaker endorsement; check LibriVox/PD provenance | clean for training; cloning release needs counsel + disclosure |
| **VCTK 0.92** | CC BY 4.0 | Attribute Yamagishi et al. 2019; built for voice-cloning research; commercial cloning consent not explicit | clean for training/eval; caveat |
| **Hi-Fi TTS, MLS** | CC BY 4.0 | Attribute Bakhturina et al. 2021 / Pratap et al. 2020; LibriVox; no cloning consent | clean for training; caveat |
| **Common Voice** | CC0 1.0 | No attribution required; **MDC rules: no speaker identification, no re-hosting/re-sharing**; intended ASR/CALL/heritage; 19+ or guardian; do not clone identifiable individuals [V] | conditional: legal opinion on TTS/cloning use; never redistribute raw data |
| **Emilia-YODAS** | CC BY 4.0 | Attribute; source is YouTube/podcasts; speaker consent for cloning undocumented; metadata CC BY 4.0; gated ToA may restrict redistribution [S] | scale-up only after provenance review |
| **CREMA-D** | ODbL 1.0 + DbCL 1.0 | Attribution; share-alike on derivative databases; whether weights/outputs trigger SA is unresolved; actors' consent for commercial cloning unclear [V] | conditional; legal review |
| **JVS** | CC BY-SA 4.0 | Share-alike on adapted material — ambiguity for models/outputs; professional speakers, consent terms unverified [S] | conditional; legal review |
| **VocalSound** | CC BY-SA 4.0 | Auxiliary event detector; SA ambiguity; crowdsourced subjects [V] | conditional (research/eval first) |
| **IndicVoices** | CC BY 4.0 | Attribute; gated; consent terms to be checked before cloning [S] | clean for encoder/diversity; verify consent |

**Research-only / eval-only / excluded (must not enter commercial track):**

- **EARS** (CC BY-NC 4.0; academic actors only), **Expresso** (CC BY-NC 4.0), **Emilia** (CC BY-NC 4.0), **RAVDESS** (CC BY-NC-SA 4.0; commercial licence purchasable), **ESD** (research licence), **MEAD** (non-commercial research), **TESS** (CC BY-NC 4.0), **SAVEE** (research registration), **IEMOCAP** (research EULA; not redistributable), **MSP-Podcast** (academic FDP; commercial licence via UT Dallas), **ASVP-ESD** (CC BY 4.0 tag but scraped movies/TV/YouTube; provenance risk), **ParaSpeechCaps** (CC BY-NC-SA 4.0), **TAT/TAT-Vol1/TAT-TTS** (non-commercial academic; no transfer), **twmht Hokkien corpus** (gated; no licence), **VoxCeleb1/2** (research only; YouTube; official download withdrawn), **CN-Celeb** (research only; no commercial), **IndicTTS** (HF tag cc-by-4.0 but restrictive IITM licence), **Breeze benchmark datasets** (no licence; reference voices proprietary synthetic).
- **Rasa/AI4Bharat, LibriTTS etc. raw audio:** do not redistribute gated or third-party raw audio; release manifests, prompts, synthetic outputs and model weights under the stated licences.
- **Personal data:** voices are personal data and may be biometric data under GDPR/India DPDP/Singapore PDPA. Maintain consent/notice records, a lawful basis for processing, deletion/withdrawal handling, and no speaker-identification attempts on Common Voice or other anonymous datasets.

---

## 5. Teachers: code, weights and outputs

Project rule: **only a teacher whose code, weights and output/derivative terms all permit commercial training may feed the commercial track.** Output terms are assessed separately from weights.

**Verified clauses and risks:**

- **Breeze TTS 2** — code Apache-2.0; weights under the **BreezeBlue Research and Non-Commercial Licence**: no commercial rights; "model weights, derivative models, and self-hosted outputs are for research and non-commercial use only"; the licence also forbids using materials/outputs to train, distil or improve non-BreezeBlue speech/audio/language models except non-commercial derivatives [V]. **Research-only; never a commercial teacher.** Its benchmarks (Voice Direction/Voice Design) are unlicensed and use proprietary synthetic reference voices — eval-only, no training, no redistribution.
- **OmniVoice** — code Apache-2.0; **weights CC-BY-NC**, explicitly "due to constraints from its training data (e.g., Emilia)" [V]. **Research-only**; outputs/derivatives NC.
- **MERaLiON-OmniVoice-Hokkien-TTS** — custom MERaLiON-3 Public Licence (MIT-like terms + acknowledgment; lists MIT/Whisper/Gemma/Apache components), **but built on OmniVoice (CC-BY-NC) and a Higgs tokenizer/decoder (Boson terms)** [V]. A licence cannot cure upstream NC terms; treat Hokkien distillations as research-only until resolved.
- **IndexTTS-2** — bilibili Model Use Licence: "You may not Use the bilibili indextts2 or any Derivative Work to improve any AI model, except for the bilibili indextts2 itself, its Derivative Works, or non-commercial AI models"; Derivative Works include models trained on outputs [V]. Free generally, but a separate licence is reported for >100M MAU or >RMB 1B revenue [S]. **Forbidden for commercial distillation.**
- **F5-TTS** — code MIT; weights CC-BY-NC 4.0 (Emilia) [V]. **Research-only.**
- **Spark-TTS / Fish Speech** — weights CC-BY-NC-SA 4.0 [V]. Fish reports a commercial licence above a revenue threshold [S]; until confirmed, **research-only**.
- **StyleTTS2** — code MIT; no explicit weight licence file; README imposes a disclosure/consent rule for pre-trained models (inform listeners speech is synthetic unless the voice speaker granted permission) and notes a GPL dependency in reference inference [V]. Conditional; GPL phonemizer must not ship.
- **Kokoro / Kokoro-Tamil** — Apache-2.0; voice provenance undisclosed; named-voice clones R&D only; Tamil uses Rasa (CC BY 4.0) and eSpeak (GPL) for G2P only [V]. **Clean** with attribution and G2P replacement.
- **Parler-TTS** — code/weights Apache-2.0; synthetic attribute captions; voice design only, no zero-shot cloning [S]. **Clean by licence**; useful for E5 prompt/attribute taxonomy.
- **Qwen3-TTS** — code/weights Apache-2.0 [V]; training data and voice-cloning consent policy are not fully documented; outputs Apache-2.0. **Clean by licence, diligence required**; clone only permitted voices.
- **Maya 2 Native** — code/weights Apache-2.0; upstream Mimi CC-BY-4.0, ECAPA Apache-2.0, Qwen3-1.7B Apache-2.0; training data "licensed and synthetic", composition undisclosed; 20 built-in voices are synthetic personas; no watermark; card asks users to clone only permitted voices [V]. **Clean by licence, diligence required**; preserve Mimi attribution; do not present personas as real people.
- **CosyVoice3** — Apache-2.0 code/weights; provenance of in-the-wild training data not fully disclosed [V]. **Clean by licence, diligence required.**
- **Chatterbox** — MIT; PerTh watermark; provenance not detailed [V]. **Clean by licence, diligence required**; watermark may propagate into outputs.
- **Orpheus 3B** — Apache-2.0 declared by Canopy Labs; built on **Llama-3.2-3B-Instruct**, so the Llama 3.2 Community Licence, Acceptable Use Policy and "Built with Llama" attribution apply; gated [V]. **Conditional** — counsel to confirm the Apache grant and Llama obligations before using its 8 inline tags for commercial training.
- **VoxCPM/VoxCPM2 / KittenTTS / VibeVoice** — Apache-2.0 / Apache-2.0 / MIT respectively [V]; data provenance undisclosed — diligence required.
- **Pocket TTS** — code MIT (`kyutai-labs/pocket-tts`); weights CC-BY-4.0; cloning checkpoint gated [V]; verify per-voice licences.
- **Higgs Audio V2** — Boson terms; treat as research-only pending review.
- **MERaLiON-3-3B-ASR, Qwen3-ASR** — evaluation judges only; MERaLiON includes Gemma/Whisper terms; do not ship.

**Operational rules.** Record teacher id/revision/licence/output terms per utterance. NC teachers → research namespace only. For Apache/MIT teachers with undisclosed data (Qwen3-TTS, Maya 2, CosyVoice3, Chatterbox, VoxCPM), obtain written warranties/indemnities where possible and do not release commercial weights until counsel signs off. Never use a teacher's built-in voices in a way that implies endorsement or real-person identity.

---

## 6. Evaluation tools and third-party components

- **Speaker/SER encoders:** speechbrain ECAPA (Apache-2.0; VoxCeleb1+2), WeSpeaker/pyannote wrapper (Apache/CC-BY-4.0; VoxCeleb), WavLM SV (code MIT; **model weights CC BY-SA 3.0**; VoxCeleb1 fine-tune), WavLM-Large ECAPA used by Breeze/Seed-TTS (WavLM weights CC BY-SA 3.0; checkpoint provenance unclear), TitaNet-Large (CC-BY-4.0; VoxCeleb/SRE/Fisher/Switchboard/LibriSpeech), ReDimNet (MIT; VoxCeleb/CN-Celeb), 3D-Speaker CAMPPlus (Apache code; VoxCeleb/CN-Celeb/3D-Speaker), pyannote/embedding (MIT, gated; VoxCeleb), emotion2vec+ (custom/FunASR; undisclosed data), audeering MSP-dim (CC-BY-NC-SA 4.0; MSP-Podcast), superb ER (Apache card; IEMOCAP). **All are evaluation-only and must not ship**; the shipping reference encoder is trained on permissive/consented data. Any commercial use of an eval model itself needs separate review.
- **Metrics:** UTMOS22/SpeechMOS (MIT), UTMOSv2 (MIT), DNSMOS P.835 (CC-BY-4.0), NISQA (MIT), SQUIM (BSD-2, torchaudio), Audiobox Aesthetics (CC-BY-4.0), LAION-CLAP (Apache-2.0), MS-CLAP (MS-PL). TTSDS2 code has no detected licence — method only. Breeze benchmark code/data: **unlicensed** — run internally, do not redistribute, do not train on prompts or reference audio.
- **ASR:** Whisper (MIT/Apache-2.0), Parakeet (CC-BY-4.0), IndicConformer (MIT, gated), Qwen3-ASR (Apache-2.0), MERaLiON-3-3B-ASR (custom incl. Gemma/Whisper terms — eval-only), wav2vec2 (Apache-2.0).
- **Libraries:** PyTorch BSD-3; ONNX Runtime MIT; NumPy BSD; librosa ISC; soundfile BSD; jiwer Apache-2.0; misaki Apache-2.0; spaCy MIT; `num2words` **LGPL** [V] (weak copyleft; separate/dynamic use or replace with own normaliser); `phonemizer` and `espeakng-loader` **GPL-3.0** [V] (no commercial bundling); Praat/`parselmouth` **GPL-3.0** [V] (evaluation only); check `pyworld`, `kokoro.js` and any WASM runtime licences before shipping.

---

## 7. Redistribution and derivative rules

**May publish:** our Apache-2.0 code; clean-track Apache-2.0 weights; research-track CC-BY-NC weights; clean synthetic corpora CC-BY-4.0 (with source/teacher attribution); our own prompts and evaluation scripts; demo audio under the track's terms; model card/NOTICE/datasheet.

**Must not publish:** raw gated/third-party data (Rasa, Common Voice, Emilia, TAT, twmht, MSP-Podcast, VoxCeleb, CN-Celeb, Breeze benchmarks); Breeze benchmark prompts/reference audio; NC-teacher outputs or NC-derived weights under Apache/CC-BY; VoxCeleb/CN-Celeb/IEMOCAP/MSP-Podcast-trained encoder weights; anything implying real-speaker endorsement; clones of real speakers without consent.

**Derivatives:** a student trained on teacher outputs is a derivative for most custom licences we reviewed (IndexTTS-2 says so explicitly; F5/OmniVoice outputs are NC); for Apache-2.0 teachers, outputs have no NC clause, but the teacher's upstream data provenance remains a diligence risk. Keep per-utterance provenance so any derivative can be traced and withdrawn.

**Take-down/withdrawal:** maintain contact and process for speaker/dataset complaints; withdraw affected weights/corpora and record the decision.

---

## 8. Consent, safety and responsible release

- Clone only voices for which we hold explicit permission (or that are synthetic personas); Rasa is the only dataset with explicit commercial + AI-synthesis consent. Do not clone children; do not clone public figures for impersonation; no fraud, harassment, disinformation or voice-authentication bypass.
- Disclose synthetic speech to listeners where required (StyleTTS2-style rule; Maya 2 guidance); evaluate watermarking (e.g., PerTh available in Chatterbox) or metadata/provenance (C2PA) as a release gate; Maya 2 does not add a watermark.
- Common Voice: never attempt speaker identification; do not re-host. EARS: no commercial use. VoxCeleb/CN-Celeb: research-only, no re-identification.
- Publish an Acceptable Use Policy and abuse-reporting channel; keep an incident log; remove NC contamination immediately if discovered.

---

## 9. Verified vs uncertain — legal review register

**Verified (primary sources read):** WavLM code MIT/model weights CC BY-SA 3.0 (UniSpeech LICENSE); Pocket TTS code MIT/weights CC-BY-4.0; Paradee/Kokoro code/weights Apache-2.0; Kokoro data statement and CC BY attributions; Kokoro 28 English voices and grades; Kokoro-Tamil Apache-2.0/Rasa/eSpeak; Rasa CC BY 4.0 + written consent incl. commercial + AI voice synthesis; LibriTTS/-R, VCTK, Hi-Fi, MLS, FLEURS CC BY 4.0; Common Voice CC0 + MDC restrictions/intended use; EARS/Expresso/Emilia/RAVDESS/TESS NC; ESD/MEAD/IEMOCAP/TAT/twmht research-only; CREMA-D ODbL+DbCL; MSP-Podcast academic FDP/commercial via UT Dallas; JVS/VocalSound CC BY-SA; ASVP-ESD CC BY 4.0 (scraped); IndicTTS restrictive; F5 CC-BY-NC; Spark/Fish NC-SA; OmniVoice code Apache/weights CC-BY-NC; Breeze TTS 2 NC weights/outputs; IndexTTS-2 clause; MERaLiON licence composition; Orpheus Apache-2.0 metadata + gating; StyleTTS2 disclosure rule; speaker encoder/SER training-data provenance (VoxCeleb/CN-Celeb/IEMOCAP/MSP); eSpeak/phonemizer/Praat GPL and num2words LGPL; Breeze benchmarks unlicensed; WikiText CC BY-SA 3.0.

**Uncertain / counsel action:**
1. Is TTS training/cloning within Common Voice's intended use? What do MDC no-ID/no-rehost terms imply for derived models?
2. May we release commercial zero-shot clones trained on LibriTTS/-R, VCTK, Hi-Fi, MLS (public-domain/CC-BY audio without explicit cloning consent)? What disclosure/consent is needed?
3. Emilia-YODAS: source rights and speaker consent for TTS/cloning on YouTube/podcast audio.
4. JVS, CREMA-D, VocalSound share-alike reach to model weights and synthetic outputs.
5. Orpheus/Llama 3.2: effectiveness of Canopy Labs' Apache grant; AUP/attribution obligations for synthetic data and distillation.
6. Qwen3-TTS, Maya 2, CosyVoice3, Chatterbox, VoxCPM: undisclosed training-data provenance; warranties/indemnities; voice-persona provenance.
7. Kokoro voice-pilot clones: what may be released from Phase-1a and under what labelling?
8. Breeze benchmark internal-evaluation terms (unlicensed) and whether judge prompts may be adapted.
9. MERaLiON Hokkien: NC base + Higgs terms vs MERaLiON public licence; commercial Hokkien viability.
10. GDPR/DPDP/PDPA treatment of voice data, consent records and deletion rights; watermarking requirements in target markets.

---

## 10. Pre-release checklist

- [ ] Track chosen; provenance ledger validated; no NC/eval-only asset in a commercial job.
- [ ] Teacher list, revisions, licences and output terms recorded; clean-track teachers all cleared by counsel.
- [ ] Dataset attributions and licence texts in `THIRD_PARTY_NOTICES.md` and model card; Rasa/LibriTTS/VCTK/etc. credited.
- [ ] Consent/voice-provenance record for every demo/reference voice; synthetic-persona disclosure; no impersonation.
- [ ] G2P/runtime licence audit: no eSpeak, phonemizer, Praat/parselmouth, or other GPL in shipped binaries; LGPL reviewed; ONNX Runtime/misaki/PyTorch notices included.
- [ ] Evaluation report with CIs, human study, and anchors; Breeze benchmark outputs not redistributed.
- [ ] NC containment test: weights/corpus scan for research-only namespaces; incident/withdrawal process live.
- [ ] Model card: track, intended use, prohibited uses, limitations, data/teacher summary, consent statement, contact.
- [ ] Safety: no child/public-figure cloning, disclosure/watermark decision, abuse reporting, AUP published.
- [ ] Counsel sign-off on every §9 uncertain item applicable to the release.
