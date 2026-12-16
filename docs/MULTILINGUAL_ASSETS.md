# Multilingual TTS asset inventory

**Date:** 2026-12-16 · **Scope:** prior Paradee TTS assets for a unified multilingual demo/training plan. Read-only audit; paths relative to `/home/siva/tamil tts/` (`paradee_voice/` = workspace; `out/`, `release_hk/`, `malay_mv/` = prior projects). Abbreviations: CER/WER, RT, NC, G2P, CKPT, MV.

## Top findings

- **Four Paradee-8M-family releases exist**, all 24 kHz and ~8.5 MB int8 ONNX: English v1.3 (also Hindi/French/Spanish), Tamil MV4, Hokkien MV3 and Malay compact. Tamil MV4, Hokkien MV3 and Malay compact are shared-weight multi-voice students; Malay merged (78 MB) is an exact weight merge. CPU speed 12–30× RT.
- **Two licence tracks.** Clean: Paradee v1.3 (Apache-2.0), Malay compact/merged (CC BY 4.0), Tamil (Apache-2.0 *after* replacing the eSpeak GPL front end and clearing Maya-voice diligence). Research-only: Hokkien (OmniVoice/MERaLiON NC), English continuous (ECAPA/VoxCeleb-derived), Pocket TTS derivatives.
- **No Chinese, Cantonese, Singlish or Manglish TTS checkpoints/G2P/runs exist** in our workspaces or TTS volumes. Mandarin has two cached Apache-2.0 teachers (Qwen3-TTS-0.6B, Kokoro-82M-v1.1-zh) and a 1.6 GB ONNX conversion on our HF; Cantonese has OmniVoice (`yue`, NC); Singlish has 710 h of ASR data on HF; Manglish nothing.
- **Not integrated:** four entrypoints, input schemas and naming conventions (`out/paradee_tamil_mv4180` ↔ HF `paradee_tamil_mv4`; Tamil v1/MV2 use merged `ɭ→l, ʉ→u`, MV4 distinct gap tokens); no registry, unified G2P or cross-language eval.
- **No human MOS/native listening anywhere**, and judges/sets differ, so cross-language CERs are not comparable.

## 1. Deployed Paradee-format models

| Language / release | Model files (HF / GitHub) | int8 / fp32 | Voices | Metrics (judge) | Licence / track | Samples | G2P + entrypoint |
|---|---|---|---|---|---|---|---|
| English + hi/fr/es — upstream v1.3 | `paradee_voice/assets/paradee_v13/onnx/paradee_int8.onnx`; upstream `sahilmahendrakar/Paradee-8M-v1.3` | 8.46 / 34.78 MB | 8: 4 en (`af_heart`,`bf_isabella`,`am_puck`,`bm_fable`), 2 hi (`hf_alpha`,`hm_omega`), `ff_siwis` (fr), `em_alex` (es) | en 4-voice audit (800 clips): UTMOS22 4.254, UTMOSv2 3.353, WER 2.66%, CER 0.93%; upstream hi WER 21.7/21.6%, fr 6.8%, es 5.0% | Apache-2.0; Kokoro voice-likeness caveat | `paradee_voice/samples/phase1/baseline_af_heart_held000.wav`; upstream samples | `ParadeeVoice(backend="baseline")`; misaki en + learned G2P hi/fr/es (no eSpeak) |
| English — continuous Phase-2 | `paradee_voice/models/continuous_spk/synthesis_int8.onnx` + `models/encoder/encoder_int8.onnx`; HF `sivasub987/paradee-voice` | 8.80+0.59 / 35.99+2.31 MB | baseline 4 en; 290-d reference features for cloned voices | LCV 60 readers: UTMOS22 4.335, WER 1.38%, ECAPA .095 (norm .015, ≈chance); synthetic ECAPA .495; real probe .199 — not a real cloner | weights CC-BY-NC-4.0; code Apache-2.0 | `paradee_voice/samples/phase1/`, `samples/phase2/` | `ParadeeVoice(backend="continuous", model_dir=...)`; same G2P; 9.39 MB total |
| Tamil — v1 / MV2 (superseded) | `out/paradee_tamil_v1/paradee_int8.onnx`, `out/paradee_tamil_mv/paradee_int8.onnx`; HF `sivasub987/paradee-tamil-tts` | 8.49 / 34.81 MB | v1: `ta_female`; MV2: 0 `ta_female`, 1 `ta_male` | 100 FLEURS (v1 only): CER 6.37% IndicConformer / 5.81% Whisper; MV2 unbenchmarked | Apache-2.0; Rasa CC BY 4.0; eSpeak GPL front end | `out/paradee_tamil_mv/held_*.wav`; `samples/demo/`, `samples/voices/` | `tamil_to_ipa` in `scripts/09_gen_teacher_kokoro_tamil.py` (eSpeak; merged aliases) + HF-card ORT snippet; chunk <~400 phonemes; eval `scripts/04/08/12` |
| Tamil — MV4 (current) | `out/paradee_tamil_mv4180/paradee_int8.onnx`; HF `paradee_tamil_mv4_int8.onnx`, `pytorch/*_mv4.pt` | 8.49 / 34.81 MB | 0 `ta_female`, 1 `ta_male`, 2 `maya_kayal`, 3 `maya_siddhant` | No CER yet; teacher minimal-pair gate 10/12; F0 292/181/242/214 Hz | Apache-2.0 (+ Maya 2 Native Apache-2.0 / Mimi CC-BY-4.0; eSpeak GPL front end) | `out/paradee_tamil_mv4180/held_*.wav`; `samples/demo/` | corrected IPA `ɭ=26`, `ʉ=27` (`scripts/09 ... --corrected-g2p`) |
| Hokkien — single / MV3 | `release_hk/paradee_hk_single_int8.onnx`, `paradee_hk_mv3_int8.onnx`; HF `sivasub987/paradee-hokkien-tts`; GH `siva-sub/paradee-hokkien-tts` | 8.49 / 34.81 MB each | single: `hk_ref`; MV3: 0 `hk_ref`, 1 `hk_design_f`, 2 `hk_design_m` | MERaLiON-3-3B-ASR: single 0.3727 eval-25 / 0.1997 held-100 / 0.2343 overall; MV3 0.2220 / 0.2402 / 0.2828; OmniVoice teacher 0.2174 | weights CC-BY-NC-4.0; code Apache-2.0; lexicon CC BY-SA 4.0 | `release_hk/samples/`, `mv3_samples/` | `release_hk/inference.py`; `hokkien_g2p.py` + MoE Minnan lexicon; Hanzi in; 178+13 vocab (`config_hokkien.json`); no eSpeak |
| Malay — merged exact 14-voice | `malay_mv/model/paradee_malay_mv.onnx`; HF `sivasub987/paradee-malay-mv`; GH `siva-sub/paradee-malay-mv` | 78.27 MB int8 (no fp32) | 14 (Kucing 8 + Kecil 6); + `f0_scale`, `energy` tone presets | Whisper ms: CER 5.88% vs 5.94% source (8 sentences; 111/112 transcripts identical); 8/14 bit-exact, rest ≤0.003; ~12–14× RT | weights CC BY 4.0 (conservative; Kucing Apache-2.0 / Kecil CC-BY-4.0); code Apache-2.0; Sean own-voice, no impersonation | `malay_mv/samples/index.html`, `samples/compare/` | `malay_mv/inference.py`; Suarify G2P (`g2p/ms_g2p.py`, `ms_norm.py`; 178 vocab); ≤400 phonemes, 0.12 s pause |
| Malay — compact (default) | `malay_mv/compact/paradee_int8.onnx`; HF same | 8.49 / 34.81 MB | 14, same names/order; inputs `input_ids`,`speed`,`voice` only | 24 texts×14 voices: median CER 2.08% vs 5.66% parent; mean 4.97%; UTMOS 2.318 vs 2.241; 14/14 voice ID; ~27× RT | weights CC BY 4.0 recommended; code Apache-2.0; G2P Apache-2.0 + CC BY-SA lexicon | `malay_mv/samples/compact/` (43); `compact/compare/index.html` | `inference.py --model-dir compact`; same G2P; `voices.json`; no tone inputs |

**English cloning.** Official Kyutai Pocket TTS 2m/7m/larger-baseline (45/64/107 MB; English only) clones real speakers: LCV ECAPA .349/.459/.487, WER 7.36/5.75/6.32%, UTMOS 3.60/4.18/4.20; MIT code, gated CC-BY-4.0 weights (not redistributed). Our 7m-LCV fine-tune (64 MB, step 250, `local_pocket_weights/ours7m_s250/`; volume `/data/runs/pocket_ours_7m/`) matches 7m (LCV ECAPA .451/.521, WER 5.98%, real WER 4.00%); weights private. Demos `samples/pocket_tts/`, `samples/user_voice/`; entry `run_pocket_demo.py`.

## 2. Checkpoints, corpora and training artefacts

| Language | HF / published | Local + Modal volumes | Status |
|---|---|---|---|
| English | HF `sivasub987/paradee-voice` (79 MB); Pocket weights not published | `paradee_voice/results/`, `local_pocket_weights/{english_7m,ours7m_s250}`; volume `paradee-voice`: `/data/corpus/{kokoro28,lcv_real}`, `/data/runs/*` (`pocket_eval`, `pocket_ours_7m`, `private_voice`), `/data/hf-cache` | Phase-2 usable; real cloning only via Pocket; 7m-LCV private; NC track |
| Tamil | HF `sivasub987/paradee-tamil-tts`: `checkpoints_full/` 542 MB, `checkpoints_full_mv*` 177.5 MB each, `pytorch/*.pt`, `vocab.json` | `paradee-tamil-data`: `work/paradee/training/checkpoints/*`; `teacher/` (23 shards; 20.71 h from 11,500 train + 500 held prompts), `teacher_mv*`, `teacher180_*`, `kikiri-rasa180`, `kikiri-{kayal,siddhant}`, `maya2-native`, `rasa180`, `eval_bench`, `minpairs` | v1/MV2/MV4 resumable; MV4 current; MV4 unbenchmarked |
| Hokkien | HF `sivasub987/paradee-hokkien-tts` (10.0 GB): `teacher/` 984 MB (3×327 MB), `teacher_checkpoints/` 8.29 GB, `student_checkpoints/` 573 MB, `corpus/` 4 MB (13,349 rows incl. 2×2,500 design = 11.17 h), `lexicon/` 10.5 MB | `paradee-tamil-data`: `hokkien_corpus` (wav, 8,287 kept of 8,349), `teacher_hk` (42 shards), `teacher_hk_mv3`, `hokkien_design`, `kikiri-hokkien`, `kikiri-hk-hk_design_{f,m}`, `hokkien_bench`, `release_hk`, `outputs/paradee_hk1*` | Research-only; reproducible; fix G2P before retrain |
| Malay | HF `sivasub987/paradee-malay-mv` (485 MB: `compact/` 360 MB incl. eval WAVs + ckpts; `model/` 78 MB; samples, G2P, NOTICE); GH `siva-sub/paradee-malay-mv`; `malay_mv/train/` recipe + `corpus_ml.json` (3,239 train + 171 held) | `malay_mv/compact/checkpoints/` (text 8k, vhead 30k, GAN 10k), `training_logs/`; volume `paradee-malay-mv`: `/malay/{corpus,init,teacher/{train,held}/v00–v13,run/{data,checkpoints,models},outputs/compact,compact_eval}` | Compact deployable; merged exact; teacher shards + ckpts retained |

## 3. Missing languages and adjacent assets

| Language | TTS asset today | Data/teacher cached or nearby | Blocker / route |
|---|---|---|---|
| Mandarin (`zh`) | None of ours. `sivasub987/Qwen3-TTS-0.6B-ONNX-INT8` (1.6 GB int8, 10 langs incl. zh; Apache-2.0); tokenizer/speaker-encoder ONNX need `ConvInteger` support | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` cached on `paradee-tamil-data` (failed Tamil POC, CER 0.72–1.10); `hexgrad/Kokoro-82M-v1.1-zh` cached (Apache-2.0; tones 1–5 at ids 169–173); Kiku: AISHELL-1 40.9 h, FLEURS zh 7.2 h, `moonshine-zh`; WenetSpeech locally cached | No G2P/corpus/Paradee model. Clean 8M route: Kokoro-zh → kikiri teacher (Hokkien tone-first recipe) → Paradee; Qwen3-TTS for an immediate large demo |
| Cantonese (`yue`) | None | OmniVoice base supports `yue` (600+ langs; CC-BY-NC); Kiku: AlienKevin 30.8 h + FLEURS yue 5.4 h ASR data, `moonshine-yue` | No clean teacher/G2P/consented TTS data. Research probe: OmniVoice `yue` → corpus → kikiri → 8M |
| Singlish | None | `sivasub987/kiku-singlish-mnsc-shards` (HF, 38.6 GB, 92,238 segs / 710 h, 16 kHz two-speaker mixed, Singapore Open Data Licence 1.0, from IMDA NSC Part 3); ASR judges `holmns/...singlish`, `mjwong/whisper-large-v3-singlish`, `polyglot-lion` (MIT) cached | No TTS teacher; TTS/cloning consent unverified; mixed tracks need diarisation. Start with eval/lexicon only |
| Manglish | None | Malay compact + English; no Malaysian-English corpus | Defer until data exists |
| Hindi/French/Spanish | Already in Paradee v1.3 (2 hi, 1 fr, 1 es voices; Apache-2.0) | Upstream samples/metrics; our G2P supports them | Expose now; run our harness/listening if promoted |

## 4. What to expose now

- **Clean on-device (8–9 MB):** Malay compact (14 voices, CC BY 4.0); Paradee v1.3 (en+hi+fr+es, Apache-2.0); Tamil MV4 (Apache-2.0 after G2P swap + Maya diligence). One ONNX session, 24 kHz, 20–30× RT on one CPU thread.
- **Research preview:** Hokkien single/MV3 (NC); English continuous + Pocket (NC/gated); consented user comparison. Non-commercial label; no public cloning endpoint.
- **Unified contract:** `registry.json` (id, language, track, runtime, files+sha256, vocab/alias, inputs, voices+licence/consent, G2P+normaliser+chunk limit, samples, metrics, provenance) + per-runtime adapters; `GET /models`, `GET /voices`, `POST /speak {model, voice, text, speed}`; reject unsupported controls (no emotion/design/events trained).
- **Site:** static gallery first (HF free CPU cannot host Gradio) with language tabs, samples, model cards, licence badges and research-only banner; optional Modal/FastAPI endpoint. NekoSpeak/NekoTTS are ready Android surfaces.

## 5. Prioritised plan

**P0 — unify and ship the existing four (no training, ~days)**
1. Build `paradee_multilingual/` registry + thin adapters around `paradee_voice`, `malay_mv/inference.py`, `release_hk/inference.py` and the Tamil ORT snippet; canonicalise names (`paradee-tamil-mv4`, `paradee-hokkien-single`, …), SHA-256, inputs, voice indices and vocab/alias conventions.
2. Build a static gallery + model cards from existing samples (en/ta/ms/nan + upstream hi/fr/es): licence/track, text requirements, speed, limits.
3. Gate each model from a clean checkout (same text per language, correct G2P, chunking, 24 kHz WAV); pin Malay noise seeds; disclose synthetic speech; separate clean/research namespaces; no public cloning.

**P1 — close quality/compliance gaps in existing languages (1–3 weeks)**
- **Tamil:** replace eSpeak with a permissive G2P; make corrected `ɭ=26/ʉ=27` MV4-only; benchmark MV4/MV2 with IndicConformer + Whisper on FLEURS/held sets; add code-mix/number/minimal-pair evals and native listening; resolve Maya provenance.
- **Malay:** expand held-out evaluation beyond 24 texts; test code-switch; decide whether to add `f0_scale`/`energy` to compact or keep merged for tone.
- **Hokkien:** fix `C+ng`→`ŋ` and palatal `ing→eng` G2P before any retrain; stay research-only until clean, consented Singapore Hokkien data exists.
- **English:** keep v1.3 clean; evaluate hi/fr/es for the gallery; keep continuous/Pocket research; rebuild without ECAPA/VoxCeleb if a commercial continuous model is needed.

**P2 — new languages (highest ROI first)**
1. **Mandarin (clean, 8.5 MB):** port `Kokoro-82M-v1.1-zh` → kikiri teacher (tone-first; gap-row init ids 169–173) → Paradee 8M via the Hokkien RECIPE; pinyin/lexicon G2P; 8–20 h from cached AISHELL-1/WenetSpeech/FLEURS after licence review; eval with Qwen3-ASR/Whisper + tone accuracy.
2. **Cantonese (research):** probe OmniVoice `yue` as NC teacher with jyutping G2P; use Kiku Cantonese data for eval only; no release without clean, consented data.
3. **Singlish / Manglish:** accent/code-switch variants. Review the 710 h Singlish shards + ASR judges; build eval set and lexicon first; train only after TTS/cloning consent; defer Manglish.

**Data/teachers already cached:** `paradee-tamil-data`: 20.71 h Tamil teacher shards, Maya teachers, Hokkien corpus + teacher shards, `hf-cache` (Kokoro-Tamil/zh, Qwen3-TTS 0.6B, OmniVoice-Hokkien, judges, Rasa, FLEURS), student ckpts; `paradee-malay-mv`: 14-voice teacher shards, corpus, compact ckpts; `paradee-voice`: English corpora, LCV, continuous/Pocket ckpts; local cache: Suarify parents, judges, Singlish ASR, ECAPA/WavLM.

## 6. Gaps and risks

Cross-language eval and listening are missing; no Mandarin/Cantonese G2P or corpora. Hokkien has unsupported `C+ng` tokens and NC lineage; Tamil's eSpeak front end is GPL and Maya voices need diligence. English preview weights are research-only; Malay compact has weaker Michael/Nicole/Sean voices and a small 24-text eval; voice-likeness risks need review. No design/direction/events trained. Policy: `docs/LICENSING.md`, `docs/MULTILINGUAL_PORTING.md`.
