# Datasets, Teachers, Evaluation and Licensing for Paradee Voice

**Status:** research review, 2026-12-15 · **Author:** data-eval (task-4) · **Companion:** [`docs/LICENSING.md`](../LICENSING.md); catalogues in [`vendor/research/data/`](../../vendor/research/data/) (`datasets.json`, `teachers.json`, `eval_models.json`, `kokoro28_split.json`, `provenance_ledger_schema.json`, `sources.md`).
**Method:** desk review of cards, licences/terms and papers; nothing downloaded/trained. **[V]** = read on the primary page; **[S]** = paper/mirror/prior measurement; **[U]** = uncertain. Not legal advice. Cut-off 2026-12-15.

## 0. Bottom line

- **Pilot:** **Phase-1a** (controlled): 28 English Kokoro voices, speaker-disjoint **20 train / 4 dev / 4 test**, 3 refs/speaker, disjoint ref/target sentences, matched teacher intermediates. **Phase-1b** (external validity): **40 train LibriTTS-R speakers** (`train-clean-100`), 5 dev (`dev-clean`), 5 test (`test-clean`), + 10 unseen VCTK/Common Voice/MLS speakers. The 28 voices cannot meet a 30–50 *train*-speaker spec; Phase-1b supplies it; the synthetic→real gap is a primary result.
- **Data:** commercial-clean English = LibriTTS-R, VCTK, Hi-Fi TTS, MLS, Common Voice (intended-use caveat), Emilia-YODAS (provenance caveat); CREMA-D (ODbL) for emotion after review. **Rasa Tamil alone documents written consent for commercial release and AI voice synthesis**; the rest of §1.2 is research/eval-only.
- **Teachers:** commercial-clean = Kokoro/Kokoro-Tamil, Qwen3-TTS, Maya 2 (Tamil), CosyVoice3, Chatterbox, VoxCPM; Orpheus best for inline tags but on Llama-3.2 terms. **Breeze TTS 2, OmniVoice, F5, Spark, Fish, MERaLiON-Hokkien are non-commercial; IndexTTS-2 bars outputs from improving commercial models.**
- **Evaluation:** shipping encoder on permissive/consented data; ≥3 eval encoders; UTMOSv2 + UTMOS22 teacher-anchored; DNSMOS/NISQA; ≥2 ASRs/language; Breeze-style VDS/Role-Fit/SIM + human calibration. **Public speaker/SER checkpoints are all VoxCeleb/CN-Celeb/IEMOCAP/MSP-Podcast-trained — eval-only.**
- **Traps:** NC teachers as open; metadata ≠ terms; CC-BY on scraped/YouTube media; public domain ≠ cloning consent; unlicensed benchmarks; VoxCeleb-trained encoders; GPL eSpeak/Praat; share-alike data; voice likeness not granted by Apache.
- **Gates:** E0 reproduces upstream before modelling; thresholds provisional, re-anchored from E0/E1.

## 1. Data

### 1.1 Requirements

Target: 8–12M Kokoro-derived model (8M base + 0.2–1.5M encoder + 0.3–0.8M design/direction) for zero-shot cloning, voice design, direction, emotion, inline tags and events, then Tamil/Hokkien. Corpus requirements: 30–50 train speakers (20 voices in Phase-1a), separate dev/test speakers, ≥3 references (6–10 s) and 30–60 min targets/speaker, disjoint ref/target sentences, style variety, documented provenance, and speaker-disjointness from evaluation/teacher data. Consent to clone is distinct from copyright: only Rasa documents it.

### 1.2 Dataset tables

**Table 1 — General/multi-speaker TTS corpora.**

| Corpus (ver.) | h / spk | Lang · labels · SR | Licence, terms, consent | Track |
|---|---|---|---|---|
| LibriTTS / LibriTTS-R / Hi-Fi TTS | 585/2,456; 585/2,456; 291.6/10 | en · read · 24k / 24k / 44.1k | CC BY 4.0 all; LibriVox PD; no cloning consent; -R restored by Miipher | commercial-clean; **-R preferred Phase-1b** |
| VCTK 0.92 | 44 / 110 | en accents · read · 48k | CC BY 4.0; voice-cloning toolkit corpus; 109 transcripts | external eval; caveat |
| Common Voice 27.0 | en 3,849/101,162; ta 432/1,001; nan-tw 24.08/303 | 452 locales · read · MP3 | CC0; 19+/guardian; MDC: no speaker-ID/no re-host; ASR/CALL/heritage intended | training under review; no individual clones |
| EARS | 100 / 107 | en · 7 styles, 22 emotions, freeform, non-verbal · 48k | CC BY-NC 4.0; academic only | research; style/emotion eval |
| Emilia / Emilia-YODAS | 101k / 114k | 6 / en · in-the-wild | Emilia CC BY-NC 4.0; YODAS CC BY 4.0; ToA overrides HF YAML | Emilia research; YODAS after provenance review |
| Expresso | 40–46 / 4 | en · 8 read + 26 improvised styles · 48k | CC BY-NC 4.0 | research style/direction eval |
| JVS | 30.25 / 100 | ja · parallel/nonpara/whisper/falsetto · 24k | CC BY-SA 4.0 | SA review; whisper/falsetto tests |
| MLS / FLEURS | 50.5k (8 langs, no ta/nan); ~12 h/lang (102 incl. ta) | read · 16k | CC BY 4.0 both; FLEURS **no speaker_id** | scale-up EN/EU; FLEURS eval-only |
| VoxCeleb1/2; CN-Celeb | 352/1,251; 2,794/6,112; 1,200+/3,000 | en / zh · in-the-wild · 16k | VoxCeleb metadata CC BY-SA 4.0, YouTube, research only; CN-Celeb research only, no commercial | eval-only; encoder sources |

Access: OpenSLR (LibriTTS/-R, Hi-Fi, MLS), DataShare (VCTK), MDC (CV), GitHub (EARS, CREMA-D), HF (Emilia, FLEURS, ParaSpeechCaps, Breeze), JVS, cnceleb.org.

**Table 2 — Emotional/style/paralinguistic corpora.**

| Corpus | Size / spk | Labels · SR | Licence / consent | Verdict |
|---|---|---|---|---|
| RAVDESS | 1,440 speech / 24 | 8 emo × 2 int; 2 sents · 48k | CC BY-NC-SA 4.0; commercial licence available | eval sanity |
| CREMA-D | 7,442 / 91 | 6 emo × 4 lvl; 12 sents · 48k reported | **ODbL 1.0 + DbCL 1.0** (not CC BY-NC); SA on derivative DB | permissive-ish; legal review |
| IEMOCAP; MSP-Podcast 2.0 | ~12 h / 10; 409 h / 2,220+704+… | 5 emo + VAD; naturalistic 8+ emo + VAD · 16k | research EULA, not redistributable; academic FDP, commercial via UT Dallas | SER benchmarks; MSP best naturalistic, research-only |
| ESD | >29 h / 20 (EN+ZH) | 5 emo; 350 parallel utts · 16k | signed licence; research only | controlled emotion tests |
| MEAD | huge / 60 | 8 emo × 3 int · 48k stereo | non-commercial research | audio-visual; impractical |
| TESS / SAVEE | 2,800/2; 480/4 | 7 emo; tiny text · [U] | CC BY-NC 4.0 / research registration | SER eval only |
| ASVP-ESD | 7,812+1,204 files | 12 emo + non-speech · 16k | CC BY 4.0 but scraped movies/TV/YouTube | research; provenance risk |
| VocalSound / AudioSet | 21,024/3,365; 2M+/527 classes | 6 vocal events; event ontology | CC BY-SA 4.0; annotations CC BY 4.0 (YouTube audio) | detector; protocol only |
| ParaSpeechCaps | 116k / 925k | descriptions + tags + speakerid | CC BY-NC-SA 4.0 | prompt/tag taxonomy; research |

**Table 3 — Tamil and Hokkien.**

| Resource | Size / spk | Licence & consent | Verdict |
|---|---|---|---|
| **Rasa** (ta) | 30,879 utts / 49.67 h released (paper 28.2 h); 2 studio voices F/M; 6 Ekman + neutral; 48k | CC BY 4.0; ethics approval; written consent: research, commercial, AI voice synthesis | **gold-standard Tamil TTS/cloning** |
| IndicVoices ta | ~803 h transcribed [S]; 22,563 spk; 12,000 h total (3,200 transcribed); read/extempore/conversational | CC BY 4.0; gated; consent to check | best Tamil speaker diversity |
| IndicTTS Tamil | 20.33 / 2; 48k | HF tag cc-by-4.0 **but** restrictive IITM licence | **excluded**; metadata trap |
| Common Voice ta / FLEURS ta | 432 h / 1,001 (55% validated); ~12 h | CV CC0, MDC restrictions, ASR intended use; FLEURS CC BY 4.0, no speaker IDs | eval/diversity under review; FLEURS ASR eval only |
| TAT / TAT-Vol1 / TAT-TTS | 600/300 h ASR; TTS 2M+2F × 10 h; Taiwan Hokkien | TAT-Vol1 non-commercial academic, no transfer | research-only; TW accent |
| CV nan-tw | 24.08 h / 303; 88% validated; Hanzi + Tai-lo | CC0; MDC restrictions; orthography audit (arXiv:2506.17525) | small; research/eval |
| twmht Hokkien corpus | 1K–10K clips | gated manual; **no licence** | eval only after agreement |
| MERaLiON-Hokkien-TTS | 2.7 GB; SG Hokkien; 25-sentence benchmark | custom MERaLiON-3 over OmniVoice (CC-BY-NC) + Higgs | research-only teacher |

### 1.3 Licence traps

1. **Metadata ≠ terms:** Emilia's YAML says cc-by-4.0 while ToA says Emilia NC / YODAS CC-BY; IndicTTS's cc-by-4.0 tag contradicts its IITM licence.
2. **Share-alike reach:** JVS, CREMA-D, VocalSound allow commercial use but impose SA; whether weights or generated audio are adapted material/derivative database is unresolved → legal review.
3. **CC-BY on scraped media:** ASVP-ESD, Emilia-YODAS, VoxCeleb cannot be cured by a tag; no cloning consent → research/eval-only.
4. **Public domain ≠ cloning consent:** LibriTTS/-R, Hi-Fi, MLS, VCTK, Common Voice allow copyright use, not documented cloning; Rasa is the exception.
5. **Common Voice intended use:** CC0 covers copyright; MDC forbids speaker identification/re-hosting and frames intended use as ASR/CALL/heritage → legal sign-off before TTS/cloning.
6. **Missing/partial speaker IDs:** FLEURS exposes none; CV uses `client_id`; MSP-Podcast train includes unidentified speakers.
7. **No licence ≠ open:** Breeze benchmark data/repos and twmht corpus are unlicensed; default copyright applies.

### 1.4 Pilot design and anti-leakage

**Phase-1a (28-voice Kokoro).** Split **20 train / 4 dev / 4 test** ([`kokoro28_split.json`](../../vendor/research/data/kokoro28_split.json)): test `af_bella` (US F A-), `am_puck` (US M C+), `bf_emma` (UK F B-), `bm_george` (UK M C); dev `af_nicole`, `am_fenrir`, `bf_isabella`, `bm_fable`; train = remaining 20 (12 low-grade D+–F+). Dev/test are ≥C for a usable ceiling; train-grade mix is a covariate. Pre-register **S1** full-20 (4 h/voice cap after QC), **S2** clean-core-8 (≥C-), **S3** drop four weakest. Generate 2,000–4,000 sentences/train voice (~4–8 h), 1,000–2,000 targets per dev/test voice, 40-utterance ref pools. Prompt text: public-domain/CC0/own, **not WikiText-103** (CC BY-SA 3.0 + GFDL) unless SA obligations are accepted. Per voice: 3 refs (6–10 s) from the ref pool; targets from a disjoint pool; no shared sentence or 8-gram. Teacher intermediates (audio, phonemes, durations, F0, energy, features) use the upstream Kokoro pipeline for like-for-like E2–E4 (~0.29 GB/audio-h).

**Phase-1b (real external validity).** 40 train speakers from LibriTTS-R `train-clean-100` (20F/20M, 30–60 min usable, 1.5–15 s utterances), 5 dev (`dev-clean`), 5 test (`test-clean`), + 10 unseen VCTK/Common Voice/MLS speakers; optionally the 40 `test-clean` speakers. 3 refs × 5–10 s; targets 30–60 min/speaker. **Real audio has no matched Kokoro intermediates** (Kokoro cannot clone arbitrary speakers). Choose before training: **(a)** pure zero-shot external eval (synthetic-only training); **(b)** real-speaker adaptation using extracted targets (MFA/WhisperX durations, F0, energy, SSL features) and a real-audio decoder objective; **(c)** Qwen3-TTS/Maya clones of LibriTTS speakers with matched intermediates (real identity, synthetic target). Recommend (a) as gate, (b) for the 40-speaker claim, (c) only if (b) is blocked.

**Anti-leakage (CI-enforced, frozen before runs).** Hash-frozen speaker-disjoint manifest (train ∩ dev ∩ test ∩ external = ∅); held-out teacher voices never generate training audio. Refs/targets text-disjoint (8-gram = 0). Decontaminate prompts/targets against frozen test and Breeze prompts (exact, normalised, 8-gram, MinHash); hash/encoder duplicate scan (>0.95). Test data never enters training, calibration, HPO or judge prompts; dev-only thresholds. Kokoro overlap is unknown: LibriTTS is not among its CC-BY sources, but LibriVox/PD overlap cannot be excluded — probe teacher on LibriTTS test speakers, prefer VCTK/CV/commissioned speakers for headline claims. Log teacher id/revision/licence/seed/prompt/output terms and Rasa attribution per item; failed assertions block launch.

### 1.5 Teachers: code, weights and outputs

Check code, weights and output/derivative terms separately; they frequently disagree.

**Table 4 — Teacher stack** (full detail in `teachers.json`).

| Teacher | Code / weights | Outputs & derivatives | Commercial? · best use |
|---|---|---|---|
| Kokoro-82M / -Tamil | Apache-2.0 / Apache-2.0 (Tamil uses eSpeak GPL G2P) | no restriction; per-voice provenance undisclosed | **yes** (named-voice clones R&D only; replace eSpeak) · 28-voice pilot, Tamil |
| Qwen3-TTS | Apache-2.0 / Apache-2.0 | Apache-2.0; data undisclosed | **yes**, diligence · English clone/design/direction; no Tamil |
| Maya 2 Native | Apache-2.0 / Apache-2.0 (Mimi CC-BY-4.0) | Apache-2.0; 12 langs incl. ta; synthetic personas; data undisclosed | **yes**, diligence · Tamil cloning/design; English |
| CosyVoice3 | Apache-2.0 / Apache-2.0 | Apache-2.0; 9 langs + Minnan; instruct | **yes**, diligence · EN/ZH clone; Minnan auxiliary |
| Chatterbox | MIT / MIT | MIT; PerTh watermark; provenance not detailed | **yes**, diligence · emotion exaggeration; 23 langs |
| Orpheus 3B | Apache-2.0 declared; Llama-3.2 base | Llama 3.2 Community Licence + AUP + attribution; gated | **conditional** · 8 inline tags (E7/E8) |
| Breeze TTS 2 | Apache-2.0 / BreezeBlue Research & NC | weights, derivatives, self-hosted outputs NC | **no** · research oracle |
| OmniVoice | Apache-2.0 / CC-BY-NC | NC inherited (Emilia) | **no** · research design/non-verbal; Hokkien |
| MERaLiON-Hokkien-TTS | custom / custom over NC base + Higgs | NC risk; acknowledgment | **no** · research Hokkien |
| F5 / Spark / Fish / StyleTTS2 | MIT or Apache code; NC weights (F5 CC-BY-NC; Spark/Fish NC-SA); StyleTTS2 no explicit weight licence, disclosure rule + GPL phonemizer | F5/Spark/Fish NC; StyleTTS2 permissive with disclosure | F5/Spark/Fish **no**; StyleTTS2 conditional · baselines/architecture |
| IndexTTS-2 | custom bilibili licence | forbids using outputs/derivatives to improve any AI model except non-commercial | **no** · research |

**Stacks.** *Commercial-clean:* Kokoro/Kokoro-Tamil + Qwen3-TTS + Maya 2 + CosyVoice3 + Chatterbox/VoxCPM (Orpheus tags after Llama review). *Research:* Breeze TTS 2, OmniVoice, MERaLiON-Hokkien, F5, IndexTTS-2 in a separate namespace. **Tamil:** Rasa + Maya 2 + Kokoro-Tamil. **Hokkien:** no commercial-clean native teacher (MERaLiON NC-tainted; CV nan-tw 24 h, noisy orthography; TAT non-commercial, Taiwan accent) → research preview until clean data or commissioned SG recordings.

### 1.6 Budget

Assumptions: shards ~0.29 GB/h; ~67 A100-h for 23.9 h/1 voice (upstream; ~2.8 A100-h/audio-h, ≈15× cheaper than Kokoro's 1,000 A100-h); $1–3/A100-h; listening $15–25/h; legal $3k–$10k.

| Stage | Data | Compute (A100-h eq) | Storage | Indicative cost |
|---|---|---|---|---|
| Phase-1a | 20 voices × 2k–4k sents ≈ 40–80 h + eval | gen 10–40; train 110–250 + 100–200 sweeps | 15–35 GB | $300–$1,200 + $500–$1,500 listening |
| Phase-1b | 40 spk × 0.5–1 h + refs/external (~20–40 h) | adaptation 60–150 | 5–12 GB | $150–$600 + $500–$1,500 |
| 300 h scale | 200 EN + 50 TA + 25 NA + 25 eval | 840 base + 300–600 sweeps; gen 100–300 | 100–200 GB | $2k–$6k + human $3k–$8k + legal |
| 1,000 h scale | 700 EN + 150 TA + 50 NA + 100 eval | 2,800 base + 1,000–2,000 sweeps; gen 500–1,500 | 300–600 GB | $6k–$20k + human $10k–$25k + legal |

At scale, human evaluation, legal review and data commissioning (40-h consented studio ≈ $8k–$25k) dominate GPU cost.

## 2. Evaluation

### 2.1 Speaker similarity and identity

**Encoders.** Shipping encoder: compact (0.3–1.5M, 32–128-d), trained on permissive/synthetic/consented data — never VoxCeleb/CN-Celeb. Eval encoders (≥3 families; 16 kHz mono; owner EERs to be re-measured on our anchors): **WavLM-Large ECAPA fine-tune** (Breeze/Seed-TTS SIM-o; ~0.66% VoxCeleb1-O; WavLM weights CC BY-SA 3.0; checkpoint provenance unclear; eval-only), **TitaNet-Large** (CC-BY-4.0; 192-d; 0.66%; VoxCeleb/SRE; eval-only), **ECAPA-TDNN** (SpeechBrain; Apache-2.0; 192-d; 0.80%; VoxCeleb1+2; eval-only), **WeSpeaker ResNet34** (Apache-2.0; 256-d; 0.723% with AS-Norm; ONNX; eval-only), **ReDimNet** (MIT; 192-d; 1–15M; VoxCeleb/CN-Celeb; eval-only), **CAMPPlus/CAM++ (3D-Speaker)** (Apache code; 0.65% VoxCeleb / 6.78% CN-Celeb), optional **pyannote** wrappers (gated/CC-BY; VoxCeleb). **Cost [U]:** ECAPA/ReDimNet/WeSpeaker ~10–30 ms per 3-s clip per CPU core; WavLM-Large/TitaNet ~10–50 ms GPU or 0.2–1 s CPU; ONNX for WeSpeaker/3D-Speaker/pyannote; WavLM-Large ECAPA is PyTorch. **None is shippable** without a data-licence review.

**Scores.** (i) **SECS** generated↔reference; (ii) **generated-speech EER** from generated same/different-speaker pairs (threshold-free; primary); (iii) **ΔSECS** directed vs neutral; (iv) ref-length strata (3/5/10 s), per speaker and macro; (v) paired-bootstrap 95% CIs. Follow Breeze/Seed-TTS for comparability; never a single cosine.

### 2.2 Naturalness

Primary: **UTMOSv2** (MIT; multi-domain) with **UTMOS22-strong** (MIT; upstream/Kokoro comparability); add **DNSMOS P.835** (CC-BY-4.0; SIG/BAK/OVRL; language-agnostic), **NISQA** (MIT; TTS/artifacts), optional **SQUIM** (BSD-2; reference-based), **Audiobox Aesthetics** (CC-BY-4.0; expressive auxiliary), **TTSDS2** (distributional; reference pools; code licence unclear — method only); MOSNet is dated. Caveats: UTMOS/NISQA are trained on read/clean ratings, out-of-domain for emotion, whispers, singing, Tamil/Hokkien; they saturate on clean TTS and **miss buzz** — Paradee 1.0 scored 4.41 UTMOS with measurable phase buzz, fixed via a harmonic-to-interharmonic statistic. Report teacher-anchored deltas, signal diagnostics (F0/harmonicity, HNR, clipping, silence, spectral tilt) and human MOS/CMOS/MUSHRA; automatic scores screen, humans accept.

### 2.3 Intelligibility (WER/CER)

≥2 independent ASRs/language, reported separately plus consensus. **English:** Whisper large-v3 (Apache-2.0; hallucinates on short/looped audio) + Parakeet-TDT-0.6B-v2/v3 (CC-BY-4.0; strong EN/EU; no Tamil) + optional wav2vec2-large-960h (Apache-2.0). **Tamil:** IndicConformer-600M (MIT; 22 Indic; CTC/RNNT; timestamps) + Whisper large-v3 + MERaLiON-3-3B-ASR or `lemuralabs/tamil-asr-qwen3` (Apache-2.0); Scicom Tiny (Apache-2.0) as deployment sanity. **Hokkien:** MERaLiON-3-3B-ASR (custom licence; Hokkien/Tamil/code-switch; Hokkien WER 46.5 on its locked suite) + Qwen3-ASR-1.7B/0.6B (Apache-2.0; Minnan dialect; no Tamil) + **LangID gate** (Mandarin-sounding output is a hard failure). Keep Whisper **base** for upstream parity.

Pin one normaliser per language (case, punctuation, numbers, dates, currency, code-mix; Tamil script; Hokkien Hanzi vs Tai-lo — fix orthography per prompt); WER/CER with `jiwer`; raw + normalised; paired bootstrap vs teacher on identical sentences; hallucination filters (silence, looping, duration ratio); human spot-check ≥100; error taxonomy (names, numbers, code-mix, tone, retroflex/length). Published WER/CER are not comparable — report teacher-anchored deltas.

### 2.4 Voice design

Adopt Breeze's protocols: **Voice Design** (1,000 tasks, 7 categories, 29 media types; Role Fit = mean 1–5 × 20 excluding transcript-gate failures; Transcript Pass Rate; Voice Diversity = WavLM+ECAPA average-linkage clusters) and **Voice Direction** (700 tasks, 25 synthetic references, 9 categories; VDS 1–5 via Gemini 3.1 Pro, temp 1; SIM via WavLM-Large ECAPA; macro-averaged). **Both are unlicensed for redistribution/training**; write our own prompts: attribute grid, 20% unseen combinations, 20% negation/conflict ("soft but not whispered", "authoritative yet warm", "British but not posh"), 3 paraphrases/prompt, 4 seeds. Metrics: Role Fit/VDS (human + secondary LLM), transcript pass (ASR+CER), diversity clusters, attribute probe, paraphrase consistency (SECS + attribute agreement), negation/conflict adherence, human preference. Localise attributes for Tamil/Hokkien natively.

**CLAP and LLM judges.** LAION-CLAP (Apache-2.0), MS-CLAP (MS-PL), RA-CLAP (Interspeech 2025) give coarse description→audio alignment; "AudioCLAP" is not a canonical open checkpoint. CLAP is weak on negation, fine attributes and intensity → screening only. LLM judges (Gemini 3.1 Pro in Breeze; Qwen 3.5 Omni Plus in MERaLiON) are proprietary, non-reproducible and biased by prompt, position, verbosity, audio quality and dialect. Mitigate: frozen rubric, low temperature, two judges, blind randomisation, human audit 10–20%, agreement (α/Spearman); **never use judge outputs as training labels**.

### 2.5 Direction, emotion and identity preservation

Per speaker × direction (30–50 across Breeze's 9 axes; 2–3 seeds): adherence (human 1–5 + LLM secondary); emotion (emotion2vec+ embeddings/SER; arousal/dominance/valence via audeering research-only; human); acoustic deltas (F0 mean/std/range/slope, energy, rate/duration, pauses, HNR/breathiness via Praat/parselmouth GPL eval-only or torchaudio/pyworld); identity (ΔSECS vs neutral, gen-EER increase); WER/CER; UTMOS. Emotion: 6 Ekman + neutral + intensity; UAR, macro-F1, confusion, intensity monotonicity (Spearman). Acceptance requires adherence **and** identity; changing timbre to "sound angry" fails. Human: CMOS/ABX vs neutral and teacher, 20–40 screened listeners, counterbalanced, anchors (real, teacher, prior release).

### 2.6 Paralinguistic events and inline expressions

Taxonomy: laugh, sigh, cough, throat-clear, sniff, gasp, yawn (Orpheus's 8 tags; Breeze Vocal Events; VocalSound's 6 classes), plus breath/pauses. Metrics: per-class and macro event F1/precision/recall (classifier + human), false-positive rate on untagged text, placement error vs intended word boundary (±250 ms tolerance), duration/realism, WER change excluding tags, UTMOS, ΔSECS, human naturalness. VocalSound (CC BY-SA 4.0; 21,024 clips, 3,365 subjects) trains an auxiliary detector; AudioSet gives ontology/mAP; ASVP-ESD and Expresso non-verbal are research refs. No clean, large, permissive event-tagged TTS corpus exists — consented recordings are the commercial-clean path.

### 2.7 Efficiency methodology

Report hardware, threads, runtime and raw logs per number.
- **Parameters:** unique ONNX initializers (dedup ties) + PyTorch numel; breakdown base / encoder / design-direction / style / embeddings; G2P separate. Target 8–12M core.
- **Deployed bytes:** per-artifact (core int8/int4, encoder, design/direction, style tables, G2P/lexicon, tokenizer, config, presets, ORT/WASM runtime) → model-only vs runtime-included, disk vs compressed transfer; hashes.
- **Cold start:** fresh process, cold cache, load+init+warm-up → first PCM sample; p50/p90 of 20; warm separately; include model, runtime, encoder, G2P.
- **Enrolment latency:** 3/5/10 s reference → cached speaker condition incl. decode/resample/VAD/embedding; p50/p95 of 50; memory.
- **TTFA:** request ready → first audio chunk, p50/p90, chunk/stream config; G2P time separate; non-streaming reports full synthesis, labelled.
- **RTF:** synthesis wall time (exclude load/I/O) / audio duration; 1 and multi-thread; 60-sentence suite; p50/p90; whole-pipeline RTF separate. Anchors: Paradee 1.3 = 62× int8 one CPU thread (M4 Pro); 25× PyTorch.
- **Peak RAM:** max RSS cold load + inference minus idle baseline, and steady RSS; include ORT arena, encoder, G2P; desktop/mobile/browser separately.
- **ARM/mobile/browser:** desktop x86/M4, RPi 5, Snapdragon Android, iPhone, browser WASM SIMD (ORT Web/Transformers.js; no WebGPU assumption). Budgets: artefacts ≤15 MB int8, download ≤25 MB; RTF desktop ≤0.05, RPi5 ≤0.5, phone ≤0.3, browser ≤0.75; TTFA ≤250/600 ms; cold ≤1.5/3 s; RAM ≤200/250/300 MB; enrolment p95 ≤100/250 ms. int4 only if quality holds (Paradee's 4-bit decoder dropped UTMOS to 3.98 on 3 sentences).

### 2.8 Eval-harness calibration and integrity protocol

**Anchors (frozen, hashed, never trained on).** **R** real-real same/different pairs per language (English LibriTTS-R/VCTK; Tamil Rasa/IndicVoices; Hokkien CV nan-tw), **T** teacher-generated, **S** student-generated neutral, **E** style/emotion-stratified, plus ref-length strata (3/5/10 s). Include positive/negative controls (known pairs; a bad clone).

**Score calibration.** Raw cosine, **AS-Norm** (cohort 200–500 held-out speakers, top-100 mean), z-normalisation; report EER, minDCF (p=0.01), SECS distributions, DET curves; thresholds derived on dev only; report per-language, per-emotion, per-ref-length and per-encoder thresholds and drift against anchors. **EER primary; thresholds gate only.** A global 0.75 cosine threshold is meaningless across encoders/languages/emotions. Neural encoders compress or inflate SECS on synthetic speech; compare ΔSECS with the R–T–S anchor gap and report encoder agreement (ICC/Spearman). Recalibrate after every data/teacher change.

**Leakage checks.** CI assertions: speaker-disjoint splits; held-out teacher voices absent from train; ref/target text disjoint and 8-gram = 0; no test text in train or prompts; no Breeze benchmark prompts/reference audio in training; audio duplicate scan; teacher-voice alias audit; manifest hash freeze; test-set hash exclusion. Report teacher-contamination uncertainty (Kokoro data undisclosed; probe on LibriTTS/VCTK speakers). Judge outputs never enter training. Log all runs and failed checks.

**Statistics and human protocol.** 1,000-resample bootstrap CIs; paired bootstrap for system comparisons; pre-registered primary comparison and multiple-comparison correction; report effect sizes and minimum detectable effect; MOS/CMOS/ABX/MUSHRA with 20–40 native listeners, anchors (real, teacher, prior release), blind randomisation, screening, compensation, Krippendorff α. Automated metrics gate experiments; human listening gates releases.

## 3. E0–E10: acceptance criteria, rolling gates, rollback

Rules: pre-register each experiment (hypothesis, arms, metrics, thresholds, stop rule, compute cap); frozen test set; dev-only calibration; one confirmatory test run; **2-strike rule**; compute caps: E0–E1 10%, E2–E4 40%, E5–E8 30%, E9 10%, E10 20%. Rollback: last green checkpoint → narrow capability → research-only → archive. SECS is macro-average over ≥3 encoders; thresholds re-anchor after E0.

| Exp | Design | Go criteria (initial) | Gate / rollback |
|---|---|---|---|
| **E0** Baseline audit | 1.3 ONNX + PyTorch; size, RTF, UTMOS/WER, speaker-ID, prosody on ≥3 hardware; licence/runtime audit | int8 ≤9.0 MB; ONNX↔PyTorch corr ≥0.999; RTF ≤0.05 one thread (≥20×) desktop, within 15% of 62× M4 Pro; UTMOS ±0.10 of v1.3/voice; WER ±0.5 pt; 8-voice ID ≥95%; F0 mean ±15%, duration 0.95–1.05; no GPL in English path | Fix harness/data; freeze baseline/anchors |
| **E1** Existing cloning comparison | Kokoro, Inno, KokoClone, Paradee, Pocket TTS: 4 held-out Kokoro voices + 10 unseen real; refs 3×6–10 s; SECS, gen-EER, UTMOSv2, WER, RTF, size, licence | One open method: SECS ≥0.60, gen-EER ≤10%, UTMOS ≥4.0, WER ≤teacher+2 pt on unseen real; Pareto documented | Else narrow cloning claim; choose adapter/design route |
| **E2** Adapter-only conditioning | Frozen core + compact encoder → adapter/native style; 20 train voices (S1–S3); ablate adapter size, injection, ref length | gen-EER ≤12%; SECS ≥0.55; UTMOS ≥4.0 (within 0.25 of E0); WER ≤base+1.5 pt; adapter ≤0.5M; RTF +≤10%; enrolment ≤100 ms | SECS <0.45 or gen-EER >20% → stop; 0.45–0.55 → decoder-only; else E3 |
| **E3** Conditional fine-tuning | 2×2 arms (text, decoder, both, full) × style dim {32,64,128,256}; base-voice replay; Phase-1b zero-shot + 40-spk adaptation | SECS ≥0.60, gen-EER ≤8%, UTMOS ≥4.0 (within 0.30 of base), WER ≤base+1.5 pt; base voices UTMOS −≤0.15, WER +≤0.5 pt, gen-EER +≤2 pt; unseen real SECS ≥0.55, gen-EER ≤15% | Real gap >10 pt EER or SECS <0.50 → real-encoder adaptation/cloned intermediates; else E2 |
| **E4** Compact reference encoder | 0.2–1.5M, dims 16–256; synthetic + permissive/consented real; counterfactual augmentation; distillation if licence cleared | ≤1.5M/≤2.5 MB int8; probing EER ≤5% synthetic, ≤12% real; SECS loss ≤0.03 vs 192-d; gen-EER within +2 pt; enrolment p95 ≤100 ms; no VoxCeleb/CN-Celeb | Loss >0.05 or unseen EER >20% → 1.5M/128-d; larger only with size exception |
| **E5** NL voice design | 120 own prompts + paraphrase/unseen/negation/conflict + 4 seeds; Qwen3-TTS VoiceDesign/Maya/CosyVoice3; Breeze-style eval + human | Role Fit ≥60/100 (stretch 70; Breeze 78, Qwen3-VD 58); transcript ≥95%; diversity ≥40 clusters/100 (Breeze 71; VoxCPM2 51; Qwen3-VD 8); attribute accuracy ≥75%; paraphrase ≥0.65 SECS & ≥70% attribute match; human preference ≥60%; no benchmark prompts | Role Fit <60 or transcript <90% → redesign; rollback to attribute presets |
| **E6** Direction/emotion/identity | 30–50 directions × 20 speakers × 2–3 seeds; 6 Ekman + intensity; instruct teachers + Rasa; human + SER | Adherence ≥3.3/5 (stretch 3.8; Breeze 4.25); emotion UAR ≥65% (recall ≥70%); intensity Spearman ≥0.6; ΔSECS ≤0.05; gen-EER +≤2 pt; UTMOS −≤0.25; WER +≤1.5 pt | ΔSECS >0.08 or UAR <55% → reduced direction set; rollback to discrete emotion tokens |
| **E7** Inline expressions | 80 prompts × tag position × 4–6 types; Orpheus/Breeze(R)/instruct; ±250 ms placement | Macro tag F1 ≥0.80; placement ≥80%; WER +≤1.5 pt; UTMOS −≤0.2; ΔSECS ≤0.04; ≥80% prompts; false-tag ≤5% | F1 <0.65 → clause-level; rollback to 3 tags |
| **E8** Paralinguistic events | 6–8 classes × 10–20 prompts; commercial: Orpheus/Maya/Qwen/CosyVoice + consented recordings; research: Breeze/OmniVoice | Macro F1 ≥0.70 (per-class ≥0.60); recall ≥75%; FP ≤10%; placement ≥75%; WER +≤1.5 pt; UTMOS −≤0.25; ΔSECS ≤0.04; human ≥3.5/5 | NC dependency → research-only or commission recordings; rollback to 3 classes |
| **E9** Compression + deployment | int8/int4 (weight-only/QAT), module quantisation, G2P without eSpeak; desktop, RPi5, Android, browser; cold/warm/stream | Artefacts ≤15 MB; download ≤25 MB; int4 only if UTMOS −≤0.15, WER +≤0.5 pt, gen-EER +≤1 pt; RTF desktop ≤0.05, RPi5 ≤0.5, phone ≤0.3, browser ≤0.75; TTFA ≤250/600 ms; cold ≤1.5/3 s; RAM ≤200/250/300 MB; enrolment p95 ≤100/250 ms | Miss → desktop/browser-first or shrink encoder; int4 fail → int8 |
| **E10** Language transfer | Tamil: Rasa + Maya 2 + Kokoro-Tamil + IndicVoices, learned G2P; Hokkien: CV nan-tw + TAT + MERaLiON (research); LangID/tone gates | **Tamil:** CER ≤teacher+1.5 pt, WER ≤+2 pt, UTMOS within 0.35, SECS ≥0.60, human AB ≥45% wins/≤5 pt worse, native MOS ≥4.0/5, G2P 100%. **Hokkien:** LangID ≥90%, CER ≤teacher+2 pt, tone pairs ≥80%, human ≥3.5/5; research-only until clean data/teacher | Tamil miss → teacher/G2P/data fix; Hokkien → no commercial claim, research preview |

**Phase/release gates:** G0 = E0; G1 = E1; G2 = E2–E4; G3 = E5–E8; G4 = E9; G5 = E10 (languages + external validity). Release additionally requires legal sign-off (licence/consent/NOTICE/NC containment), voice-consent/no-impersonation checks, watermark/disclosure decision, model card, evaluation report with CIs and human study, and an incident/withdrawal process. **Hard blockers:** NC-derived data in a commercial checkpoint; VoxCeleb/CN-Celeb-trained encoder shipped; benchmark prompts/references in training; unlicensed redistribution of Common Voice or Breeze material; cloning a real speaker without consent.

## 4. Decisions needed

1. Confirm 20/4/4 and 40/5/5+10 protocols; choose (a)/(b)/(c) for real-speaker intermediates.
2. Approve commercial teacher set and whether Orpheus/Llama is acceptable for E7/E8.
3. Common Voice intended-use opinion; CV commercial or eval-only?
4. LibriTTS-R/VCTK cloning consent and disclosure policy for Phase-1b.
5. Hokkien: commission SG Hokkien recordings or stay research-only?
6. Indemnity/warranty position on Apache teachers with undisclosed data (Qwen3-TTS, Maya 2, CosyVoice3, Chatterbox).
7. Kokoro data-overlap risk and teacher-probe protocol for LibriTTS/VCTK speakers.

## Key sources

Full ledger: [`vendor/research/data/sources.md`](../../vendor/research/data/sources.md). Core: [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) · [VOICES](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) · [CV terms](https://commonvoice.mozilla.org/terms/en.html) · [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) · [EARS](https://github.com/facebookresearch/ears_dataset) · [Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) · [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) · [MERaLiON licence](https://huggingface.co/datasets/MERaLiON/MERaLiON_Public_Licence) · [IndexTTS-2 licence](https://github.com/index-tts/index-tts/blob/main/LICENSE) · [Breeze Voice Direction](https://breezeblue.ai/benchmarks/tts-voice-direction) · [Breeze Voice Design](https://breezeblue.ai/benchmarks/tts-voice-design) · [Seed-TTS eval](https://github.com/BytedanceSpeech/seed-tts-eval).
