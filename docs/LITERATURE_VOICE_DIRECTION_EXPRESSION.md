# Voice direction, expression and paralinguistic events — literature and open-ecosystem survey

**Paradee Voice · 16 Dec 2026.** Survey of NL voice direction, emotion/expression and paralinguistic events for the Mandarin, Hokkien, English, Tamil, Malay, Cantonese and Singlish/Manglish expansion; sources checked 16 Dec 2026. Companion to [Expressive voice design](research/EXPRESSIVE_VOICE_DESIGN_TTS.md), [real-cloning review](LITERATURE_REVIEW_REAL_CLONING.md), [E5 prototype](VOICE_DESIGN_PROTOTYPE.md) and [multilingual porting](MULTILINGUAL_PORTING.md).

**Brief corrections.** "EmoVIT" is visual emotion recognition ([CVPR 2024](https://arxiv.org/abs/2404.16670)), not TTS; no TTS system named "VoiceStyler" was found (closest: STYLER, [arXiv:2103.09474](https://arxiv.org/abs/2103.09474), and StyleStream 2.0's Stylizer/Voice Controller, [arXiv:2610.28940](https://arxiv.org/abs/2610.28940), a voice-style converter); AudioCaps is general-audio captioning, not speech. "Tiny-TTS" here is [Scicom-intl/Tiny-TTS](https://huggingface.co/Scicom-intl/Tiny-TTS) (48–76 M), not the 1.6 M/9 M "TinyTTS" projects.

## Bottom line

1. **Free-text direction works at 0.5 B+, not 8 M.** Qwen3-TTS (1.7 B, 10 languages), CosyVoice3 (0.5 B, 9 languages + 18+ dialects) and VoiceDesigner (2026) generate or edit voices from text. At 8 M: typed style vectors, per-voice style rows and inline tag tokens.
2. **Closest compact sibling: Tiny-TTS** (Scicom, 16 Dec 2026) — 48.3–76.4 M, 23 voices, 7 languages incl. Malay and Singlish/Manglish, 59-d style vector (53 scores), 256 emotion names, 163 inline vocal tags, emphasis; 16–31× real time on one CPU thread. Licence unstated, 21 voices Gemini-sourced: blueprint/benchmark, not a clean teacher.
3. **Typed control beats free text at our scale.** E5's 0.68 M encoder over 28 voices scored .65 on seen templates, .32 on held-out phrasing, and 47% of train-voice descriptions nearest-matched the intended voice (audio eval cancelled).
4. **Identity stays in the voice table; direction goes in residuals.** Our style-swap probe: 32-d text style moves F0, 16-d decoder style moves timbre; per-voice emotion/event rows + shared Δlog-F0/Δlog-energy/Δlog-duration residuals fit best.
5. **Events are cheap to parse, expensive to voice.** Tiny-TTS's audit: breaths 82%, laughs 42%, coughs 33%, sighs 29%, gasps 11%, cries 5% voiced; sneezes/kisses/yawns almost never. Start with 4–6 events; gate on classifier/position accuracy, not parser acceptance.
6. **Coverage is uneven; accent and tone are hard.** No teacher covers all seven languages; zero-shot TTS "reproduces timbre but flattens accent" for Singlish ([arXiv:2607.23027](https://arxiv.org/abs/2607.23027)); global pitch scaling conflicts with lexical tone.

## 1. Methods, systems and datasets

| System | Control / mechanism | Size · data | Licence | Takeaway |
|---|---|---|---|---|
| [InstructTTS](https://arxiv.org/abs/2301.13662); [PromptTTS](https://arxiv.org/abs/2211.12171) / [++](https://arxiv.org/abs/2309.08140) | NL style prompt → style tokens + diffusion; PromptTTS's 5 attributes; ++ adds speaker prompt | n/r, internal | research | NL style control; speaker/style split |
| [Parler-TTS](https://arxiv.org/abs/2402.01912) | synthetic captions → description encoder + LM | 0.88/2.2 B; 45k h | Apache-2.0 | caption scaling; no cloning/events |
| [EmotiVoice](https://github.com/netease-youdao/EmotiVoice) | EN/ZH, 2000+ voices, prompt/emotion | n/r | Apache-2.0 | open emotional TTS; not compact |
| [EmoVoice](https://arxiv.org/abs/2504.12867); [Emo-DPO](https://arxiv.org/abs/2409.10157) | freestyle NL emotion; DPO preferences | 40 h EmoVoice-DB | research | free-text emotion; preference tuning |
| [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) VD/CustomVoice | design + instruct (timbre/emotion/prosody); 3 s clone; 10 langs | 0.6/1.7 B; 5 M+ h | Apache-2.0 | strong ZH/EN teacher; no TA/MS/YUE/NAN |
| [CosyVoice3](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | instruct (lang/dialect/emotion/speed/volume); 18+ dialects; SER/AED tokenizer; reward FT | 0.5 B; 9 langs | Apache-2.0 | strong ZH/YUE/Minnan-like teacher |
| [VoiceDesigner](https://arxiv.org/abs/2608.13613) | TTV + emotion/tone editing; diffusion transformer | 2026 | no release found | editing is the new bar |
| [Audiobox](https://arxiv.org/abs/2312.15821) (Meta) | speech/sound/music from NL + audio prompts | n/r | check terms | prompt taxonomy; not compact |
| [Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) | in-context + instruction; dual-CFG; inline tags | 3.48 B | weights NC | direction reference; not a teacher |
| [Tiny-TTS](https://huggingface.co/Scicom-intl/Tiny-TTS) | voice + lang + 59-d style + 163 `<tag>` + emphasis | 48.3–76.4 M; 23 voices; 7 langs; ~155 h | **unstated** | closest compact system |
| [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) | in-context audio prompt only; no NL/tag controls | 18.2/6.9/1.9 M | MIT/CC-BY-4.0 | style from prompt audio |
| [StyleTTS 2](https://arxiv.org/abs/2306.07691); [VALL-E](https://arxiv.org/abs/2301.02111) | style diffusion; audio prompt (+ transcript for VALL-E) | ~90 M; ~150 M | MIT/research | audio-prompt only |

| Dataset | Content / size | Licence | Use |
|---|---|---|---|
| [TextrolSpeech](https://arxiv.org/abs/2308.14430) | 330 h; 236k prompt pairs; 5 factors | open; no explicit licence | style captions |
| [SpeechCraft](https://arxiv.org/abs/2408.13608) | 2,152 h EN/ZH; 7 emotions, age/pitch/speed/volume/emphasis | research/education | fine-grained style |
| EmoVoice-DB | 40 h EN; labels + NL | research | free-text emotion |
| [ESD](https://arxiv.org/abs/2105.14762) | 29 h; 20 spk; EN/ZH parallel; 5 emotions | research-only | cross-lingual emotion |
| [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) | 10 h neutral + 1–3 h/emotion × 6; 13 Indic langs; 49.67 h Tamil in our corpus | CC BY 4.0 | Tamil emotion rows |
| [EmoTa](https://aclanthology.org/2025.chipsal-1.19/) | 936 utts; 22 Tamil spk; 5 emotions | check | Tamil SER eval |
| [NonverbalTTS](https://huggingface.co/datasets/deepvk/NonverbalTTS) | 17 h; 2,296 spk; 10 NVs; 8 emotions; VoxCeleb + Expresso | Apache-2.0 card; Expresso NC | event train/eval |
| [EARS](https://arxiv.org/abs/2406.06185); [Expresso](https://arxiv.org/abs/2308.05725) | 100 h/107 spk; 40 h/4 spk; 8 read + 26 improvised styles; non-verbal | CC BY-NC 4.0 | eval only |

Four mechanism families: in-context generation (Qwen3, CosyVoice3, Breeze, VoiceDesigner), description→style latent/caption (InstructTTS, PromptTTS, StyleTTS 2, Parler, Tiny-TTS), audio-prompt conditioning (VALL-E, StyleTTS 2, Pocket, CosyVoice clone) and inline tags (Tiny, Breeze, Orpheus, Seed-TTS 3.0). Seed-TTS 3.0 (Dec 2026) advertises 80+ tags, 100+ languages and 17 Chinese dialects ([news](https://www.cnstock.com/commonDetail/836187)). Explicit attributes work; composition, negation, intensity and role-play remain weakest — InstructTTSEval ([arXiv:2506.16381](https://arxiv.org/abs/2506.16381); 3 tasks × EN/ZH × 1k, Gemini judge) and Breeze's [700-case benchmark](https://huggingface.co/datasets/BreezeBlue/TTS-Voice-Direction-Benchmark) quantify the gap.

Compact evidence: Tiny-TTS conditions its 48–49 M flow model on voice index, language, 59-d style vector and phoneme-level `<tag>` symbols; [`meta.json`](https://huggingface.co/Scicom-intl/Tiny-TTS/blob/main/xl/pytorch/meta.json) stores per-speaker F0 stats and `<em>`/`<burst>`. Pocket TTS has no NL/emotion/tag controls; style arrives only via the audio prompt. Our [Phase-7](PHASE7_OWN_FINETUNE.md) 6.9 M fine-tune cloned real voices; 18.2 M is the best identity model.

## 2. Emotion and expression control

Representations: discrete (6 Ekman + neutral; SpeechCraft 7; ESD 5; Rasa 6), fine-grained scores (Tiny-TTS 53/59-d), intensity (Tiny-TTS 1–3; Chatterbox exaggeration), free text (EmoVoice, Qwen3, CosyVoice3 instruct) and audio reference (IndexTTS2, CosyVoice prompt, Pocket). For 8 M: 6–8 emotions × 3 intensities, optionally 1–3 speaking styles. Tiny-TTS's score dialing (`{"Anger": 2.5}`) works because named emotions are clip means; make intensity explicit.

Labels alone are insufficient: Emo-DPO applies DPO to an emotion-aware LLM-TTS (1,500 test utterances); EmoVoice uses free-text emotion prompts with a phoneme-boost branch and reports SOTA on 40 h EmoVoice-DB; CosyVoice3 adds a differentiable reward model and SER/AED-supervised tokenizer; [IndexTTS2](https://arxiv.org/abs/2506.21619) uses a gradient-reversal speaker classifier; [FlexiVoice](https://arxiv.org/abs/2601.04656) uses GRPO with SER/SV rewards (see [research note](research/EXPRESSIVE_VOICE_DESIGN_TTS.md)). Rasa: 1 h neutral + 30 min per emotion reaches "Fair" MUSHRA for Tamil; 10 h neutral helps further.

Identity is the main risk: emotion-laden references/text leak speaker and accent; levers are guidance-time separation (Breeze dual-CFG) and training-time separation (GRL, identity/ΔSECS losses, per-voice rows). Report SER, ΔSECS, WER/CER and EMOS/SMOS together. Intensity needs monotonicity (Spearman vs measured arousal/F0); no standard benchmark exists.

## 3. Paralinguistic events

Inventory: NonverbalTTS 10 types, [NVVSpeech](https://arxiv.org/abs/2610.16076) 16, Tiny-TTS 163 tags (breaths to hand slaps), shorter sets in Orpheus/Breeze/CosyVoice3, 80+ advertised by Seed-TTS 3.0. NonverbalTTS is the only sizeable open English NV corpus (17 h, 2,296 speakers, 10 NVs, 8 emotions; VoxCeleb + Expresso; Apache-2.0 card but Expresso NC — verify provenance).

Conditioning is easy; reliability is not. Tiny-TTS puts `<tag>` tokens in the phoneme stream with `<burst>`; tags work best at sentence start or between clauses, and the voicing rates above are its own audit. NonverbalTTS fine-tuned TTS reaches CosyVoice2 parity on NV fidelity, but evaluation needs event F1, position error, tagged-transcript WER and human recognition: WER can improve when a tag is read aloud or dropped.

For Paradee: tag token + position in the text side (duration/F0/energy envelopes), event embeddings in decoder AdaIN, and source-filter gains (harmonic/plain noise/pitch-pulsed/burst). Start with breath, sigh, laugh/chuckle, cough; add gasp/throat-clear only on classifier F1 + listening. ASR and an event classifier should both see the tagged transcript; reject unsupported tags and report tag-reading.

## 4. Multilingual direction: languages, tone and code-switching

| Language | Direction/emotion teachers | Available data | Gap |
|---|---|---|---|
| English | Qwen3, CosyVoice3, Tiny-TTS, Pocket | ESD, EmoVoice-DB, SpeechCraft, TextrolSpeech, EARS/Expresso | none; licence/cost |
| Mandarin | Qwen3, CosyVoice3 | ESD, SpeechCraft, TextrolSpeech | tone × emotion |
| Cantonese | CosyVoice3 (Guangdong + instruct); Seed-TTS 3.0 API | no open emotion corpus found | tone; weak ASR judges |
| SG Hokkien | CosyVoice3 Minnan (not SG); OmniVoice/MERaLiON (NC); our kikiri teacher (neutral) | no emotion labels | research preview |
| Tamil | Rasa; EmoTa (eval); Kokoro-Tamil/Maya (neutral) | Rasa (CC BY 4.0); EmoTa | build expressive teacher |
| Malay | Tiny-TTS (2 voices; 3.9 h MS + 4.7 h en-my); Suarify (neutral) | Tiny-TTS (Gemini-derived) | emotion labels; licence |
| Singlish/Manglish | Tiny-TTS en-my; fine-tuned Chatterbox/CosyVoice3 on 50 IMDA NSC speakers | Tiny-TTS 4.7 h; Synth-Manglish; CS-FLEURS (ASR) | zero-shot flattens accent |

**Tone.** Mandarin, Cantonese and Hokkien use F0 for lexical tone, the same channel as emotion/emphasis. Global `pitch_shift`/`pitch_scale` (Tiny-TTS exposes both) can change tone categories; our Hokkien port showed tone tokens must precede the nucleus (placing them after gave identical F0 for tones 3/5/7; [multilingual porting](MULTILINGUAL_PORTING.md)). Apply direction as a residual around the tone contour; evaluate per-syllable F0 contours plus native listeners. Whisper alone is unsafe for Cantonese ([arXiv:2608.17492](https://arxiv.org/abs/2608.17492)). Mandarin character-level OOV prosody markers in an architecture-preserving CosyVoice2 fine-tune ([arXiv:2610.29123](https://arxiv.org/abs/2610.29123)) are promising for emphasis/pause, but need tone tests.

**Code-switching and accent.** Singlish/Manglish mix English with Malay, Chinese/Hokkien and Tamil particles (`lah`, `lor`, `ah`, `leh`). Tiny-TTS treats en-my as one language; CS-FLEURS ([arXiv:2509.14161](https://arxiv.org/abs/2509.14161)) offers 113 code-switched pairs; Synth-Manglish is CC BY 4.0 synthetic data. The Singlish study ([arXiv:2607.23027](https://arxiv.org/abs/2607.23027)): zero-shot TTS prompted with Singlish reproduces timbre but flattens accent; fine-tuning Chatterbox/CosyVoice3 on 50 IMDA NSC speakers improved accent similarity on seen and held-out speakers.

**Cross-lingual and identity.** XEmoRAG transfers Chinese emotion to Thai with an LLM + RAG and controllable intensity, without parallel data ([IEEE 2026](https://ieeexplore.ieee.org/abstract/document/11434682)); ESD supplies parallel EN/ZH emotion. Realisation is still language-specific and tone/accent interfere: test a shared direction encoder with language-specific heads (train EN+ZH, test TA/MS/YUE/NAN) and report accent leakage. Tiny-TTS separates voice, language and style; we can separate voice-table rows from a shared direction vector. GRL, dual-CFG, identity losses and per-voice rows trade style for identity; measure ΔSECS and keep a neutral fallback.

## 5. What we can realistically train/adapt

1. **Style-table expansion (lowest risk).** Add per-voice rows for 6 emotions × 2 intensities + 2–4 event rows to the 32-d/16-d tables; keep the voice-file format and parser (Hokkien MV3 proved per-voice expansion). Start EN + Tamil (Rasa), then MS. Gate: SER ≥ 2× chance, ΔSECS ≤ 0.05 normalized, WER +≤1.5 points, human listening.
2. **Direction/tag encoder (0.5–1.5 M).** Typed spec {emotion, intensity, tags + position, rate, pitch range} → 16–32-d direction vector + 8–16-d tag embeddings; residuals on text-side duration/F0/energy predictors and decoder AdaIN/source-filter gains; CFG dropout 10–15%; identity loss; neutral branch retained. A 53/59-score mapping is a tiny MLP; free text is parsed at authoring time. Total ≤ 10 M.
3. **Events via tag tokens.** Add `<laugh>`, `<sigh>`, `<breath>`, `<cough>` to the phoneme vocabulary (Tiny-TTS's mechanism) with position/span embeddings and decoder gains; supervise from teacher tags filtered by an event classifier. Breath/sigh first; no positional control for Pocket initially.
4. **Pocket TTS in-context style (18.2 M first).** Same-speaker 3–10 s expressive vs neutral prompts; SER/SECS/WER; if prompt style leaks identity or is weak, add a 32–64-d style token or small LoRA. Our Phase-7 recipe (L4, ~22 min/1k steps on 2.32 h) makes this cheap; 6.9 M after 18.2 M.
5. **Tiny-TTS benchmark/teacher after licence clearance.** Use for Malay/Singlish/Manglish baselines, style/intensity/tag prototyping and interface replication; do not copy Gemini-derived weights/data into a commercial release until verified. Qwen3/CosyVoice3 (Apache-2.0) teach ZH/EN + dialects; Rasa teaches Tamil.
6. **DPO/GRPO after SFT, with measured rewards.** Emo-DPO, CosyVoice3's reward model and GRPO (M5/FlexiVoice) apply; LoRA/adapters + SER/SECS/WER/event/UTMOS rewards are affordable at 8 M, but Pocket's reward fine-tuning raised UTMOS .04–.06 while narrowing pitch range ~0.4 semitones on an internal model — guard with emotion/F0-range/identity checks. **Not realistic at 8 M:** free-text role-play design, novel-timbre editing, 163-tag events, cross-lingual emotion without per-language data; use design-then-clone (Qwen3-VD) and E5's typed-attribute lesson.

Neutral dominates training; expressive/event rows are deltas; filter teacher output with ASR/SER/SECS/human checks; cap style strength and keep a neutral fallback. Tiny-TTS: adding two Malaysian voices/languages raised English WER 3.55→4.08%; Malay/Manglish WER ~10.6/11.1% (recordings 9.4/10.0%).

## 6. Experiments to run alongside the multilingual work

- **E-D1 — teacher audit (per language).** 30–50 sentences × 6 emotions × 2 intensities + 4–6 tags; Qwen3/CosyVoice3 (ZH/EN), Tiny-TTS (MS/en-my), Rasa-trained (TA), CosyVoice3 dialect (YUE/NAN); SER/event classifier, ASR, SECS, listening. Gate: only audible, intelligible teachers; else stay neutral.
- **E-D2 — style rows.** EN + TA + MS, 2 voices, 50 held-out sentences; neutral vs +6×2 emotion rows; SER, ΔSECS, WER/CER, UTMOS, CMOS/EMOS.
- **E-D3 — direction ablation.** Text-side vs decoder vs both; typed vs free-text; CFG dropout 0/10/20%; train EN+ZH, test TA/MS; intensity Spearman; identity.
- **E-D4 — tone × emotion.** ZH/YUE/NAN neutral vs 6 emotions; F0-contour tone accuracy, native tone check, naive pitch vs residual; Hokkien research pilot; stop if tone error rises.
- **E-D5 — events.** 4–6 events × start/mid/end; tag vs tag+position vs tag+envelope; event F1, position, tagged WER, ΔSECS, tag-reading, human; breath/sigh first.
- **E-D6 — Pocket in-context style.** 7m/larger-baseline; neutral vs expressive same-speaker prompts; SER/SECS/WER; LoRA/style token if the prompt fails.
- **E-D7 — Singlish/Manglish + Tiny-TTS.** 50–100 sentences with per-span language tags; mixed CER across ASR + human; compare Tiny-TTS en-my, fine-tuned Chatterbox/CosyVoice3 and our G2P; audit Tiny-TTS (53 scores, tag voicing, licence); no claims without held-out code-switch data.

Evaluate with InstructTTSEval (APS/DSD/RP; EN/ZH, 1k each), [Breeze Voice Direction/Design](https://huggingface.co/datasets/BreezeBlue/TTS-Voice-Direction-Benchmark) (research only), [Seed-TTS](https://github.com/BytedanceSpeech/seed-tts-eval) (WER/SIM), NonverbalTTS (events), Rasa/EmoTa (Tamil), TextrolSpeech/SpeechCraft and ESD; plus MOS/CMOS/EMOS, ABX, SER, SECS, tone accuracy and native panels. Report judge/model/licence; no cross-judge or cross-encoder comparisons.

## 7. Honest limitations

Most emotion data is acted or synthetic; teacher pairs add bias. No clean open emotion corpora exist for Cantonese, Hokkien, Malay or Singlish/Manglish; Tamil has Rasa and small EmoTa. Tone × emotion, event realism and identity/style entanglement remain unsolved; Tiny-TTS's voiced rates and E5's held-out phrasing result are the warnings. Licences constrain reuse: Tiny-TTS undeclared/Gemini-sourced, EARS/Expresso/NonverbalTTS mixed, ESD research-only, SpeechCraft/TextrolSpeech research-oriented, Breeze/OmniVoice/Fish/Spark/F5 non-commercial. No standard intensity metric; LLM judges vary; E5 audio evaluation was never completed.
