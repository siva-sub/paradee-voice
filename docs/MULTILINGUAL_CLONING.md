# Multilingual zero-shot cloning — IPA + tone, new phoneme tokenizer (Thai-7M recipe)

**Goal (user):** fine-tune for multilingual cloning, **Chinese cloning included** (Mandarin + Cantonese), plus Tamil, Malay, English; compact 7m; zero-shot from a reference; echo-safe; honest about limits. **Follow-up:** use **IPA + tone** (like our Paradee G2P and FireH2O's Thai 7M), not ASCII romanisation.

## 1. What the Thai 7M did (checked)

[FireH2O/MrJMThaiTTS_CT-7M](https://huggingface.co/FireH2O/MrJMThaiTTS_CT-7M):
- Reads **IPA phonemes with tones** (front-end Thai→IPA included), not Thai script.
- Uses a **phoneme SentencePiece tokenizer** (`tokenizer.json`, 512 pieces), not the English tokenizer.
- Pocket `finetune_language` recipe: **reset text embedding**, new tokenizer path, **lr 2e-4**, constant schedule.
- Trained from a **Thai teacher** on ~293 h (Som 11.8 h + Porjai 250 h + THAI SER 31.4 h): 24-layer teacher 250k steps; backbone cut to 8 layers ×224 (45k steps); 7M sampling head 100k steps; Kyutai's 2.6M decoder.
- Voice similarity: weak on short refs (.38), strong on long clean refs (.94); naturalness lower than teacher (UTMOS 3.2 vs 3.5).
- Lesson: **phoneme front-end + phoneme tokenizer + text-embedding reset + enough data/steps/teacher**. Fine-tuning an English model for 500 steps on 1.3 h/language is not enough.

## 2. Our first (ASCII) attempt — negative

FLEURS (CC-BY-4.0) + LCV, 500 rows/language (1.3–1.4 h each; 7.1 h total), ASCII romanisation (ITRANS/pinyin/Jyutping), English tokenizer, 500 steps from our 7m-LCV:
- Mandarin/Tamil/Cantonese ASR CER **1.00** (not recognisable); Malay WER .86; English WER .40 (base .34); real UTMOS 1.6–2.4 (base 2.3–2.9).
- Failure mode: English tokenizer + ASCII phonemes + too little data/steps; English degraded. Not adopted; kept as a negative control.

## 3. IPA + tone approach (this run)

- **G2P front-end** (`scripts/g2p_multilingual.py`, IPA+tone):
  - **Tamil** (our Paradee Tamil contrasts, rule-based, verified): ழ → `ɻ`, ழா → `ɻaː`, ள → `ɭ`, ல → `l`, ன → `n`, ந → `n̪`, ண → `ɳ`, ற → `r`, ர → `ɾ`, தமிழ் → `t̪ɐmiɻ`, வணக்கம் → `ʋɐɳɐkkɐm`, மழை → `mɐɻai`, நன்றி → `n̪ɐnri`, ஆறு → `aːru`.
  - **Malay**: our Paradee Malay G2P (`ms_g2p.py`) IPA (stress removed): `səlamat paɡi apa xabar`; ŋ/ɲ/ʃ/x/ɣ/tʃ/dʒ preserved.
  - **Mandarin**: Hanyu Pinyin → IPA + tone digits (pypinyin): 你好 → `ni3 xɑʊ3`; 女 → `ny3`; 绿 → `ly4`; 学 → `ɕue2`.
  - **Cantonese**: Jyutping → IPA + tone digits (pycantonese): 你好 → `nei5 hou2`; 世界 → `sɐi3 kaːi3`.
  - **English**: orthographic (base English front-end), code-switch Latin kept.
  - Hokkien: not in FLEURS; our Hokkien G2P (IPA+tone) exists but no multi-speaker corpus in this run → next. Singlish/Manglish: no consented TTS corpus → not trained.
- **Data**: FLEURS train (CC-BY-4.0) + LCV (CC0): **6721 rows / ~19 h**: Tamil 1481 (4.26 h), Malay 1500 (4.34 h), Mandarin 1500 (3.88 h), Cantonese 1212 (3.48 h), English 1028 (LCV 628 + FLEURS 400; 3.3 h). Valid 282; eval 100 (20 FLEURS test speakers/language).
- **Tokenizer:** SentencePiece unigram **vocab 1024** trained on IPA transcripts (`scripts/train_phoneme_tokenizer.py`; identity normalisation, byte fallback, split digits).
- **Model:** init from our published 7m-LCV; new model config with `n_bins=1024`, new tokenizer; **`reset_text_embedding: true`**; lr **2e-4**, warmup 500, 1500 steps, batch 8×8; flow/drifting objective same; run `/data/runs/pocket_multi_ipa_7m`.
- **Eval:** FLEURS test: ref = first utterance, target = second utterance, 20 speakers/language; IPA target; ASR Whisper large-v3 → CER (zh/yue/ta) / WER (ms/en); ECAPA/WavLM to ref; UTMOS22/v2.

## 4. Results — honest negative at 500–1000 steps

**Baseline / earlier runs (Whisper large-v3, FLEURS test 20 speakers/lang):**

| Run | Mandarin CER | Cantonese CER | Tamil CER | Malay WER | English WER | Real UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|
| English 7m-LCV, ASCII front-end | 1.00 | 1.00 | 1.00 | .893 | .340 | 2.35–2.92 |
| ASCII multilingual s500 (500 steps, English tokenizer) | 1.00 | 1.00 | 1.00 | .860 | .403 | 1.56–2.37 |

**IPA+tone + new tokenizer (reset text embedding, lr 2e-4, 19 h, from our 7m-LCV):**
- s500: Tamil quick ASR = “I'm sorry / Thank you”; training continued.
- s1000: quick held-out check (3 speakers/language) Whisper heard: Mandarin → “City tour / Thank you / ありがとうございました”; English → “是的 是的 / Thank you”; Malay → “I felt like selber / Thank you / Remember, remember”. **Not intelligible in the target languages; not a usable multilingual cloner.** Training was stopped at 1000–1020 (valid loss 1.1041; 500: 1.1527).
- **Conclusion:** following the IPA+tone + tokenizer-reset recipe is necessary but **not sufficient**: the Thai 7M used a 24-layer teacher, ~293 h and 45k/100k-step pruning/distillation; gabrione's 24-layer IPA model used 15k steps on MLS/FLEURS/CV from the English 24-layer. A 7m English model with a fresh random text embedding cannot learn five languages from 19 h in 1000 steps. **We do not publish a multilingual checkpoint yet.** The listening page shows the raw step-1000 clips only for transparency.

**What would actually work (next):**
1. Extend the **gabrione 24-layer IPA teacher** (CC-BY-4.0, 14 languages, tokenizer 4000; byte fallback carries tone digits) with zh/yue/ta/ms + replay; stage training, keep best valid; 1–2k-step stages first.
2. Prune/distill to 7M per Thai recipe: teacher-answer cache → 8-layer×224 backbone (45k steps) → 7M head (100k steps) + Kyutai 2.6M decoder; days of L4 (not a simple cut).
3. Cheaper parallel: Chinese-only teacher (Kokoro-82M-v1.1-zh / FLEURS-zh + Cantonese teacher) → 7m distillation; Tamil from our Tamil teacher; Malay from our Malay G2P + teacher; then merge via IPA tokenizer.
4. Hokkien/Singlish: not covered; Hokkien G2P/corpus can be a later stage; Singlish needs consented TTS data.

## 5. Limits and next

- Even IPA+tone with 19 h and 1500 steps is far from Thai's 293 h + teacher; if Chinese/Tamil are still weak, the next step is **teacher distillation / much larger data** (Kokoro-82M-v1.1-zh for Mandarin; our Tamil/Hokkien teachers; FLEURS+Common Voice) and longer training, not another small fine-tune.
- Hokkien/Singlish are not covered by this run; Hokkien G2P exists; Singlish needs consented TTS data.
- Model is a research preview (FLEURS CC-BY-4.0 + LCV CC0 + Pocket CC-BY-4.0; no Breeze/18m); no 100M-class shipping.
- Echo gate still applies: clean 10–20 s references; output/ref UTMOS gates.

Links: [FireH2O Thai 7M](https://huggingface.co/FireH2O/MrJMThaiTTS_CT-7M) · [Pocket finetune_language.yaml](https://github.com/kyutai-labs/pocket-tts/blob/main/training/configs/finetune_language.yaml) · [FLEURS](https://huggingface.co/datasets/google/fleurs).

## 6. Adding Chinese/Tamil/Malay to gabrione's 24-layer IPA model, then pruning to 7M (Thai recipe)

**Question (user):** add zh/ta/ms to [gabrione/pocket-tts-phonemes-multilang](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang)
and then prune the backbone down to a small model like FireH2O's Thai 7M.

**Checked facts.**
- gabrione `eu14-s9-15000`: **24-layer** FlowLM (d_model 1024, 16 heads, flow depth 6/dim 512, tokenizer 4000 IPA pieces,
  byte fallback; `model.safetensors` 1.34 GB) + Mimi; 14 languages (it/es/fr/de/en/nl/pt/pl/cs/ru/tr/et/hi/ko); trained
  15 000 steps, batch 32, bf16, LSD; **no zh/yue/ta/ms**; reads IPA words with espeak stress; recipe in
  `mynah-s2s/labs/phoneme_tts/` (MIT); CC-BY-4.0 weights; tokenizer byte fallback can carry tone digits without new vocab.
- Thai 7M (`MrJMThaiTTS_CT-7M`): teacher = 24-layer Thai model (250k steps + 12k); **cut backbone to 8 layers ×224,
  2 KV heads, rank-64 text table** (45k steps per stage from teacher's saved answers on 1.44M clips); new 7M sampling
  head (100k steps); Kyutai's 2.6M decoder; 293 h data; not a simple weight prune.

**Plan (staged, feasible but multi-GPU-hour/day):**
1. **Extend teacher:** fine-tune the 24-layer gabrione weights with a new stage on IPA zh/yue/ta/ms + replay of the 14
   languages (FLEURS/MLS/Common Voice; keep best checkpoint; no text-table reset since same IPA tokenizer; tone digits
   via byte fallback; stress/tone consistent with front-end). Data: our `multi_ipa` FLEURS manifest (~19 h) + replay.
   Eval: FLEURS test per language, native-voice refs, CER/WER + ECAPA/WavLM/UTMOS.
2. **Prune/distill to 7M:** build teacher-answer cache (teacher latents for target clips, millions of clips) → train
   8-layer×224 student (45k steps, teacher answers) → 7M one-step head (100k steps) + Kyutai 2.6M decoder → shallow
   fine-tune; evaluate vs teacher and our 7m. Compute: 24-layer training ~5–10× slower than our 7m runs; teacher-answer
   generation + 45k/100k steps ≈ days on one L4; prune is **not** a one-shot weight cut.
3. **Cheaper parallel path (running):** our 7m-LCV + new IPA tokenizer (1024), reset text embedding, lr 2e-4, 19 h,
   1500 steps; if it gets Chinese/Tamil/Malay intelligible and voice-matched, it is the compact shipping candidate;
   if not, the teacher→prune path is the way to get Thai-style quality.
4. **Cantonese/Hokkien:** FLEURS yue included; Hokkien not in FLEURS — our Hokkien G2P/corpus can be a later stage;
   Singlish still needs consented TTS data.
