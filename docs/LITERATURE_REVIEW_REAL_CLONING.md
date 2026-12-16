# Literature review: making a small offline zero-shot cloner work on real speakers

**Scope.** Paradee Voice: 8M Kokoro-distilled model, source-filter decoder, 32-d text + 16-d decoder style; anchor .676, normalized ~.015; Phases 4–5 real fine-tuning WER 46–153%. 16 Dec 2026; check licences.

## Bottom line

1. **No peer-reviewed 8–12M system surveyed clones real speakers with this interface.** Only Kyutai's Pocket TTS small models (18.2M/6.9M/1.9M, distilled from a 100M in-context teacher on ~2,000 h) clone at sub-20M, from an audio prompt with no reference transcript ([README](https://github.com/kyutai-labs/pocket-tts), [blog](https://kyutai.org/blog/2026-10-20-pocket-tts-small/)). Peers: ZipVoice 123M, M5-TTS 50M LM + codec, StyleTTS 2 ≈90M, VALL-E ≈150M/stage; trained on 245 h–6.1M h.
2. **The failure is best explained by (c) the 32+16-d style interface and (d) the source-filter decoder**; (a) data/pairing and (b) alignment/F0–N teacher forcing are enablers: oracle styles reach only .47 real/.27 user vs .676 anchor; 449 readers × one clip did not help; real-audio decoder fine-tuning destroys WER while dev mel improves.
3. What works: **128–512-d reference conditioning injected broadly (FiLM/AdaIN/global) or kept as an in-context audio prefix**, an identity objective (SCL or speaker-similarity RL), **multi-utterance** real speakers, and an end-to-end flow/VITS/GAN/codec decoder.
4. **Best next dataset: LibriTTS-R** (CC BY 4.0; 585 h, 2,456 speakers; train-clean-100+360 = 245 h/1,151 speakers; test-clean 39 spk/8.56 h; multi-utterance). Add VCTK and LCV (acted eval only).
5. **Highest-chance next step:** benchmark Pocket TTS 18.2M/6.9M on your real eval; if it clones, port/distil its in-context flow-matching recipe to 8–12M on LibriTTS-R + MLS/HiFiTTS-2, or rebuild a tiny flow/VITS model with 192–512-d FiLM and SCL. Stop investing in the frozen mapper.

## 1. Method survey

| Method | Params / data | Conditioning | Identity loss | Takeaway |
|---|---|---|---|---|
| [YourTTS](https://ar5iv.labs.arxiv.org/html/2112.02418) (2022) | VITS + H/ASP 512-d; VCTK 44 h + LibriTTS 1,151 spk/245 h | 512-d in **all** flow layers, posterior encoder, vocoder, predictors | SCL: cosine(gen, GT), α=9 | SCL helps SECS (.761→.778; .856 with 1,151 spk) but can copy channel noise. |
| [SC-GlowTTS](https://ar5iv.labs.arxiv.org/html/2104.05557) (2021) | GlowTTS + 256-d encoder on ~25k spk; VCTK | 256-d in all 12 flow blocks + duration predictor | none | Encoder scale matters; 11 train speakers + LJSpeech pretrain .771; full VCTK .805 with TTS-finetuned HiFi-GAN. |
| [Attentron](https://ar5iv.labs.arxiv.org/html/2005.08484) (2020) | Tacotron 2 + WaveRNN; VCTK 98 spk | 256-d global + 256-d **variable-length** attention embedding; 1–8 refs | none | 1→8 refs: SECS .731→.788; global-only .751. Single global vectors are weaker. |
| [Meta-TTS](https://ar5iv.labs.arxiv.org/html/2111.04040) (2022) | FastSpeech 2; LibriTTS train-clean-100 (247 spk/54 h); 5-shot | embedding table + MAML | MAML | 10-step adaptation beats speaker encoding; jointly trained encoder overfits; 8,371-spk external encoder needed. Adaptation is disallowed here. |
| [StyleTTS 2](https://arxiv.org/html/2306.07691v1) (2023) | ≈90M inference (148–191M total); LibriTTS 245 h/1,151 spk | ~256-d reference style + diffusion; 3 s ref; **no external speaker encoder** | WavLM SLM discriminator + mel/adv; no SCL | Zero-shot LibriTTS MOS-S 4.03 vs GT 4.35; YourTTS 2.42. Better naturalness than VALL-E, slightly worse similarity; GAN waveform decoder with AdaIN at every block. |
| [VALL-E](https://ar5iv.labs.arxiv.org/html/2301.02111) (2023) | ≈150M/stage; LibriLight 60k h, ~7k spk | 3 s codec prompt + transcript; **no encoder** | codec-LM infilling | SPK .580 vs YourTTS .337; WER 5.9% vs 7.7%. |
| [ZipVoice](https://ar5iv.labs.arxiv.org/html/2506.13053) (2025) | 123M; 100k h Emilia | audio prompt + transcript; infilling; flow matching | CFM + CFG + distillation | SIM-o .668, WER 1.64%, UTMOS 3.98; 4 NFE .657/1.51/4.05. Compact-SOTA = 123M + 100k h. |
| [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) / [CALM](https://ar5iv.labs.arxiv.org/html/2509.06926) (2026) | 100M; **18.2M/6.9M/1.9M** (decoder incl.); 2,000 h HiFiTTS-2 (~5k spk) | **in-context audio prompt** (KV-cache voice state); no reference transcript; 80 ms latents; flow head; Mimi codec | consistency/flow; CFG; reward variants | 24→6-layer distillation; 18.2M matches previous quality; 1.9M still clones. No per-size similarity table. **Only sub-50M cloning evidence.** |
| [M5-TTS](https://arxiv.org/html/2611.10162v1) (2026) | 50M LM + 16-codebook codec (12.5 Hz); ~400k h + 65k h CPT | reference audio tokens | GRPO: speaker-sim + pause + CER | 50M LM, but 400k h + separate codec; CPU streaming. |
| [ZONOS3-Mini](https://arxiv.org/abs/2611.16525) (2026) | 886M total/100M active MoE + 1.99B codec; 6.1M h | codec prefix or **192-d MECT-B2 embedding** (SphereFace2) | DPO/GRPO on WER + similarity | Embedding beats raw prefix on similarity (81.2 vs 69.8); huge encoder/data + RL, not small. |
| [KaniTTS-2](https://github.com/nineninesix-ai/kani-tts-2) (2026) | 400M LFM2 LM + NanoCodec; ~215k h Emolia | 128-d WavLM embedding | LM next-token | Global 128-d embedding clones at 400M + large data. |

Diffusion variants ([Grad-TTS](https://arxiv.org/html/2105.06337v1); [U-Style](https://dlnext.acm.org/doi/10.1109/TASLP.2024.3453606)) make diffusion viable; zero-shot still comes from speaker/style encoders. [Supertonic](https://huggingface.co/Supertone/supertonic-3/discussions/10) (66–99M), [Kitten TTS](https://huggingface.co/KittenML/kitten-tts-mini-0.8) (15–80M) and [LFM2-Audio](https://www.liquid.ai/blog/lfm2-audio-an-end-to-end-audio-foundation-model) (1.5B) are fixed-voice or too large: small fixed-voice TTS is solved at 66–99M; open cloning is not.

## 2. What drives zero-shot similarity

- **Conditioning width and breadth.** 128–512-d embeddings injected at many layers (YourTTS 512-d; SC-GlowTTS 256-d; ZONOS3 192-d; KaniTTS 128-d), frame-level reference attention (Attentron), or full reference prefixes (VALL-E, ZipVoice, Pocket TTS); Attentron's global-only ablation and your 16-d oracle ceiling agree.
- **Encoder trained at speaker scale, independently of TTS.** SC-GlowTTS ~25k spk; Meta-TTS 8,371 external spk (joint training overfit); ZONOS3 6.1M h. Don't rely on a 0.58M encoder trained on TTS speakers.
- **Explicit identity objective.** SCL is cheap (YourTTS); speaker-similarity RL/GRPO is frontier practice (M5-TTS, ZONOS3); in-context reconstruction forces reference use. SCL alone can copy channel noise.
- **Multi-utterance, many-speaker, real data.** 11 VCTK speakers work in-domain; cross-domain needed 1,151 LibriTTS speakers (YourTTS), 245 h/1,151 spk (StyleTTS 2), 2,000 h (Pocket TTS), 60k–6.1M h (VALL-E/M5/ZONOS3). LCV's one clip per reader means pairs share recording/prosody.
- **A decoder that fits real speech:** VITS/flow/GAN/codec; 1→8 refs helps (Attentron); KaniTTS recommends 10–20 s; 3 s is minimum (VALL-E/StyleTTS 2).

## 3. Diagnosis: why Paradee fails

**Ranked: (c) ≈ (d) > (a) > (b).**

- **(c) 32+16-d is a hard identity bottleneck.** Oracle styles reach only .47 real/.27 user vs .676 anchor; no mapper can beat its oracle. A 16-d constant cannot carry timbre; literature uses 128–512-d + per-layer injection or a reference prefix.
- **(d) The 1M-param source-filter decoder cannot reconstruct real speech.** Real fine-tuning improves dev mel (3.65→1.81) yet gives WER ~100%; failures at 15 and 449 speakers rule out "just more data". It was trained on the Kokoro synthetic manifold with teacher-forced F0/N.
- **(a) Data/pairing contributed but is insufficient.** Phase 5's 449 readers × one clip gave no gain; LCV pairs share recording/delivery, teaching channel/prosody. LibriTTS-R multi-utterance pairs are needed. But SC-GlowTTS/Attentron clone in-domain with ~100 speakers, and YourTTS's 1,151-speaker gain is modest (.778→.856), so data alone would not lift the oracle ceiling.
- **(b) Alignment/F0–N teacher forcing contributes to WER collapse, not the root cause.** Real F0 RMSE 89–117 Hz and N loss 3.5–4.1 mean teacher-forced targets are unreproducible at inference. StyleTTS 2 predicts pitch/energy with learned alignment; ZipVoice avoids explicit alignment via average upsampling + infilling; VALL-E uses forced phoneme alignments for its codec LM; Pocket TTS aligns transcripts for training, then prompts in-context. Exact MFA/CTC alignment is hygiene, not a cloning fix.
- **Also:** compact 0.58M encoder + synthetic-only prior; first move in the literature is an independently pre-trained 128–512-d encoder.

## 4. Datasets

| Dataset | Size / speakers | Structure / licence | Role |
|---|---|---|---|
| [LibriTTS-R](https://www.openslr.org/141/) | 585 h; 2,456 spk; c100 247/54 h, c360 904/191 h, other500 1,160/310 h; test-clean 39/8.56 h | multi-utterance read audiobooks; CC BY 4.0 | **Primary train + eval** |
| [VCTK](https://huggingface.co/datasets/vt57299/vctk) | 44 h; 110 spk (~400 utts each) | multi-utterance; CC BY 4.0; 11 unseen test spk | Cross-domain test |
| [LCV](https://huggingface.co/datasets/RPGForgeAI/librivox-character-voices) | 18.8 h; 3,713 voices; 761 readers | **one 5–30 s clip per voice**; CC0/CC-BY 4.0 | Acted eval only |
| [LibriLight](https://github.com/facebookresearch/libri-light) | 60k h; ~7k spk | unlabeled LibriVox; ASR/alignment needed | Scale-up later |
| [MLS](https://www.openslr.org/94/) | 44.7k h English; 5,490 train spk | read audiobooks; CC BY 4.0 | Scale-up (English) |
| [HiFiTTS-2](https://huggingface.co/datasets/nvidia/hifitts-2) | 36.7k h @22 kHz/31.7k h @44 kHz; ~5k spk | LibriVox; CC BY 4.0 | High-bandwidth scale-up |
| [Emilia](https://arxiv.org/abs/2501.15907) | 101k h; Emilia-Large >216k h; 6 languages | in-the-wild; Emilia CC BY-NC 4.0, YODAS CC BY | Large-scale in-the-wild (NC) |
| [EARS](https://github.com/facebookresearch/ears_dataset) / [Expresso](https://huggingface.co/datasets/Zackh/expresso-contextual) | 100 h/107 spk; 40 h/4 spk | monologues/expressive; CC BY-NC 4.0 | Expressive/quality eval only |

**Recommendation.** Start with LibriTTS-R train-clean-100+360 (245 h, 1,151 speakers), speaker-disjoint test-clean (39 spk, ~13 min each) and dev-clean; build **1–4 reference clips (3–10 s) plus a target utterance from different utterances (ideally different chapters)** per speaker. Add VCTK and LCV for cross-domain/acted voices. Scale to 585 h/2,456 spk, then MLS English or HiFiTTS-2 if the first gate passes. LCV's one-clip-per-reader design rules it out as the main corpus. Use MFA or a CTC aligner (not Whisper word timestamps + uniform allocation); never teacher-force noisy F0/N at inference.

## 5. What to try next (ranked by chance × cost)

| Rank | Option | Chance / cost | Concrete recommendation |
|---|---|---|---|
| 1 | **(iii)+(v): tiny end-to-end flow/VITS + distillation** | Medium-high / High | Benchmark [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) 18.2M/6.9M on your ECAPA/WER/UTMOS harness (60 LCV + 6 LibriTTS). If it clones, adapt its recipe: 6-layer in-context backbone, 80 ms latents, flow head, **audio-prefix/KV-cache reference (no transcript)**, 8–12M total; train/distil from Pocket TTS 100M (CC-BY-4.0) or [Qwen3-TTS-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)/[CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B) (Apache-2.0) on LibriTTS-R + MLS/HiFiTTS-2. |
| 2 | **(iv): LibriTTS-R multi-utterance pairs + exact alignment** | Medium alone / Low-medium | Build the 245 h pair corpus first; speaker-disjoint splits; 1–4 refs; MFA/CTC; robust F0/energy targets; multi-ref training; hold out VCTK/LCV. Prerequisite for ranks 1/3. |
| 3 | **(ii): FiLM/cross-attention in a rebuilt decoder** | Low-medium / Medium | Diagnostic if keeping the base: unfreeze decoder, inject 192–512-d ECAPA/H-ASP via FiLM/AdaIN in every block + cross-attention to reference mel frames; train end-to-end with mel+MPD/MRD+SCL, CFG dropout, synthetic replay; gate on WER/UTMOS. Expect the source-filter head to cap it. |
| 4 | **(i): frozen base + residual mapper + SCL** | Low / Low | **Do not pursue as main path.** Oracle ceiling (.47/.27) and LCV one-clip pairs cap it; at most a one-day check with ECAPA + LibriTTS-R pairs. |

**Architecture/loss.** Phoneme encoder + duration predictor (MAS or MFA/CTC); flow-matching/VITS-style decoder with AdaIN/FiLM at every block; frozen 192–512-d ECAPA/H-ASP/WavLM encoder (distilled to 0.6–1.5M, 128–256-d); 1–4 refs, CFG dropout 10%, optional in-context prefix; mel L1 + MPD/MRD + feature matching + SCL (α≈1–9) + optional GRPO speaker-similarity/WER reward; no teacher-forced real F0/N; 24 kHz. Gates: unseen-speaker ECAPA normalized ≥0.30 and WER ≤3% on LibriTTS-R test-clean; then ≥0.50 and UTMOS ≥4.0; then cross-domain VCTK/LCV and user voice.

**Caveat.** If Pocket TTS 18.2M/6.9M shows no identity movement on your harness, 8–12M cloning is unsupported by current public evidence; prefer an larger-baseline-class package or reframe around fixed voices/voice design plus an optional larger cloning model.
