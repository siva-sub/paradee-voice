# Multilingual IPA teacher extension + prune to 7M — run report (honest negative)

> **Experiment concluded (2026-12-17 SGT).** After listening, the user's assessment is that **Tamil — and the other languages — are broken in both the 24L teacher and the pruned 7M student**. Neither model is usable as a multilingual cloner; training/evaluation was wound down and Modal apps were stopped. The artifacts remain published only as a negative record. **Do not use for cloning.**


**Goal:** extend `gabrione/pocket-tts-phonemes-multilang` (24-layer, 336M, IPA tokenizer 4000) with Mandarin,
Cantonese, Tamil and Malay, then prune/distill it to a compact ~7M zero-shot cloner following the Thai 7M recipe;
evaluate per language; publish the compact model, samples, metrics and an honest report. No 18m baseline, no
100M-class shipping.

**Bottom line:** the **teacher extension is partial** — Tamil is phonetically close, Malay partly works,
Mandarin/Cantonese are not learned yet. The **pruned 7M student fails** (outputs collapse to “Thank you”/English;
CER 1.0 for cmn/yue/ta; WER 1.00–1.01; ECAPA .01–.03). Both are published as research artifacts; **neither should be
used as a multilingual cloner**. This is expected from the compute/data available: the Thai 7M used ~293 h and a
45k-step teacher-answer backbone distillation + 100k-step head; gabrione used 15k steps on MLS/FLEURS/Common Voice;
we used 19 h, 2000 teacher steps and 2000 ordinary fine-tune steps after an aggressive PCA prune.

> **Teardown (2026-12-17):** all Modal Volumes were deleted and all Modal apps are stopped (0 running containers). Modal bills Volumes at $0.09/GiB-month after the included 1 TiB/month (per modal.com/pricing, checked 2026-12-17); stopped apps/containers do not accrue compute. Published artifacts remain on Hugging Face and GitHub; only Modal storage was removed.

## 1. Teacher extension (24-layer)

- **Base:** `gabrione/pocket-tts-phonemes-multilang` (`eu14-s9-15000`), CC-BY-4.0; 24-layer FlowLM (d_model 1024,
  16 heads, flow depth 6/dim 512), IPA tokenizer 4000 (byte fallback; stress), Mimi; 336,067,970 params.
  It does **not** contain zh/yue/ta/ms. Recipe/notes: `mynah-s2s/labs/phoneme_tts` (MIT); Thai analogue:
  FireH2O/MrJMThaiTTS_CT-7M (phoneme tokenizer, IPA+tone, teacher→prune).
- **G2P:** `scripts/g2p_multilingual.py` (IPA+tone): Tamil rule-based Paradee contrasts (ழ ɻ, ழா ɻaː, ள ɭ, ல l,
  ன n, ந n̪, ண ɳ, ற r, ர ɾ; e.g. தமிழ் t̪ɐmiɻ, வணக்கம் ʋɐɳɐkkɐm); Malay `ms_g2p` IPA; Mandarin pinyin→IPA + **Chao
  tone letters** (1 ˥, 2 ˧˥, 3 ˨˩˦, 4 ˥˩, neutral ˧); Cantonese Jyutping→IPA + tone letters (1 ˥, 2 ˧˥, 3 ˧, 4 ˨˩,
  5 ˩˧, 6 ˨); English espeak IPA for replay. A first run used **tone digits**; the model read them as numbers
  (ASR “10, 2, 3, 2, 1, 0”), so we switched to tone letters before the 1000→2000 steps.
- **Data (`/data/runs/gabrione_ext_v2`):** 8909 train / 380 valid.
  - New: Malay 1500 (4.34 h), Mandarin 1500 (3.88 h), Tamil 1481 (4.26 h), Cantonese 1212 (3.48 h), from FLEURS
    (CC-BY-4.0) + LCV (CC0) via our IPA manifest.
  - Replay: 13 of gabrione's 14 languages from FLEURS validation (120 rows each; French espeak backend returned
    empty in our batch → 0 rows; fix pending), plus English replay 1776 rows (FLEURS + LCV, espeak IPA).
- **Training:** `configs/gabrione_24l_model.yaml`, `configs/pocket_gabrione_ext.yaml`; start_from_pretrained,
  no text reset, LSD flow, lr 1e-4, warmup 500, batch 8×8, L4 (~0.53 it/s). 0–500 with tone digits, resumed from
  checkpoint_500 to 1000 with tone letters, continued to 2000. Valid loss: .315 (500), .274 (1000), .243 (1500),
  .217 (2000).
- **Quick evaluation (15 held-out FLEURS test speakers, 20/lang eval set; 3/lang shown; Whisper large-v3):**

| lang | teacher s2000 | base gabrione 24L | note |
|---|---|---|---|
| Tamil | **CER .456** (Whisper tags Kannada/Telugu; transliterated to Tamil) | n/a (not trained) | phonetically close; e.g. target `இது வேதியியல் ... சிவப்பு முட்டைக்கோஸ் ... குறிகாட்டி ...` → `இதி வேதியார் ... ஜிவப்பு முதெகோ ... குரிகட்டி ...`; special sounds survive |
| Malay | **WER .746** (2/3 recognised Malay) | works (Indonesian ASR) | partial; one output “Thank you” |
| Mandarin | CER 1.00 | fails (base hears French/numbers) | not learned |
| Cantonese | CER .913 | n/a | not learned |
| English | WER .984 | **also fails on these FLEURS items** | FLEURS long targets are hard for both; not a clean forgetting measurement |

The teacher is a **24-layer 336M research model (not the compact ship)**; it is useful for Tamil/Malay partial
capability and as a distillation target. It is not a working Chinese/Cantonese cloner.

## 2. Prune to 7M (Pocket shrink + fine-tune; Thai-style PCA/width cut)

- **Residual covariance:** `training.scripts.residual_cov` on the teacher args/checkpoint (32 batches, EMA;
  79,688 tokens per layer, 49 norms).
- **Shrink:** `training.scripts.shrink_checkpoint --config configs/multi_ipa_student_7m.yaml --cov ... --ema`:
  kept teacher layers **[0, 1, 2, 3, 20, 21, 22, 23]** (bottom+top 4), cut d_model 1024→224 along PCA channels,
  16→2 KV heads, FFN narrowed, rank-64 IPA text table; `flow_net` (drifting), EOS and z_proj filled from our
  7m-LCV checkpoint; Mimi decoder (2.6M) from our 7m. Merged by `scripts/merge_pruned_student.py`:
  **16,611,666 params** (flow_lm 4,245,409 + Mimi 12,366,257 = 66 MB fp32), no shape mismatches.
- **Student training:** `configs/pocket_student_pruned_ft.yaml`; start_from_pretrained (pruned init), IPA tone
  data v2, drifting flow, lr 2e-4, batch 8×8, 2000 steps, L4 (~0.9 it/s); checkpoints at 500/1000/1500/2000.
  Valid flow loss ~1.10–1.13. (Our earlier PC/depth-distill plans did not apply: Pocket depth distillation
  regresses on teacher `z` and requires the same d_model; the 24L×1024→8L×224 width change needs teacher-answer
  distillation, which we did not have compute for.)
- **Evaluation (full 100 held-out FLEURS speakers, 20/lang, ref=utt0, target=utt1; clean refs; max_tokens=240):**

| lang | ASR CER/WER | ECAPA | WavLM | UTMOS22/UTMOSv2 |
|---|---|---|---|---|
| Mandarin | CER **1.00** | -.004 | .458 | 1.62 / 2.51 |
| Cantonese | CER **1.00** | .021 | .425 | 1.76 / 2.69 |
| Tamil | CER **1.00** | .032 | .363 | 1.73 / 2.40 |
| Malay | WER **1.00** | .026 | .350 | 1.63 / 2.59 |
| English | WER **1.01** | .011 | .615 | 2.06 / 2.16 |

  ASR hears “Thank you”/English/generic phrases for everything; the s1000 quick check already failed the same
  way. Identity is near zero and UTMOS22 is 1.62–2.06 (UTMOSv2 2.16–2.69), below our base 7m on FLEURS.
  **The compact student is not a usable cloner.** Full metrics: `results/final7m_score.json`.

## 3. What would actually be needed

1. **Chinese/Cantonese:** far more data (e.g. all FLEURS + Common Voice/AISHELL/Kokoro-zh teacher synthesis; tens to
   hundreds of hours) and a teacher trained for thousands of steps (gabrione 15k; Thai teacher 250k). Our 3.9 h /
   3.5 h and 2000 steps are not enough to learn the phonotactics/tone system through byte-fallback tone letters.
2. **Thai-style distillation:** teacher-answer cache over ≥1M clips; 8L×224 backbone trained ~45k steps on teacher
   answers; then 7M one-step head ~100k steps; Kyutai decoder; staged evaluation. This is days of L4/H100, not a
   2000-step fine-tune.
3. **Preserve the 14 teacher languages:** replay per language should be hours, not 120 rows (our English/FLEURS
   check was inconclusive because base also fails those items; use native-voice validation like gabrione's).
4. **UPB (`gabrione/pocket-tts-upb`, read fully):** a small phonetic-feature encoder (0.89M) over the frozen
   Mixed23 backbone; generation-0 only reaches sounds the backbone already has (Tamil retroflex test inconclusive),
   current UPB-native covers 7 languages (cs,en,hi,it,sw,xh,yo) with no zh/yue/ta/ms. It is a promising compositional
   front-end, **not** a shortcut to new languages or a 7M student.
5. **Hokkien/Singlish:** not covered by FLEURS; Hokkien G2P/corpus can be a later stage; Singlish needs consented
   TTS data.

## 4. Artifacts, licences, reproduction

- Teacher: `sivasub987/paradee-voice-multi-ipa-teacher-24l` (CC-BY-4.0; derived from gabrione CC-BY-4.0; base Kyutai
  Pocket TTS CC-BY-4.0/MIT; tokenizer gabrione; data FLEURS CC-BY-4.0 + LCV CC0). 336M, 24L — **research teacher,
  not the compact model**.
- Compact student: `sivasub987/paradee-voice-multi-ipa-7m` (CC-BY-4.0; 16.6M; research preview; fails as above).
- Listening samples: `samples/multi_ipa_final/index.html`; Space static
  `https://sivasub987-paradee-voice-demo.static.hf.space/samples/multi_ipa_final/index.html`.
- Code/configs: `scripts/g2p_multilingual.py`, `scripts/build_gabrione_replay.py`,
  `scripts/augment_gabrione_ext.py`, `scripts/merge_pruned_student.py`, `scripts/train_phoneme_tokenizer.py`;
  configs: `configs/gabrione_24l_model.yaml`, `configs/pocket_gabrione_ext.yaml`,
  `configs/multi_ipa_student_7m.yaml`, `configs/multi_ipa_pruned_model.yaml`,
  `configs/pocket_student_pruned_ft.yaml`; run logs: `results/gabrione_*`, `results/pruned_ft*`, `results/eval_*`,
  `results/final7m_*`.
- **Not used:** 18m baseline (none referenced), Breeze, 100M shipping, Pocket encoders depending on restrictive
  licences. **No 100M-class model is shipped as compact**; the 24L teacher is published only as a research artifact.
- Ethics: voice cloning requires consent; samples use public FLEURS test speakers; user voice states remain private.
