# Phase-7 — our own fine-tuned Pocket TTS 7m on LCV

**Status:** 2026-12-16. **We trained our own real-cloning checkpoint** by
fine-tuning the official Pocket TTS 7m model on our LCV train readers. It clones
real speakers and the user's voice at roughly official-model quality — but it
does **not** beat the official model, and it is a fine-tune from pretrained
weights, **not trained from scratch**. See [PHASE6_POCKET_TTS.md](PHASE6_POCKET_TTS.md)
and [LITERATURE_REVIEW_REAL_CLONING.md](LITERATURE_REVIEW_REAL_CLONING.md).

## 1. What was trained

- **Base:** official Kyutai Pocket TTS `english_7m_2026-10` (6.9M flow-LM+decoder;
  16.6M total params incl. Mimi; 64 MB fp32; MIT code, CC-BY-4.0 gated weights).
- **Data:** our LCV train split — **628 rows / 449 train readers / 2.32 h**
  CC0 LibriVox character speech; reader-disjoint valid = 132 rows / 96 readers.
  Manifests built by `scripts/build_pocket_lcv_manifest.py`: each row is
  `anchor.wav` + target transcript + word timings reconstructed from the stored
  per-character frame durations (proportional fallback where the G2P re-run
  differed); Pocket TTS randomly cuts a ≤5 s voice prompt at a word boundary and
  trains on the rest. No user voice and no LCV test readers in training.
- **Recipe:** fine-tune with the drifting objective (`temp 10`, `temp_loss_weight
  1`, `num_neg 64`), AdamW lr 5e-5, warmup 100, constant, wd 0, max_norm 3,
  batch 8 × grad_accum 8 = effective 64, **1000 steps**, validation/checkpoint
  every 250, on one Modal L4 (24 GB); ~1 min latent precompute + ~22 min
  training + validation.
- **Configs/code:** `configs/pocket_ours_7m.yaml`, `configs/pocket_model_7m.yaml`;
  `scripts/build_pocket_lcv_manifest.py`; Modal stage `pocket_ours_train`.
  Two container-specific patches were needed in the upstream training code
  (not committed upstream): keep the drifting sampler head when
  `start_from_pretrained` (builders otherwise reinitialises it for
  `num_time_conds != 2`), and disable torch.compile/Muon compile (the image's
  Triton could not build the CUDA driver stub). AdamW avoided the Muon compile.
- **Checkpoint:** best validation at **step 250** (valid loss 1.1177; step 500
  1.1212, 750 1.1215, 1000 1.1491 — overfitting after 250). Saved as
  `/data/runs/pocket_ours_7m/checkpoint_00000250.pt`; exported step-250
  `model.safetensors` kept at `local_pocket_weights/ours7m_s250/` (64 MB,
  **not published**). Training log `results/pocket_ours_7m.log`.

## 2. Evaluation: ours vs official (same harness)

| Model | LCV ECAPA / norm | LCV WavLM norm | Real ECAPA / norm | Real WavLM norm | User ECAPA / norm | LCV WER / UTMOS22 | 2086 WER / UTMOS22 | User WER / UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase-2 base (our 8M ONNX, no cloning) | .095 / .015 | .429 | .133 / .002 | .587 | −.038 / −.152 | 1.38% / 4.335 | 1.14% / 4.418 | 0.86% / 4.361 |
| Official Pocket TTS 7m | .459 / .531 | .873 | .548 / .821 | .989 | .282 / .415 | 5.75% / 4.181 | 4.29% / 4.312 | 5.43% / 4.215 |
| **Ours 7m-LCV (step 250)** | **.451 / .521** | **.887** | **.520 / .768** | **.985** | **.277 / .406** | **5.98% / 4.124** | **4.00% / 4.222** | **5.14% / 4.187** |
| Official Pocket TTS larger-baseline | .487 / .570 | .900 | .561 / .852 | 1.024 | .336 / .510 | 6.32% / 4.197 | 5.43% / 4.315 | 5.14% / 4.042 |

- Our checkpoint **does clone**: LCV ECAPA .451 (normalized .521 vs base .015),
  real macro .520 (normalized .768 vs base .002), user .277 (normalized .406 vs
  base −.038); all 8 held-out LibriTTS/extra speakers clone.
- It is **comparable to official 7m but not better**: slightly lower ECAPA
  identity on LCV/real/user, slightly higher LCV WavLM norm, and small WER
  improvements on real speakers (2086 4.00% vs 4.29%; user 5.14% vs 5.43%) with
  slightly lower UTMOS (2086 4.222 vs 4.312; LCV 4.124 vs 4.181).
- Fine-tuning on 2.32 h LCV did not improve the base model; it mostly adapted
  toward LCV character speech. Larger Pocket baseline (historical) remains the best identity model
  (user .336 / ≈.563 with 15 s ref) and is still the recommended cloning model.
- User's own voice with our checkpoint: ECAPA .277 (normalized .406), WavLM
  .838, WER 5.14%, UTMOS22 4.187 — private clips in
  `samples/private_voice/ours7m_s250/` (not published).

## 3. Honest scope

- This is **our own trained checkpoint**, but it is a **fine-tune of the
  open Pocket TTS 7m weights**, not a from-scratch model. The official recipe
  needs ~400k steps at effective batch 64 on 2000 h HiFiTTS-2 (Kyutai: ~17.5 h
  on one H100, ~10.7 h on 8×H100 for 400k steps; our one-L4 run would take
  days). A from-scratch 7m on LCV's 2.32 h would not produce intelligible
  speech.
- We did **not** fine-tune larger-baseline or 2m; larger-baseline is the best identity model but larger
  (107 MB fp32). Our 7m-LCV is 64 MB fp32 and 16.6M total params — still not
  the 8–12M/≤15 MB ONNX target.
- Checkpoint is **not published**: it is a derivative of gated CC-BY-4.0
  Pocket TTS weights; redistribution terms need review. The training code,
  configs, data recipe and metrics are published; the checkpoint stays local/
  private for now.
- No per-speaker fine-tuning or inference-time optimisation: one global
  multi-speaker fine-tune, then one-reference prompting.

## 4. Next steps

1. Fine-tune on much more data (**HiFiTTS-2 200 h**, LibriTTS-R 245 h) with 5–20k
   steps to beat the official small models; evaluate LCV/VCTK/user with WER,
   UTMOS, ECAPA.
2. Or train from scratch / distill to an 8–12M ONNX architecture; the current
   winning recipe is in-context continuous-latent flow matching, not our 32+16-d
   style/source-filter model.
3. Fine-tune larger-baseline for best identity, or 2m for the smallest (~11.7M total) model;
   evaluate quantization/ONNX export for ≤15 MB.
4. License review before releasing any Pocket TTS derivative weights.

## 5. Artifacts

- Configs: `configs/pocket_model_7m.yaml`, `configs/pocket_ours_7m.yaml`;
  `scripts/build_pocket_lcv_manifest.py`; Modal `pocket_ours_train`.
- Log: `results/pocket_ours_7m.log`; reports:
  `results/eval_pocket_ours7m_s250_report.json`,
  `results/lcv_audio_metrics_ours7m_s250.json`,
  `results/real_audio_metrics_ours7m_s250.json`; evidence copy under
  `results/evidence/pocket_ours/`.
- Checkpoint: `/data/runs/pocket_ours_7m/checkpoint_00000250.pt` (private);
  local exported step-250 weights `local_pocket_weights/ours7m_s250/` (private).
- Demo: `samples/pocket_tts/ours7m_lcv_clone_mrs_jones.wav` (ours; CC0
  reference); private user clips `samples/private_voice/ours7m_s250/`.
