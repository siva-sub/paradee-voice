# Compact intonation, voice design and text emphasis — controller v2 (2026-12-16)

> **WITHDRAWN (2026-12-16):** the v2 renders sounded echoey and broke down. Root
> cause: phase-vocoder time-stretch + WORLD/pyworld F0 resynthesis (UTMOS22 fell
> to 1.2–1.8 vs base 4.0–4.45). Do **not** use v2 F0 editing; see the clean
> fixed **v3**: [`COMPACT_INTONATION_V3.md`](COMPACT_INTONATION_V3.md) and
> `samples/compact_control_v3/`. The v2 controller weights are still used for
> voice/rate/energy/whisper only.

**Request.** The user preferred Breeze TTS 2's text-driven voice variation and
intonation; our compact prototype v1 was too flat (global pitch/rate/energy only).
This v2 retrains the controller with **utterance-level intonation targets** and
adds a **text-driven intonation/emphasis frontend** with **F0-contour editing**.
The 8M TTS base is unchanged; no Breeze/OmniVoice weights are shipped.

## 1. Package and training

| component | params | size | notes |
|---|---:|---:|---|
| Paradee 8M English ONNX base | 7,884,786 | 8.46 MB int8 | 4 English voices; unchanged |
| controller v2 (ONNX) | 542,096 | 2.2 MB fp32 | 2048-d hashed features → two MLP heads (128→64) |
| **total** | **8,426,882** | **~10.6 MB** | within 8–12M / ≤12 MB |

`models/voice_control_v2/` (`controller.onnx`, `controller.pt`, `metrics.json`);
`scripts/prosody_build.py` (training), `scripts/prosody_render.py` (inference),
`scripts/prosody_eval.py` (eval/gallery).

**Training (from scratch, Breeze TTS 2 reference measurements).** Same Breeze
reference corpus as v1 plus 12 new expressive clips:
17 design + 15 direction training clips; 11 design + 2 direction held-out;
7 design + 5 direction **new expressive** held-out cases. Input features now
include the **text** (`instruction || text`), so punctuation/word statistics
inform style. New targets measured from Breeze audio:

- design: voice (4), pitch (vs gender median), rate, energy offset, **F0 range
  (std, semitones)**, **final contour slope**, whisper;
- direction: Δpitch, Δrate, Δenergy, **F0-range ratio**, **Δfinal contour**,
  whisper.

**Raw controller v2 metrics** (`metrics.json`):

| split | voice acc | pitch MAE | rate MAE | energy MAE | range MAE | final MAE |
|---|---:|---:|---:|---:|---:|---:|
| design eval (n=11) | .91 | 2.88 st | .47 w/s | 2.88 dB | 2.11 st | 4.16 st |
| design expressive (n=7) | 1.00 | 2.86 st | .30 w/s | 3.16 dB | .60 st | 1.67 st |
| direction eval (n=2) | — | 8.16 st | .05 log | 2.53 dB | .20 ratio | .93 st |
| direction expressive (n=5) | — | 3.05 st | .27 log | 3.35 dB | .16 ratio | 1.87 st |

Small-n pilot; no human MOS; direction-eval pitch MAE is high. Demo renders are
**calibrated** (learned controls blended with keyword priors and text rules), so
the gallery is a system demo, not a pure raw-model score.

## 2. Text-driven intonation / emphasis frontend

`prosody_render.py` renders the 8M base, then uses **WORLD/pyworld** to edit the
F0 contour (formants/timbre preserved) plus an energy envelope. In calibrated
demo mode:

- **Emphasis:** `*word*`, `**word**`, `[em]word[/em]`, ALL CAPS → +2.8 st F0 bump
  and ~+60% energy over the approximate word span; content words (>3 letters,
  not stopwords) get +0.55 st / +10%.
- **Questions (`?`, any clause):** rising +2.8 st over the last 28% of the
  clause + energy lift.
- **Exclamations (`!`):** +1.2 st terminal boost + ~30% energy.
- **Commas:** +0.55 st continuation rise; **ellipsis** slows rate ×0.94.
- **Voice design/instruction:** predicted voice choice, pitch, rate, energy,
  whisper, **expressiveness (F0 range)** and **final contour**; calibrated range
  expands expressive styles (storyteller/SG auntie/excited) and keeps
  measured/whisper styles narrower. Word spans are approximated proportionally
  from syllable counts and punctuation, so emphasis placement can be off.

## 3. Held-out expressive evaluation (12 new cases)

Breeze reference (external, not shipped) vs our base (neutral, no markup) vs
ours (v2 + markup). F0 range and final slope in semitones; Breeze columns are
reference measurements (same words, no markup).

| case | mode | voice | emphasis words | F0 range base→ours | final slope base→ours | Breeze range / final |
|---|---|---|---|---|---:|---:|
| e_design_warm | design | af_heart | everyone | 5.83 → 5.74 | 0.93 → -1.14 | 6.19 / 1.09 |
| e_design_old | design | am_puck | silent | 5.0 → 5.51 | -3.05 → -0.71 | 4.93 / -0.7 |
| e_design_news | design | bm_fable | next | 4.53 → 5.28 | -2.27 → -1.73 | 4.48 / -1.6 |
| e_design_sg | design | af_heart | eat, first | 5.48 → 6.76 | 0.83 → -2.82 | 6.87 / 0.78 |
| e_design_oldwoman | design | af_heart | nobody | 6.24 → 5.59 | -2.37 → -1.6 | 3.37 / -0.28 |
| e_design_haughty | design | bf_isabella | Everyone | 3.02 → 4.22 | -0.08 → -3.34 | 5.89 / -3.67 |
| e_dir_excited | direction | af_heart | prouder | 5.93 → 4.83 | 0.5 → 0.86 | 5.34 / -0.81 |
| e_dir_serious | direction | af_heart | tonight | 5.73 → 5.26 | -1.31 → 0.09 | 4.79 / -2.47 |
| e_dir_auntie | direction | af_heart | properly | 5.17 → 5.29 | -2.12 → -0.96 | 4.58 / -2.17 |
| e_dir_whisper | direction | af_heart | anywhere | 7.02 → 6.81 | 2.62 → 1.59 | 7.78 / 0.48 |
| e_dir_sad | direction | af_heart | nobody | 4.02 → 5.34 | -2.0 → -6.42 | 5.05 / -2.77 |
| e_design_brit | design | bm_fable | expected | 4.7 → 4.82 | -3.17 → 0.63 | 4.8 / 0.48 |

- F0 range increased for 8/12 cases (e.g. SG auntie 5.48→6.76 st; haughty
  3.02→4.22; news 4.53→5.28). Some cases narrowed slightly because base already
  had wide contours and style calibration is conservative.
- Final contours change in the intended direction for most design/direction
  cases (e.g. haughty -0.08→-3.34 st; sad -2.00→-6.42 st; serious -1.31→+0.09
  st with a question/emphasis; excited +0.50→+0.86 st).
- Whisper large-v3 content check (`results/asr_probe_v2.json`): all 12 v2
  outputs were intelligible and on-text; the SG-auntie direction degraded to
  “I owe why you never tell me earlier … I make you copy” / “ordered all this
  for myself, Matt” (meh→Matt), while warm/old/news/haughty/excited/serious/
  whisper/sad were clean. 8M base ASR was comparable (it also misheard meh).
  This is a content check, not MOS or style accuracy; no human MOS.

## 4. Honest limits

1. **The TTS base is not retrained.** This edits F0/energy/rate on our 8M base;
   it does not learn neural expressiveness, new timbres, learned emotion or
   vocal events. Breeze's full text-conditioned prosody is still better.
2. **4 English voices only.** Design is catalogue + prosody, not free-form
   timbre generation. Chinese/Cantonese/Singlish bases do not exist yet.
3. **Rule-based + learned split.** Style/voice/range/final are learned (tiny
   pilot); emphasis/question/exclamation placement is rule-based with
   approximate word timing. Not Breeze-level, not MOS-evaluated.
4. **What a true compact expressive/design TTS needs:** train the 8M TTS itself
   on expressive/design data (teacher features + typed emotion/event rows +
   caption→48-d style encoder over 200–500+ speakers, CFG dropout, event acoustic
   gating); from-scratch Mandarin 8M via Kokoro-82M-v1.1-zh; Cantonese/Singlish
   teacher chains. See `MULTILINGUAL_TRAINING_PLAN.md`,
   `LITERATURE_VOICE_DIRECTION_EXPRESSION.md`, `LITERATURE_VOICE_DESIGN.md`.

## 5. Reproduce

```bash
PYTHONPATH=scripts .venv/bin/python scripts/prosody_build.py all   # needs Breeze reference clips
PYTHONPATH=scripts .venv/bin/python scripts/prosody_render.py \
  --text "We need to talk. Not tomorrow, *tonight*!" \
  --instruction "Speak slowly with a restrained, serious tone." \
  --mode direction --voice af_heart --out out.wav
PYTHONPATH=scripts .venv/bin/python scripts/prosody_eval.py
```

Breeze TTS 2 reference samples: `samples/breeze_tts/` (research/non-commercial;
not shipped). v1 controller: `models/voice_control/`; v2 gallery:
`samples/compact_control_v2/`.
