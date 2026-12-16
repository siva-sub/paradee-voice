# Echo regression on the cloning page — root cause and clean fix (2026-12-16)

**Report:** the new target-cloning page sounded echoy again. **Root cause:** the
**Breeze reference audio**, not the v3 renderer and not Pocket flow matching.
Breeze short target references and direction references were reverberant/low
quality; Pocket in-context cloning faithfully reproduces the reference room and
echo. The previous v2 echo was a different cause (phase-vocoder + WORLD F0
resynthesis, fixed in v3).

## 1. Measurements (UTMOS22 / UTMOSv2; higher is better)

| Group | UTMOS22 | UTMOSv2 | Decision |
|---|---:|---:|---|
| Breeze short target refs (5) | 1.99–3.61 (SG 1.99, old 2.78, warm 3.15, haughty 3.24, news 3.61) | 2.26–3.51 | **Reject (echoey)** |
| Breeze direction refs (12) | 1.66–3.77 | 1.62–3.89 | **Removed** |
| Our 7m-LCV short-ref clones | 3.81–4.46 | 1.77–3.32 | Archived (inherit echo) |
| Official 18m short-ref clones | 3.20–4.41 | 1.58–3.42 | Archived (inherit echo) |
| Breeze long refs (10–14 s) | 3.74–4.40 | 2.94–3.87 | Clean refs |
| Our 7m-LCV long-ref clones | 3.48–4.40 | 2.64–3.64 | Gate: news 4.40/3.64 clean |
| Official 18m long-ref clones | 4.13–4.41 | 2.59–3.40 | Clean demo |
| v3 clean 8M outputs | 4.07–4.45 | 2.95–3.56 | Clean (no echo) |
| Clean user voice 15 s + our 7m-LCV | 4.187 UTMOS22 (Phase 7) | — | Cleanest own-model demo |

Source: `results/clone_quality/utmos.json`; v3: `results/v3_probe/utmos.json`.
UTMOS22 and UTMOSv2 disagree on some styles; use both + ASR + listening. Direction
references were the worst (whisper/excited/sad) and Breeze direction clips themselves
drift in identity, so they are poor (and echoey) training/cloning references.

## 2. What was wrong

- The cloning page used **short Breeze target references** (3.0–7.0 s) and
  **Breeze direction references** as target audio. Those references contain
  reverb/echo and low naturalness (UTMOS22 down to 1.66–1.99).
- Pocket's in-context mechanism copies the reference's timbre, room and style.
  A dry flow-matching renderer therefore outputs an echoey voice when the
  reference is echoey. UTMOSv2 caught it even where ASR was clean.
- The **target-adapted 7m run** included 29 such Breeze clips (short targets +
  direction refs), so its target identity gains (e.g., SG .16→.24) and losses
  are **contaminated by echoey reference audio** and cannot be read as a clean
  target-adaptation result. It should be re-run on quality-gated references or
  clean per-voice speech.
- v3 and Pocket are not intrinsically echoey: v3 UTMOS 4.07–4.45; clean user
  15 s clone UTMOS22 4.187; clean LCV/Pocket runs ~4.0–4.4. Echo follows the
  reference, not the renderer.

## 3. Clean fix / new rules

1. **Quality gate every reference and training row** before cloning or training:
   UTMOS22 ≥ ~3.8, UTMOSv2 ≥ ~2.6, ASR content check, and HNR/echo check where
   available. Reject echoey refs; do not paper over them with DSP.
2. **Use clean, longer, neutral references.** Breeze long refs (10–14 s) were
   cleaner than short ones (3.74–4.40); official 18m long-ref clones were
   4.13–4.41; our 7m-LCV newsreader long-ref clone 4.40/3.64. For our own model,
   the user's clean 15 s reference is the cleanest demo (ECAPA .277/.406,
   UTMOS22 4.187, WER 5.14%).
3. **If a target reference is echoey, regenerate or dereverb it** (different
   design seed/text, clean recording, or a dereverb front-end) and re-check;
   never train on or publish under-gate audio.
4. **Separate voice from style**: keep a clean neutral reference for identity;
   avoid Breeze direction references for cloning. Direction/emphasis via the
   safe v3 energy/rate/whisper controller or a clean styled reference.
5. **Re-run target adaptation cleanly** with quality-gated refs (or per-voice
   5–30 min clean speech); include identity, UTMOS22/v2, WER and ABX gates.
6. **Public page:** echoey samples removed from the clean gallery
   (`samples/compact_clone_clean/`); old gallery archived/withdrawn
   (`samples/compact_clone/`); tables keep the quality evidence.

## 4. What remains true

- 8M style-vector base still cannot clone (target ECAPA .00–.17).
- In-context Pocket 7m-LCV clones clean references (user .277 ECAPA, old
  storyteller .51, newsreader .46 on short refs; long-ref newsreader .57 to long
  ref); official 18m best identity.
- The target-match ceiling on Breeze design voices was measured with echoey
  references and should be re-measured with clean refs / longer dry refs.
- Design-then-clone still works mechanically, but design references must pass
  the quality gate; teacher-side design audio is not automatically clean.
- Literature: `LITERATURE_COMPACT_CLONING_AND_DESIGN.md` (reference length and
  quality, data/objective levers), `LITERATURE_PROSODY_EDITING_ARTIFACTS.md`
  (phase-vocoder/WORLD artifacts and UTMOS gates).

## 5. Clean re-run (2026-12-16 22:10)

Clean target adaptation: 7m from official on LCV 628 + **5 quality-gated long
clean refs** (no short Breeze/direction refs); 1000 steps; best valid step 500
(1.1203). Clone-vs-long-ref ECAPA mean: clean s500 **.508** vs old 7m .493 /
official 18m .506; haughty .461→.575; warm .420→.407; output UTMOS: news 4.37/3.63,
SG 4.46/2.98, old 4.30/2.73, haughty 3.89/3.07, warm 3.75/2.54 (**warm below
output gate — flag/filter**). No echoey refs; clean data and clean long refs; echo
is not reintroduced. Use UTMOS22≥3.8 / UTMOSv2≥2.6 on **outputs** as well, not
only references. Samples: `samples/ondevice_voice/clean_adapt/`.
