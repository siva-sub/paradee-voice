# Compact cloning + voice direction — target-voice match (2026-12-16)

**User feedback:** v3 was cleaner, but “most voices don’t sound like the voices we
are trying to clone.” Correct: v3 used the 8M base’s 4 English voices (catalogue),
so target identity was ~0. This report moves the compact path to **in-context
cloning** (Pocket TTS), measures target match, adds direction via reference clips,
and records the target-adapted fine-tune.

## 1. Why v3 didn’t match targets

- v3’s controller chose one of 4 base voices and adjusted rate/energy/whisper;
  it cannot create or copy another timbre. ECAPA target identity was **.00–.17**
  (see table) — expected, because a different voice is speaking.
- Our 8M style-vector architecture has repeatedly failed at real cloning:
  Phase-2 continuous LCV ECAPA .095 (normalized .015), real .133/.002, private voice
  −.038; real-audio fine-tuning WER 46–153%. The literature review
  (`LITERATURE_REVIEW_REAL_CLONING.md`) found the same: working small cloning uses
  **in-context audio prompts + flow matching/AR**, not 32+16-d style vectors alone.

## 2. Working compact cloning — Pocket 7m-LCV vs target references

Our own Pocket TTS 7m fine-tune (`local_pocket_weights/ours7m_s250/`; 6.9M
flow-LM+decoder, 16.6M total incl. Mimi; 64 MB fp32) clones target references by
in-context prompt. Target references here are **Breeze TTS 2 designed voices**
(research/non-commercial; not people; not shipped). All models say: “The river
remembered every name, even after the city lights went out.”

| Target (reference) | v3 base voice ECAPA/WavLM | Our 7m-LCV | Official 7m | Official 18m |
|---|---:|---:|---:|---:|
| Warm young woman | 0.167 / 0.813 | **0.234 / 0.844** | 0.225 / 0.845 | 0.249 / 0.853 |
| Singaporean auntie | 0.006 / 0.649 | **0.163 / 0.852** | 0.236 / 0.841 | 0.127 / 0.806 |
| Deep old storyteller | 0.054 / 0.32 | **0.513 / 0.974** | 0.527 / 0.969 | 0.623 / 0.977 |
| British newsreader | -0.027 / 0.662 | **0.457 / 0.941** | 0.375 / 0.921 | 0.484 / 0.916 |
| Theatrical haughty woman | 0.005 / 0.782 | **0.19 / 0.968** | 0.181 / 0.957 | 0.258 / 0.956 |

- **Matches well:** old storyteller (.51), newsreader (.46); official 18m .62/.48.
- **Still partial:** warm woman (.23), haughty (.19), SG auntie (.16); official
  18m .25/.26/.13. These are high/expressive synthetic design voices; 7m capacity
  and target style limit identity.
- **v3 catalogue is not cloning:** target identity .00–.17.
- Our 7m-LCV is close to official 7m overall (better on newsreader/haughty,
  weaker on SG); official 18m is best for target identity.

## 3. Direction via reference clips (cloning + style)

Use a **styled reference clip of the same target voice** as the Pocket prompt; the
new sentence inherits voice and delivery. Breeze direction refs (`d_news_*`,
`d_sg_*`) are the same newsreader/SG target in six deliveries. No instruction text
is used by Pocket; identity below is ECAPA to the target.

| Target | Direction | Breeze ref F0 / rate / RMS | Our 7m-LCV F0 / rate / RMS | Official 18m F0 / rate / RMS | Our identity | 18m identity |
|---|---|---|---:|---:|---:|---:|---:|
| Newsreader | serious | 136.26 / 3.51 / -25.04 | 112.61 / 3.51 / -25.36 | 157.43 / 3.12 / -25.04 | 0.31 | 0.524 |
| Newsreader | excited | 110.68 / 5.88 / -23.81 | 105.07 / 4.26 / -24.25 | 127.14 / 3.77 / -25.09 | 0.22 | 0.391 |
| Newsreader | whisper | 99.75 / 3.45 / -31.21 | 111.32 / 2.99 / -36.55 | 121.04 / 2.99 / -31.97 | 0.204 | 0.314 |
| Newsreader | sad | 208.93 / 5.71 / -21.4 | 205.34 / 3.12 / -22.19 | 248.46 / 3.28 / -24.45 | 0.165 | 0.344 |
| Newsreader | playful | 152.07 / 3.92 / -20.51 | 145.2 / 3.57 / -21.11 | 162.98 / 3.64 / -21.51 | 0.151 | 0.337 |
| Newsreader | fast/cheerful | 186.14 / 7.41 / -21.81 | 172.67 / 4.17 / -22.47 | 197.21 / 4.26 / -22.79 | 0.513 | 0.469 |
| SG auntie | serious | 264.76 / 3.7 / -23.63 | 237.24 / 3.33 / -22.31 | 275.69 / 3.33 / -23.49 | 0.101 | 0.151 |
| SG auntie | excited | 366.94 / 5.13 / -24.5 | 302.38 / 3.28 / -24.46 | 387.64 / 3.51 / -27.26 | 0.16 | 0.019 |
| SG auntie | whisper | 211.36 / 4.35 / -30.88 | 208.93 / 3.03 / -31.62 | 245.61 / 3.12 / -27.4 | 0.171 | 0.075 |
| SG auntie | sad | 309.45 / 4.55 / -22.63 | 287.06 / 2.67 / -23.63 | 320.36 / 3.03 / -24.44 | 0.007 | 0.07 |
| SG auntie | playful | 249.9 / 4.55 / -26.18 | 223.93 / 3.85 / -25.97 | 280.51 / 3.92 / -26.36 | -0.006 | 0.033 |
| SG auntie | fast/cheerful | 285.41 / 6.45 / -22.12 | 274.1 / 3.77 / -21.71 | 311.24 / 3.28 / -23.74 | 0.096 | 0.119 |

- Direction changes are audible/measurable (e.g., whisper drops level to −31 dB;
  excited/SG high-F0; playful faster), but **transfer is partial** and identity
  drops with heavy style (e.g., d_sg_03/04 vs target). Pocket is not an instruction
  follower; for explicit direction, prepend our safe v3 energy/rate/whisper
  controller or use a Breeze-style direction teacher.
- No WORLD/phase-vocoder resynthesis in this path; no echo/breakdown.

## 4. Target-adapted training run (train more/better)

Launched **target-adapted Pocket 7m**:
- data: LCV train 628 voices + **29 Breeze target/direction clips** (5 design
  targets, 12 direction refs, 12 btr design voices); valid: LCV valid 132 + 2
  held-out Breeze expressive design voices; 1000 steps (same recipe as 7m-LCV).
- purpose: test whether target adaptation raises target identity and how it
  trades off general LCV speakers. Status/results: `results/pocket_targets_train.log`
  and `models/` when finished (see gallery table when available).
- general improvement needs larger data (LibriTTS-R 245 h / HiFiTTS-2 200 h) and
  more steps; target adaptation is a quick ceiling test.

## 5. How to achieve compact cloning + design

1. **Cloning:** in-context audio prompt + flow matching (Pocket). Target voice =
   reference clip; 7m-LCV is our compact fine-tune; 18m for best identity; 2m for
   smallest (11.7M/45 MB). 8M style-vector cannot clone.
2. **Design:** **design-then-clone**. A reference clip defines the target voice;
   Breeze/Qwen3-TTS/CosyVoice/OmniVoice or a real recording can create it. Free-form
   natural-language design *inside* a compact cloner is not supported by Pocket;
   it needs a separately trained caption→reference/latent generator (future
   compact design encoder/teacher distillation) — this is the main open gap.
3. **Direction:** reference clip with the desired delivery + optional safe
   energy/rate/whisper controller; do not use WORLD/PSOLA/phase-vocoder F0 edits
   (`LITERATURE_PROSODY_EDITING_ARTIFACTS.md`).
4. **Compactness:** 7m is 64 MB fp32; to approach ≤12 MB use 2m + int8/ONNX
   quantisation (future); the 8M ONNX language models remain the low-resource TTS
   route (Tamil/Hokkien/Malay/English), not the cloning route.
5. **Data:** target match and accent robustness improve with broader real speech
   (LibriTTS-R 245 h, HiFiTTS-2 200 h), balanced speakers, 5–10 s clean refs,
   target-aware validation, and identity+ASR+UTMOS gates.

## 6. Limits

- 7m is 64 MB (18m 107 MB), not ≤12 MB; 2m quantisation not done.
- Target references are synthetic Breeze design voices (research/NC), not real
  people; no user-voice audio in this public page (private comparison only).
- Identity is partial; no human MOS; direction via prompt is partial; no NL
  design inside Pocket; no explicit instruction following in Pocket.
- Target-adapted results pending at time of writing; see training log.

Literature: `LITERATURE_COMPACT_CLONING_AND_DESIGN.md`,
`LITERATURE_REVIEW_REAL_CLONING.md`, `LITERATURE_PROSODY_EDITING_ARTIFACTS.md`.
Samples: `samples/compact_clone/`; code: `scripts/build_pocket_lcv_manifest.py`,
`run_pocket_demo.py`, `configs/pocket_targets_7m.yaml`.

## 7. Long-reference and target-adaptation results (added 2026-12-16 21:40 SGT)

### 7.1 Longer references (10–14 s same target voice)

Breeze voice-clone mode was used on each short target ref to create a long neutral
reference (10–14 s) of the same target voice; clones were regenerated from the
long ref. Long-ref drift vs short target: warm .62, SG .54, old .82, news .77,
haughty .49. Clone-vs-short-target ECAPA (short-ref → long-ref):

| Target | Our 7m-LCV | Target-adapted 7m | Official 18m |
|---|---:|---:|---:|
| warm woman | .23 → .21 | .21 → .26 | .25 → **.32** |
| SG auntie | .16 → **.25** | .24 → .22 | .13 → .15 |
| old storyteller | .51 → .54 | .52 → **.58** | .62 → .53 |
| newsreader | .46 → **.49** | .43 → **.51** | .48 → **.54** |
| haughty | .19 → .14 | .16 → .11 | .26 → .18 |

Longer references help weak/neutral targets and 18m on warm/news, but **not**
haughty, where Breeze long-ref drift was largest. **Reference quality/identity
drift matters as much as length.** (User voice: 7.45 s→15.15 s earlier improved
.415→.563.) Use clean 10–20 s neutral refs; verify identity after reference
generation/direction.

### 7.2 Target-adapted 7m run (LCV 628 + 29 Breeze target/direction clips; 1000 steps)

Best valid step 250 (1.1175; step 500 1.1192; step 750 1.1265); evaluated step
250 (`local_pocket_weights/targets_s250/`). Seen target ECAPA (7m-LCV → adapted):
warm .23→.21, SG .16→**.24**, old .51→.52, news .46→.43, haughty .19→.16.
Held-out designed voices: changes ≤.03 (warm .40→.40, old .52→.53, news .39→.42,
oldwoman .60→.60, haughty .21→.23, British .52→.49). **Mixed/negative:** 29 short
target clips did not reliably raise target identity; LCV validation worsened after
250. This is a data/objective limit, not evidence adaptation cannot work — the
literature route is per-voice 5–30 min speech or 200 h+ corpora with an
identity-aware objective.

### 7.3 Held-out designed voices (design-then-clone)

Six unseen Breeze design voices cloned with our 7m-LCV: warm .40, old .52, news
.39, old woman .60, haughty .21, British .52 (official 18m .29–.64). This shows
design-then-clone works for new references; haughty remains weak. Evidence:
`results/heldout_target_clones/sim.json`.

### 7.4 Mechanics and build path (not “no one has done it → impossible”)

- Pocket has **no speaker-encoder bottleneck**: a 9.75M codec encoder converts the
  reference to 12.5 Hz continuous latents cached as KV; a causal backbone reads
  reference latents + text and predicts 32-d frames; a one-step flow/drifting head
  samples the next latent; Mimi decodes 24 kHz. Timbre/accent/cadence live in the
  reference state; target = reference distribution.
- The 8M style-vector path compresses identity into 32+16-d; no amount of data on
  that interface recovers reference detail. That is an architecture limit, not a
  universal impossibility.
- **Measured levers:** reference length/quality (wins and failures above), target
  adaptation data (29 clips too little), model capacity (18m > 7m on most targets),
  objective (no identity/prompt-consistency reward yet), reference/style separation
  (direction refs drift identity .28–.72).
- **Next experiments to make ours better:** (a) per-voice adaptation on 5–30 min
  clean target speech (full FT/LoRA) — the reliable exact-match route; (b) general
  7m/18m fine-tune on HiFiTTS-2 200 h / LibriTTS-R 585 h, 5–20k steps; (c) identity
  or prompt-consistency reward/contrastive loss; (d) 10–20 s neutral refs + learned
  prompt selection; (e) compact packaging: 7m without encoder + precomputed KV
  states, or 2m int8 (~12 MB, validate quality); (f) design inside the compact
  model: train a caption→reference/latent generator and pair with the cloner — the
  mechanics define a build path; no open ≤100M system has done it yet, which is a
  research gap, not proof of impossibility.
- **Direction/expression:** keep style in the reference or use the safe v3
  energy/rate/whisper controller; never reintroduce WORLD/PSOLA/phase-vocoder F0
  editing (UTMOS 1.2–2.6 vs 3.1–3.5 clean).
