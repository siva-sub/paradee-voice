# On-device voice encoding + local cloning (2026-12-16)

**Goal:** a user records their own voice and **encodes it on their own device**;
the resulting compact voice state is reused for local synthesis. No audio or text
leaves the device. Echo-prone/short references are rejected by a quality gate
because we traced the recent echo to Breeze reference audio, not to our renderer.

## 1. What it is

- `scripts/ondevice_voice.py` — local CLI: `gate`, `encode`, `speak`, `list`,
  `remove`.
- Model: our **Pocket 7m-LCV** weights (`local_pocket_weights/ours7m_s250/`;
  6.9M flow-LM+decoder; 16.6M total with Mimi; 64 MB fp32).
- Voice state: `get_state_for_audio_prompt` → safetensors **~1.0–1.6 MB** per
  voice; reference audio is **not** copied; only a SHA-256 prefix and metrics are
  stored. Default store: `~/.paradee_voice/voices/`.
- Runs offline: `HF_HUB_OFFLINE=1` by default for the local config; no network
  call, no upload, no transcript required.
- 7m is the current compact clone. 7m without encoder + precomputed states or
  2m int8 (~12 MB) are future packaging; 2m/7m/18m totals are 11.7M/16.6M/27.9M.

## 2. Quickstart

```bash
# 1) check a reference before enrolling (recommended: 10-20 s, dry, neutral)
python scripts/ondevice_voice.py gate --reference myvoice_20s.wav

# 2) encode on this device (auto-window picks the cleanest 10-20 s from longer audio)
python scripts/ondevice_voice.py encode --reference myvoice_60s.wav --name myvoice --auto-window

# 3) synthesize locally (no network)
python scripts/ondevice_voice.py speak --voice myvoice \
  --text "The river remembered every name, even after the city lights went out." \
  --out hello.wav

python scripts/ondevice_voice.py list
python scripts/ondevice_voice.py remove --voice myvoice
```

Options: `--voice-dir`, `--model-config`, `--loose`, `--utmos` (optional
UTMOS22 gate if `tarepan/SpeechMOS` is available), `--force` (not recommended),
`--window-min/--window-max`.

## 3. Reference quality gate (echo prevention)

Echo in the cloning demo came from **Breeze short target refs** (UTMOS22
1.99–3.61) and **direction refs** (1.66–3.77), not from v3/Pocket. The gate
therefore enforces the evidence-backed rules:

- **Duration 8–30 s** (recommended 10–20 s); short refs are rejected — they had
  lower identity and echo/character leakage. `--auto-window` slides 10–20 s
  windows and selects the cleanest.
- **Speech ratio ≥ 0.40**; **clipping ≤ 0.5%**; **spectral flatness ≤ 0.30**
  (noisy/reverberant warning); **echo score ≤ 0.85**; low HNR/quiet/hot warnings.
- **Optional UTMOS22 ≥ 3.8** (`--utmos`); UTMOSv2 was the metric that caught
  echo/phasiness where ASR missed it.
- **No DSP “fix”** (no phase vocoder, WORLD, PSOLA). Clean/dry recording, or
  regenerate/dereverb the reference; never train on or publish under-gate audio.

Gate tests (this repo):

| Reference | Dur | Result | Why |
|---|---:|---|---|
| Breeze short SG target | 2.96 s | **reject** | too short (echoey/identity loss) |
| Breeze newsreader short | 4.72 s | **reject** | too short |
| Breeze direction `d_news_00` | 4.56 s | **reject** | too short |
| User clean 7.45 s | 7.45 s | reject | below 8 s; 15.15 s is better (.415→.563 earlier) |
| User clean 15.15 s | 15.15 s | **pass** | clean, dry, enough |
| Breeze long newsreader | 9.84 s | **pass** | clean; 10–20 s preferred (warn) |
| User 65 s raw | 65.1 s | auto-window → **15.0 s pass** | cleanest window selected |
| Clean Breeze long news state | 9.84 s | **pass** | UTMOS 4.23 / 3.87 ref |

The gate is heuristic (no large UTMOS model by default); it catches the known
short/echoey cases, not every room. For final checks use `--utmos`, record in a
quiet soft-furnished room, keep 10–20 s neutral speech, and listen.

## 4. Measured on-device behaviour

On this host (CPU, offline, local 7m-LCV):

| Operation | Time | Notes |
|---|---:|---|
| model load (warm) | 0.13–0.27 s | local safetensors |
| encode 15.15 s user ref | 5.7 s | one-time; reusable state 1.58 MB |
| encode 9.84 s clean news ref | 1.8 s | state 1.00 MB |
| auto-window 65 s user recording | 2.9 s | selected 15.0 s; state 1.56 MB |
| speak 3.84 s audio | 0.50 s | **RTF 0.12** (~8× real time, CPU) |

Quality/identity of on-device output (Whisper large-v3 content check clean):

| Item | UTMOS22 / UTMOSv2 | ECAPA / WavLM vs reference |
|---|---:|---:|
| Clean newsreader long ref | 4.23 / 3.87 | — |
| **On-device clean newsreader output** | **4.40 / 3.64** | **.567 / .985** |
| User 15.15 s ref | 3.16 / 3.14 | — |
| **On-device user output** (private) | **3.99 / 3.42** | **.336 / .956** |

No echo (clean references; no post-hoc DSP). User clips/states remain private in
`results/ondevice_voices/`; only the clean Breeze long-ref demo state/audio is in
`samples/ondevice_voice/`.

## 5. Tune our model / per-voice adaptation

- **Encoding is zero-shot** (no training): quick, private, works on-device; target
  identity is limited by the 7m model and reference quality (clean newsreader .57;
  weak short refs .16–.26).
- **Per-voice adaptation** (5–30 min clean speech, full fine-tune or LoRA) is the
  reliable exact-match lever; it needs a desktop GPU/offline training run, not a
  phone. Recipe: Pocket `training.train` on one speaker; initialize from our
  7m-LCV or official 7m/18m; 500–2000 steps; keep 1–2 s held-out clips for
  identity/WER/UTMOS; gate clean refs; >5 min preferred.
- **Clean target adaptation (this session):** 7m fine-tuned from official on 628
  LCV train voices + 5 **quality-gated long clean references** (no echoey Breeze
  short/direction refs), 1000 steps, valid = 132 LCV + 2 clean refs. Best valid
  was step 500 (1.1203; step 250 1.1205; step 750 1.1325); step 500 evaluated
  (`local_pocket_weights/clean_s500/`). Clone-vs-long-ref ECAPA:

  | Target | Old 7m-LCV | Clean s250 | **Clean s500** | Official 18m | Clean s500 UTMOS22/v2 |
  |---|---:|---:|---:|---:|---:|
  | warm woman | .420 | .432 | .407 | .483 | 3.75 / 2.54 (below output gate) |
  | SG auntie | .523 | .513 | .496 | .445 | 4.46 / 2.98 |
  | old storyteller | .495 | .523 | .506 | .496 | 4.30 / 2.73 |
  | newsreader | .567 | .527 | **.558** | .513 | 4.37 / 3.63 |
  | haughty | .461 | .446 | **.575** | .592 | 3.89 / 3.07 |
  | **mean** | .493 | .488 | **.508** | .506 | — |

  Clean adaptation is a **modest positive**: mean .508 vs old 7m .493 and ≈18m
  .506; haughty +.114; newsreader/SG/old near parity; warm lower; no echoey
  references (no short Breeze/direction clips). Warm output is below the
  UTMOS output gate (3.75/2.54) and should be filtered/flagged; weak/expressive
  targets still need per-voice data. This replaces the contaminated target-adapt
  result. Log: `results/pocket_clean_train.log`; samples:
  `samples/ondevice_voice/clean_adapt/`.
- **General training:** 7m/18m on 200 h+ clean corpora (HiFiTTS-2/LibriTTS-R),
  identity/prompt-consistency reward, clean 10–20 s refs; 18m for best identity,
  7m for compact.

## 6. Limits

- English only; 7m identity partial; no open-ended NL voice design (design-then-clone
  with a clean teacher/recording; caption→reference generator is future work).
- 64 MB fp32 model; ≤12 MB needs 2m int8 or 7m no-encoder + precomputed states
  (not yet validated).
- Heuristic gate cannot detect every room/echo; use `--utmos`, quiet dry recording,
  and listen; reference quality is the dominant factor.
- No human MOS; on-device benchmark is one CPU host; phone timings not measured.
- No user audio/state leaves the device; do not share voice states or clone
  impersonating others. User's own clips remain private.

## 7. Reproduce

```bash
# gate/speak tests (clean demo reference is public in samples/compact_clone_clean/refs)
python scripts/ondevice_voice.py gate --reference samples/compact_clone_clean/refs/ref_long_newsreader.wav
python scripts/ondevice_voice.py --voice-dir samples/ondevice_voice encode \
  --reference samples/compact_clone_clean/refs/ref_long_newsreader.wav --name clean_news_demo
python scripts/ondevice_voice.py --voice-dir samples/ondevice_voice speak \
  --voice clean_news_demo --text "The river remembered every name, even after the city lights went out." \
  --out samples/ondevice_voice/ondevice_clean_news.wav
```

Reports: `ECHO_REGRESSION_AND_REFERENCE_QUALITY.md`, `COMPACT_CLONING_AND_DIRECTION.md`,
`LITERATURE_COMPACT_CLONING_AND_DESIGN.md`, `LITERATURE_PROSODY_EDITING_ARTIFACTS.md`.
