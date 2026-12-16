# Compact cloning and voice design for Paradee Voice — literature review and plan

> **Scope note (per user):** the absence of an existing open ≤100M system that
> combines zero-shot cloning with open-ended natural-language design is **not**
> evidence that it is impossible. This report treats it as an engineering gap
> and extracts the underlying mechanics and levers: in-context reference
> latents + causal flow/AR continuation, reference length/quality, target-data
> adaptation, compact packaging (precomputed voice states, 2m int8), and
> teacher-side design-then-clone. Our own next experiments (target adaptation;
> 10–20 s target references) are reported in `COMPACT_CLONING_AND_DIRECTION.md`.
> The right conclusion is “there is a build path with measurable levers”, not
> “no one has done it, therefore impossible”.



*16 Dec 2026. New numbers are our Dec-2026 Breeze-target probes. Complements: [Phase 6](../paradee_voice/docs/PHASE6_POCKET_TTS.md), [Phase 7](../paradee_voice/docs/PHASE7_OWN_FINETUNE.md), [artifact review](./LITERATURE_PROSODY_EDITING_ARTIFACTS.md).*

## Bottom line

1. **The 8M style-vector path cannot clone.** Base: LCV ECAPA normalized **.015**, real-speaker **.002**; the 0.54M controller only selects four English voices. On Breeze targets the v3 base-voice baseline scores **−.03 to .17** ECAPA (mostly .00–.05). More controller capacity cannot add identity the 32+16-d interface never carries. The working compact recipe is Pocket TTS's in-context continuous-latent flow matching (**18.2M/6.9M/1.9M**), plus LeanTTS (18.9M).
2. **Pocket 7m-LCV now demonstrably clones Breeze targets:** ours **.46** (newsreader) / **.51** (old storyteller) ECAPA; official 7m **.38/.53**; official larger Pocket variant **.48/.62**; warm/SG-auntie/haughty **.16–.26**. Aggregates: official 7m and larger Pocket variants normalized LCV **.570/.531**, real **.852/.821**, user **.510/.415** (15.15 s: **.563/.493**); ours 7m-LCV **.521/.768/.406**. larger Pocket variant is best identity, 7m the best balance, 2m only for size (**11.7/16.6/27.9M**; fp32 **45/64/107 MB**).
3. **Design and direction belong to an offline teacher, then a compact clone.** No open ≤100M model does both. Qwen3-TTS documents "Voice Design then Clone" (1.7B VoiceDesign, Apache-2.0); Breeze TTS 2 (3.47B, non-commercial) leads its own design/direction benchmarks; OmniVoice (0.6B backbone, 0.8B incl. tokenizer, CC-BY-NC) adds attribute design in 600+ languages. Generate 10–20 s references, precompute Pocket KV states, clone; wrap only with v3 energy/rate/whisper, never F0/WORLD/PSOLA.
4. **Training more of the same is not the fix.** The 2.32 h / 449-reader LCV run peaked at step 250 and overfit. A target-adapted 7m run (**LCV 628 + 29 Breeze target/direction clips, 1,000 steps, batch 8×8, lr 5e-5**) is running; 29 clips risks overfit, so judge held-out targets, WER and UTMOS separately. Next: 7m/larger Pocket variant on 200–2,000 h HiFiTTS-2 or 585 h LibriTTS-R at 5–20k steps; for one voice, 5–30 min of target speech beats more LCV.
5. **Compactness:** totals add a shared ~9.75M prompt encoder; a fixed designed voice bank can ship KV states without it at runtime. 2m int8 ~12 MB; 7m no-encoder + states likely ≤12 MB.

## 1. Why style-vector cloning fails, and what in-context changes

A speaker embedding is a **global** vector optimised to separate speakers, not regenerate detail; it drops cadence, accent, aperiodicity and microphone/reverb. Qwen3-TTS states the trade-off: `x_vector_only_mode` uses only a speaker embedding "so `ref_text` is not required, but cloning quality may be reduced" ([README](https://github.com/QwenLM/Qwen3-TTS)). In-context models append reference audio—codec tokens or continuous latents—and train on the continuation ([VALL-E](https://arxiv.org/abs/2301.02111), [VoiceBox](https://arxiv.org/abs/2306.15687), [F5-TTS](https://arxiv.org/abs/2410.06885), [CosyVoice 3](https://arxiv.org/abs/2505.17589), [Qwen3-TTS](https://arxiv.org/abs/2601.15621)). Pocket has no speaker encoder: a 9.75M codec encoder turns the reference into 12.5 Hz latents, cached as a KV state ([blog](https://kyutai.org/blog/2026-01-13-pocket-tts)).

**Sub-20M evidence is only Pocket and LeanTTS.** LeanTTS's 18.9M stack reports Seed-TTS-Eval English zero-shot **2.32 WER / 48.3 SIM**, Mandarin **2.02 / 62.3**, and token-preset **1.93/76.6**, **1.57/77.2** (WavLM-Large+ECAPA; [LeanTTS](https://arxiv.org/abs/2610.34408)). Kitten-TTS-2 Pico (7M) and Nano (17M) are fixed-voice with **no cloning**; only its 1.7B model clones ([docs](https://docs.kittenml.com/tts/custom-voices)). Tiny-TTS (48–76M), Kokoro-82M and Phonon-31M are fixed-voice; ZipVoice (123M) and F5 (336M) are larger; Fish, Chatterbox, VoxCPM (~0.5B), CSM (1B) and Orpheus (3B) are 0.5–3B in-context cloners. **Size ladder:** Pocket WavLM similarity **.910 at 1.9M → .914 at 6.9M → .918 at 18.2M → .923 at 100M**, while WER/UTMOS improve more with size ([small-model blog](https://kyutai.org/blog/2026-10-20-pocket-tts-small/)). So 8–12M is a weak cloner (2m: LCV .377, user .154), 16–28M real, 50–100M quality, 0.5B design/direction, 3.5B best design; 100M is a **ceiling probe**.

## 2. Pocket TTS: architecture, new target results, limits

Pocket is a CALM-style model: a causal backbone reads reference latents + text, predicts one 32-d frame per 80 ms; a one-step flow/drifting head samples the next latent; a light Mimi decoder outputs 24 kHz. A **64-d backbone→head bottleneck** is the sweet spot (32-d weakens the teacher; 1024-d fails distillation) ([small-model blog](https://kyutai.org/blog/2026-10-20-pocket-tts-small/)). Small models: 18.2M (15.6M LM + 2.6M decoder), 6.9M (4.3M + 2.6M), 1.9M (0.9M + 1.0M). Cloning needs **no transcript**; `export-voice` stores a KV state (first 30 s) for fast reuse ([export-voice](https://github.com/kyutai-labs/pocket-tts/blob/main/docs/CLI%20Commands/export_voice.md)). Use clean 10–20 s prompts.

Our Breeze-target probe ([sim.json](../paradee_voice/results/clone_probe/sim.json); ECAPA to the reference):

| Breeze target (ref length) | v3 base-voice | 7m-LCV | Official 7m | Official larger Pocket variant |
|---|---:|---:|---:|---:|
| Newsreader (4.7 s) | −.03 | **.46** | .38 | **.48** |
| Old storyteller (7.0 s) | .05 | **.51** | .53 | **.62** |
| Warm woman (3.5 s) | .17 | .23 | .23 | .25 |
| SG auntie (3.0 s) | .01 | .16 | .24 | .13 |
| Haughty (3.8 s) | .01 | .19 | .18 | .26 |

v3 is near zero on four targets (warm .17 excepted) because it picks a base voice. 7m-LCV is close to official 7m and beats it on newsreader; larger Pocket variant is best on newsreader/old storyteller. Weak targets have shorter references and stronger character/style. Breeze's own directed references already drift from the target voice (ECAPA **.28–.72**), and clones can fall to **.00–.52** on some styles ([clone_direction/sim.json](../paradee_voice/results/clone_direction/sim.json)): check identity after directing, and generate 10–20 s directed references. Aggregates: 7m and larger Pocket variants normalized LCV **.570/.531**, real **.852/.821**, user **.510/.415** (15.15 s: **.563/.493**).

**Limits.** Small models are **English-only**; 24L previews cover seven European languages ([README](https://github.com/kyutai-labs/pocket-tts)). No NL instruction/tags/speed; direction comes from the reference. Training cuts ≤5 s prompts while inference accepts up to 30 s—our 15 s user test beat 7.45 s, so test longer prompts and prompt selection (a learned selector cuts WER one-third to two-fifths versus random; [arXiv:2610.40372](https://arxiv.org/abs/2610.40372)). Official weights are CC-BY-4.0/gated; our 7m-LCV is a derivative—keep private until terms are reviewed. ONNX/Core ML ports and int8 exist; int8 can audibly degrade, so use fp32/fp16 reference and validate int8 ([sherpa-onnx#3172](https://github.com/k2-fsa/sherpa-onnx/issues/3172), [Core ML notes](https://huggingface.co/FluidInference/pocket-tts-coreml)).

## 3. Training better: data, steps, realistic gains

The **100M** release used **88k h** of public English data (AMI, Earnings22, GigaSpeech, SPGISpeech, TED-LIUM, VoxPopuli, LibriHeavy, Emilia) ([blog](https://kyutai.org/blog/2026-01-13-pocket-tts)); the **small** models used HiFiTTS-2, **11.3M utterances / 31.7k h / ~5k speakers**, at 100k steps per stage ([blog](https://kyutai.org/blog/2026-10-20-pocket-tts-small/), [HiFiTTS-2](https://huggingface.co/datasets/nvidia/hifitts-2)). "2,000 h" is the reproduction recipe: 2k h/400k steps reaches WER .94%, SIM .929, UTMOS 4.32 vs .82%/.929/4.33 at 31.7k h; 200 h is the intelligible quickstart; 100 h minimum, 1,000+ h strong ([training README](https://github.com/kyutai-labs/pocket-tts/blob/main/training/README.md)).

| Source / run | Scale | Per-speaker / cost | Verdict |
|---|---|---|---|
| HiFiTTS-2 | 31.7k h, ~5k spk | ~6.3 h | Official domain; 200–2,000 h fine-tune |
| LibriTTS-R | 585 h, 2,456 spk | ~14 min | Clean generic fine-tune/eval; 250× our LCV |
| LCV | 2.32 h, 449 readers | ~19 s | Current run; overfit at 250 steps |
| Target-adapt 7m | 657 rows (628 LCV + 29 Breeze); 1k steps, 8×8, lr 5e-5 | 29 target clips | **Running**; test held-out vs seen targets |
| Next 7m / larger Pocket variant | 200 h HiFiTTS-2 or 585 h LibriTTS-R; 5–20k steps | 1–2 days L4 for 7m | Match official 7m on target domain |

Official speakers have hours; our LCV speakers ~19 s each. The 2.32 h run had 1.4 clips/speaker, peaked at step 250 (~25 epochs), then overfit, with no identity gain and slightly lower UTMOS. **More LCV only makes sense if LCV's voices are the target**; otherwise HiFiTTS-2 (official domain) or LibriTTS-R (585 h, clean, 2,456 speakers) is better. For an accent/domain, 50–100 in-domain speakers works: Singlish-TTS copies timbre but flattens accent zero-shot, and 50 NSC speakers fine-tuning improves accent similarity for seen and unseen speakers ([Singlish-TTS](https://arxiv.org/abs/2607.23027)).

**Steps and objective.** Fine-tune from English 7m/larger Pocket variant with `finetune.yaml` (or `finetune_language.yaml` with fresh text embeddings—Czech reached scratch WER ~2.5× sooner); `depth_distill.yaml` beats 6L from scratch; `drifting.yaml` is the one-step recipe ([training README](https://github.com/kyutai-labs/pocket-tts/blob/main/training/README.md)). `gaussian_z_rl.yaml` targets WER; ReFL UTMOS/CTC adds ~.04–.06 UTMOS in 3k steps but can narrow pitch ~0.4 st and ignores identity ([small-model blog](https://kyutai.org/blog/2026-10-20-pocket-tts-small/)). Identity reward or prompt-consistency loss is the missing objective; test, validate held-out speakers, guard reference copying. Don't train from scratch or re-distil larger Pocket variant→7m—Kyutai already did 300M→18.2M→6.9M→1.9M.

**Realistic gains.** 2.32 h LCV: ~0, small identity loss. 200 h target-domain: match official 7m there, not beat larger Pocket variant; user gains modest unless data is user-like. larger Pocket variant vs 7m: +.04–.06 normalized identity. Per-voice: potentially large, not zero-shot/on-device. 2m: low ceiling. Run 7m first; larger Pocket variant only if gains justify 107 MB; 2m only for a hard size limit.

## 4. Voice design: teacher-reference, not on-device captioning

No open ≤100M model does both zero-shot cloning and open-ended NL design. The practical architecture is **design-then-clone**, documented by Qwen3-TTS: VoiceDesign creates a reference for the persona, then Base builds a reusable clone prompt ([Qwen3-TTS README](https://github.com/QwenLM/Qwen3-TTS)). Breeze TTS 2 (3.47B) does design and reference-guided direction; its self-published benchmarks report Role Fit 78.02 vs Qwen3-TTS-VD 58.48, 98.5% transcript pass, and VDS 4.25/SIM .67 ([design](https://breezeblue.ai/benchmarks/tts-voice-design), [direction](https://breezeblue.ai/benchmarks/tts-voice-direction)). OmniVoice (0.6B/0.8B incl. tokenizer, 581k h) adds attribute design in 600+ languages, SIM-o .729/WER 1.30 ([OmniVoice](https://arxiv.org/abs/2604.00688)).

- **A. Teacher design → reference → Pocket state (recommended).** Breeze/Qwen3-VoiceDesign/OmniVoice make 10–20 s references; export KV state; clone. Identity is the reference; no on-device design. Qwen3 1.7B VoiceDesign is Apache-2.0; Breeze is non-commercial; OmniVoice CC-BY-NC.
- **B. Caption → style vector.** Tiny-TTS 48–76M uses a 59-d style over 23 fixed voices; ours 0.54M over four. Coarse attributes only: our E5 encoder scored .65 seen/.32 held-out, 47% nearest-voice match.
- **C. Token-preset.** LeanTTS 18.9M trains tokens for 8 voices and reaches 76.6/77.2 SIM—seen voices only; for Pocket, a precomputed state bank is the equivalent.

Tiny-TTS: fixed-voice, unlicensed, no cloning. **Parakeet is an ASR WER judge** (FluidAudio reports 0.75% for Pocket), not a design benchmark; use Breeze Role Fit/Diversity/Transcript Pass and InstructTTSEval APS/DSD/Role-Play ([InstructTTSEval](https://arxiv.org/abs/2506.16381)).

## 5. Voice direction and expression with cloning

Direction should be **baked into the reference**, not applied as DSP. Breeze Voice Direction, Qwen3 1.7B CustomVoice and CosyVoice 3 take reference + instruction; Pocket has none—it inherits delivery from audio. Recipe: teacher generates directed references (our direction probe shows drift); export a Pocket state per style; clone; optionally wrap with v3 energy/rate/whisper. Pocket has no speed flag, so use reference pace or WSOLA, not a phase vocoder.

Do not reintroduce WORLD/PSOLA/phase-vocoder F0: our UTMOSv2 was 1.9–2.6 (WORLD/PSOLA) and 1.2–1.8 (stretch+F0) versus 3.1–3.5 for no-WORLD energy/whisper, while ASR often missed it ([artifact report](./LITERATURE_PROSODY_EDITING_ARTIFACTS.md)). F0/emphasis should come from the reference or neural conditioning; A/B each state on SIM, UTMOS22/v2, WER and ABX.

## 6. Evaluation: what counts as "sounds like the target"

| Question | Metric | Reading / gate |
|---|---|---|
| Identity, raw | SECS/SIM-o (WavLM-Large+ECAPA) | Ground truth ≈ .69–.73; ≥.70 strong, .60–.70 partial, <.60 weak; models can exceed the natural anchor—don't use SIM alone |
| Identity, our harness | ECAPA same + normalized | Normalise to natural anchor/cross-speaker floor (LCV .791/.085; real .658/.128; user .612/.048); ≥.75 strong, .50–.75 partial; base .015 |
| Intelligibility | WER/CER (Whisper-large-v3, Parakeet) | Target ≤5–6%; base 1.38%, 7m 5.75%, larger Pocket variant 6.32%, 2m 7.36% |
| Naturalness | UTMOS22/v2, MOS/CMOS | UTMOS22 ≥4.0; Pocket 7m/larger Pocket variant 4.2–4.3, 2m 3.6; ABX/MUSHRA with 15+ listeners, 30–50 utterances |
| Human match; design | Same-voice ABX; Role Fit, Transcript Pass, Diversity; VDS | ABX ≥75–80%; Breeze 78.02/98.5%/708; VDS 4.25/.67; report benchmark, judge and extractor |

Mapping: real macro **.82–.85 normalized** (strong), LCV **.53–.57** (partial), user **.41–.56** (partial; larger Pocket variant + 15 s best). Breeze-target probes: .46/.51 (7m-LCV) and .48/.62 (larger Pocket variant) are meaningful, but warm/SG/haughty .16–.26 are weak. So 7m/larger Pocket variant sound like many real voices but are not universal or exact. Run the 100M ceiling probe on the user first. For designed references, the target is the reference: SIM to it, consistency across 5–10 probes, ABX against other designed voices, Role Fit/VDS, WER/UTMOS; if a real target exists, compare to real recordings. Auto-verification should use an independent ASV model (EER/gen-EER vs natural cross-utterance), not the SIM encoder.

## 7. Recommended plan

| Priority | Action | Success criterion |
|---|---|---|
| **P0 now** | Demo: 7m and larger Pocket variants + 7m-LCV on 8–12 Breeze refs (regenerate 10–20 s; user 15 s; 100M ceiling); export states; A/B SIM/WER/UTMOS/ABX | ABX ≥75%, WER ≤6%, UTMOS ≥4.0; Breeze ≥.45 ECAPA; user ≥.55 normalized |
| **P1 train** | Evaluate target-adapt 7m (held-out targets, user, WER/UTMOS); then 7m on 200 h HiFiTTS-2, 5–20k steps; larger Pocket variant only if promising | Beat official 7m on target domain without WER/UTMOS loss |
| **P2 target voice** | Per-voice adaptation on 5–30 min consented speech (full FT or LoRA), 7m and larger Pocket variants | 1–3 h/voice; reliable close match |
| **P3 design** | Qwen3 1.7B VoiceDesign (Apache) refs; Breeze research demo; OmniVoice multilingual; state bank; Role Fit/VDS/SIM/ABX | 8–12 consistent designed voices; no on-device design |
| **P4 compact** | 7m no-encoder + states; 2m int8 (~12 MB); larger Pocket variant fp32/int8; ONNX/Core ML; validate | 7m-quality ≤12 MB bank or measured 2m loss |
| **P5 languages** | Small models English-only. Tamil/Malay/Hokkien: 24L language fine-tune 100–1,000 h → 6L distill; test community 6L Tamil; Vaani 848 h; no clean Hokkien/Malay yet | Weeks–months; keep 8M Paradee meanwhile |

**Honest expectations.** Pocket 7m/larger Pocket variant genuinely clone, but not every voice exactly. larger Pocket variant + 10–20 s prompt + prompt selection is best zero-shot; 7m is the best compromise; 2m only fits ~12 MB with the encoder and pays in WER/UTMOS. Exact match needs per-voice data or 0.5B+. ≤20M NL design is unsolved: design-then-clone is the honest route; direction via reference, not WORLD/PSOLA. Pocket small models are English-only; Paradee's 8M remains the Tamil/Hokkien/Malay path until a language port is trained and evaluated.
