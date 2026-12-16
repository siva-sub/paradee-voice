# Codec / encoder options for our 7m cloner — why Mimi is 12.4M of 16.6M

**Question:** our model is ~16M because of Mimi; what about the other codecs
(WideCodec, MOSS-Audio-Tokenizer / Nano, Spark-TTS BiCodec, fastdec, Supertonic)
— can we replace Mimi to get smaller and/or avoid Pocket's licence?

## 1. Exact parameter breakdown (our published 7m-LCV)

| Component | Params | Share | Role |
|---|---:|---:|---|
| `flow_lm` (transformer + flow head + text/voice embeddings) | 4,245,345 | 25.6% | predicts 32-d latent/frame at 12.5 Hz |
| Mimi **encoder** + encoder transformer | 9,224,736 | 55.5% | reference audio → 12.5 Hz latents (needed to encode a voice) |
| Mimi **decoder** + decoder transformer | 2,609,041 | 15.7% | latents → 24 kHz audio |
| quantizer / projections / other | 532,480 | 3.2% | codec plumbing |
| **Total** | **16,611,602** | 100% | |
| **`flow_lm` + Mimi decoder** (synthesis alone, with precomputed states) | **6.85M** | 41.2% | ~27 MB fp32 |
| **Encoder to enrol a voice on-device** | **9.22M** | 55.5% | why full model is 16.6M |

So the “7m” name is flow-LM + decoder (6.9M); **the clone encoder (9.2M) is
the bulk of the 16.6M**. A voice-bank runtime that ships precomputed KV states
still needs only flow-LM + decoder (~6.9M; int8 ~7 MB); encoding a new voice on
the device needs the 9.2M encoder.

Mimi itself is part of the Pocket TTS weights under **CC-BY-4.0** (gated terms).
Our published `paradee-voice-pocket-7m` is CC-BY-4.0; the Mimi codec/encoder is
not a separate NC/RAIL licence. That matters before swapping it for a
“more open” codec.

## 2. The codecs/modules you sent — checked

| Option | Params / size | Format / rate | Licence | Drop-in for our 7m? |
|---|---|---|---|---|
| **Mimi** (Kyutai; in Pocket) | **12.37M** (enc 9.22M + dec 2.61M + rest) | continuous 32-d latents @12.5 Hz; 24 kHz mono | **CC-BY-4.0** (inside Pocket weights, gated) | baseline |
| **MOSS-Audio-Tokenizer-Nano** | **21.97M** (10.45M enc + 10.45M dec + 1.07M quant) | **discrete** 16-codebook RVQ @12.5 Hz; **48 kHz stereo** | **Apache-2.0** | **No** — larger than Mimi, discrete RVQ, different rate/sample-rate; needs retraining flow + adaptation; total ~26M |
| **MOSS-Audio-Tokenizer / v2** | **1.6B / 2B** | discrete RVQ 32 layers; 24 kHz mono / 48 kHz stereo | Apache-2.0 | No — far too large |
| **WideCodec** (Scicom; NeuCodec decoder finetune) | checkpoint **3.7 GB** (`pytorch_model.bin`; 3.64 GB `last.ckpt`), depth-20 decoder | 1 FSQ codebook, **50 tok/s**, 0.8 kbps; encoder 16 kHz → decoder **44.1 kHz** | **Apache-2.0** | No — huge, 50 Hz not 12.5 Hz, incompatible flow; useful as high-fidelity codec reference only |
| **Spark-TTS BiCodec** | part of **0.5B** Spark-TTS (Qwen2.5 LLM + BiCodec) | single-stream discrete semantic + global speaker token | **CC-BY-NC-SA-4.0** | No — 0.5B class, non-commercial/share-alike; not compact/permissive |
| **fastdec-7m** (fdemelo) | **2.05M** decoder (8.2 MB) | replaces Mimi decoder only; 24 kHz; 12.5 Hz latents; strictly causal | **CC-BY-4.0** | **Possible speed/decoder trim** — keeps Mimi encoder; trained for `english_7m_refl_2026-10`; our base is `english_7m_2026-10` (drifting) → test needed; UTMOS22 −0.25, some voices lose more |
| **Supertonic 2** | **114.5M** total (speech enc 21.9M + TTL 26.9M + DP 0.17M + text 6.8M + flow 33.1M + vocoder 25.3M) | 44.1 kHz; style embeddings, not a tokenizer | **OpenRAIL-M**; encoder trained on some **NC** corpora | No — 115M, OpenRAIL/NC-data, not compact; useful as strong zero-shot **teacher/benchmark** |
| **MOSS-TTS-Nano** | **0.1B** (100M) + tokenizer 22M | 48 kHz stereo, AR tokens; supports zero-shot clone, ONNX CPU | **Apache-2.0** | **Licence-clean alternative full model** — but 100M class (user does not want to ship 100M); not compact |
| **Pocket 100M** (Kyutai) | 100M | 24 kHz in-context continuous | CC-BY-4.0 (gated) | Benchmark/ceiling only; not shipped |

## 3. What this means

1. **No supplied codec is both smaller and compatible with our 7m.** MOSS Nano is
   Apache-2.0 but 22M (> Mimi 12.4M), discrete and 48 kHz stereo; WideCodec is
   huge and 50 Hz; BiCodec is NC-SA in a 0.5B model; Supertonic is 115M OpenRAIL.
2. **Mimi's licence is CC-BY-4.0**, not the blocker; Supertonic/Spark are more
   restrictive. Our published 7m weights (including Mimi) are CC-BY-4.0.
3. **Best compact improvements now:** (a) `fastdec-7m` decoder trim (2.05M,
   CC-BY-4.0; test on our drifting base) for speed/8.2 MB; (b) ship a
   **synthesis-only runtime** (flow-LM + decoder ≈6.9M) with precomputed states
   for ≤12 MB packaging, while the on-device encoder remains 9.2M; (c) keep
   Mimi for the 16.6M full cloner.
4. **Only fully permissive zero-shot alternative in the links:** **MOSS-TTS-Nano
   (Apache-2.0, 0.1B)** — 100M class, not compact; if licence independence is
   more important than size, benchmark it next.
5. **To be encoder-independent at 7m-scale** we would have to train our own
   compact tokenizer/encoder + flow from scratch on CC0/CC-BY data (MOSS tokenizer
   architecture and training code are Apache-2.0; MOSS Nano is 22M). That is a
   new training project, not a drop-in swap; the current 7m is the compact path.

## 4. Benchmarks that inform this (same LCV/real harness)

- 100M Pocket TTS: ECAPA .552/.660 (LCV/real), WavLM .945/.960 — better than our
  7m (`.457/.547`, `.936/.952`), at 100M class.
- open-Supertonic 2: ECAPA .201/.288, WavLM .856/.915 on our probes — **does not
  beat our 7m** despite 115M and OpenRAIL/NC training data; its claimed WavLM .875
  is on VCTK, our harness uses LCV acted + 4 real speakers. Details:
  `BENCHMARK_100M.md`.
- Our 7m is the closest compact cloner; train-more (LCV + LibriTTS-R 7.1 h, 2000
  steps) is running to close the general-voice gap.

Links: [MOSS-Audio-Tokenizer-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano) ·
[MOSS-Audio-Tokenizer repo](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer) ·
[WideCodec](https://huggingface.co/Scicom-intl/WideCodec) ·
[Spark-TTS BiCodec](https://huggingface.co/SparkAudio/Spark-TTS-0.5B/tree/main/BiCodec) ·
[fastdec-7m](https://huggingface.co/fdemelo/pocket-tts-fastdec-7m) ·
[open-supertonic2](https://huggingface.co/fdemelo/open-supertonic2-pytorch) ·
[MOSS-TTS-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano).
