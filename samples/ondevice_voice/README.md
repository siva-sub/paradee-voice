# On-device voice encoding + local cloning demo

`scripts/ondevice_voice.py`: encode a clean reference into a local ~1 MB voice
state and synthesize offline with our 7m-LCV Pocket TTS. Gate rejects short/echoey
refs; auto-window extracts 10-20 s. Clean demo: `clean_news_ref.wav` ->
`clean_news_state.safetensors` -> `ondevice_clean_news.wav` (UTMOS 4.40/3.64;
ECAPA .567/WavLM .985). User own-voice states are private in
`results/ondevice_voices/`. Guide: `docs/ONDEVICE_VOICE.md`.
