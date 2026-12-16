# Phase-2 listening samples (synthetic Kokoro speakers only)

`spk_onnx_clone_<voice>_held000.wav`: offline ONNX prototype **with ECAPA
speaker-consistency training**, conditioned on the single reference clip
`ref_<voice>.wav` (different sentence, `held_000`). Compare with
`samples/phase1/onnx_compact_clone_<voice>_held000.wav`.

Compact ONNX end-to-end pilot (these WAVs; single reference, 4 test voices):
ECAPA target-vs-reference centroid .483 / per-clip .446; per-voice per-clip
af_bella .478, am_fenrir .687, bf_emma .257, bm_george .363; cross-voice floor
.211; teacher .916; HNR 2.30 dB; duration ratio .946. The PyTorch/ECAPA-feature
version scores higher (per-clip .495), so the compact encoder costs identity,
especially for bf_emma/bm_george. Improved but still far from a usable cloner;
no human listening has been done. Refs are raw Kokoro-82M synthetic voices, not
human speakers.
