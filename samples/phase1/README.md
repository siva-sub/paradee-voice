# Phase-1 listening samples (synthetic Kokoro speakers only)

These files are research evidence, not a product demo. They are synthetic-voice
architecture tests; no real human speaker or listener study is involved.

- `baseline_af_heart_held000.wav`: upstream Paradee 1.3 int8, af_heart.
- `onnx_compact_clone_<voice>_held000.wav`: Phase-1 continuous ONNX prototype
  (compact encoder + synthesis int8), conditioned on the single reference clip
  `ref_<voice>.wav` for each speaker. Target sentence is held_000 (a different
  sentence from the reference).
- `ref_<voice>.wav`: the reference clip used for that clone.
- `runtime_clone_af_bella_hello.wav`, `runtime_clone_af_bella_speed_pause.wav`:
  local offline API runs (compact ONNX path), including deterministic
  `[speed=slow]` and `[pause=500ms]` controls.

ECAPA target-vs-reference on the four test voices: af_bella 0.40, am_fenrir
0.60, bf_emma 0.31, bm_george 0.47 (per-clip); reference/teacher anchors are in
`docs/BENCHMARKS.md`. The prototype partially transfers identity; it is not a
usable cloner and has not been evaluated by human listeners.
