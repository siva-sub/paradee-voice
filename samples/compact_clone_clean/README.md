# Clean target cloning — echo source found and removed

Echo came from **Breeze reference audio** (UTMOS22 1.99–3.61 short targets; 1.66–3.77
direction refs), not from v3 or Pocket flow matching. Clean gallery uses long
references (UTMOS22 3.74–4.40), official 18m long-ref clones (4.13–4.41), and
our 7m-LCV newsreader long-ref clone (4.40/3.64); user-voice 15 s + our clone is
the cleanest own-model demo. Gate: UTMOS22 ≥ ~3.8, UTMOSv2 ≥ ~2.6 + ASR.

- `refs/` long references; `clones/` our 7m-LCV + official 18m; `user/` clean
  user-voice demo; `v3_clean_old.wav` v3 clean 8M example.
- Old `../compact_clone/` is withdrawn (echoey Breeze refs).
- Report: `docs/ECHO_REGRESSION_AND_REFERENCE_QUALITY.md`; quality JSON:
  `results/clone_quality/utmos.json` (copy in `results/clone/utmos.json`).
