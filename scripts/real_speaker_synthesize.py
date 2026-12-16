#!/usr/bin/env python3
"""Synthesize the real-speaker probe (and synthetic control) with the offline ONNX runtime.

Reads ``<root>/data/probe_manifest.jsonl`` written by
``scripts/real_speaker_prepare.py``, enrols each reference clip once with the
compact ONNX encoder (``ContinuousBackend.encode_reference``), and synthesizes
every manifest row with the exported int8 synthesis graph
(``ParadeeVoice(backend='continuous')``). Writes WAVs to
``<root>/<audio_rel>`` and a ``synthesis_report.json`` with timings/sanity.

Works locally (paths relative to the repo) and on Modal (``/data/...``).

  python scripts/real_speaker_synthesize.py --root results/real_speaker_probe
  python /app/scripts/real_speaker_synthesize.py --root /data/runs/real_speaker_probe
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def log(msg: str) -> None:
    print(f"[synth {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_dir(explicit: str | None, candidates: list[Path]) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"path not found: {p}")
        return p
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"none of {candidates} exist")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="probe root containing data/ and audio/")
    ap.add_argument("--model-dir", default=None, help="continuous_pilot ONNX bundle dir")
    ap.add_argument("--assets-dir", default=None, help="Paradee-1.3 assets (config.json/vocab)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--jobs-regex", default="", help="only synthesize manifest rows matching this regex")
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = resolve_dir(args.root, [Path("/data/runs/real_speaker_probe"), REPO / "results/real_speaker_probe"])
    data_dir = root / "data"
    model_dir = resolve_dir(args.model_dir, [Path("/data/models/continuous_pilot"), REPO / "models/continuous_pilot"])
    assets_dir = resolve_dir(args.assets_dir, [Path("/data/assets/paradee_v13"), REPO / "assets/paradee_v13"])
    manifest_path = data_dir / "probe_manifest.jsonl"
    rows = [json.loads(l) for l in open(manifest_path, encoding="utf-8") if l.strip()]
    if args.jobs_regex:
        pat = re.compile(args.jobs_regex)
        rows = [r for r in rows if pat.search(r["job_id"])]
    if args.max_jobs:
        rows = rows[: args.max_jobs]
    log(f"root={root}")
    log(f"model_dir={model_dir} assets_dir={assets_dir} jobs={len(rows)}")

    sys.path.insert(0, str(REPO / "src"))
    import soundfile as sf

    from paradee_voice.api import ParadeeVoice

    model = ParadeeVoice(backend="continuous", model_dir=str(model_dir), assets_dir=str(assets_dir),
                         threads=args.threads)
    log(f"loaded runtime: feature_dim={model.backend.feature_dim} capabilities={sorted(model.capabilities)}")

    # Group jobs by reference clip so each reference is enrolled once.
    by_ref: dict[str, list[dict]] = {}
    for r in rows:
        by_ref.setdefault(r["ref_rel"], []).append(r)

    audio_dir = root
    per_job: list[dict] = []
    per_ref: list[dict] = []
    failures: list[dict] = []
    t_all = time.time()

    for ref_rel, jobs in by_ref.items():
        ref_path = data_dir / ref_rel
        if not ref_path.exists():
            for j in jobs:
                failures.append({"job_id": j["job_id"], "error": f"missing reference {ref_path}"})
            continue
        try:
            t0 = time.time()
            voice = model.clone_voice(str(ref_path), name=Path(ref_rel).parent.name)
            enrol_s = time.time() - t0
        except Exception as e:  # noqa: BLE001
            for j in jobs:
                failures.append({"job_id": j["job_id"], "error": f"enrol failed: {type(e).__name__}: {e}"})
            log(f"ENROL FAILED {ref_rel}: {type(e).__name__}: {e}")
            continue
        feat = np.asarray(voice.latent, dtype=np.float32)
        ref_info = {
            "ref_rel": ref_rel,
            "ref_duration_s": round(float(voice.reference_duration_s), 4),
            "ref_sha256": sha256_file(ref_path),
            "enrol_s": round(enrol_s, 3),
            "feature_dim": int(feat.size),
            "feature_sha256": hashlib.sha256(feat.tobytes()).hexdigest()[:16],
            "feature_norm": round(float(np.linalg.norm(feat)), 4),
            "n_jobs": len(jobs),
        }
        per_ref.append(ref_info)
        log(f"ref {ref_rel} ({ref_info['ref_duration_s']}s): enrol {enrol_s:.2f}s, {len(jobs)} jobs, |feat|={ref_info['feature_norm']}")
        for j in jobs:
            dst = audio_dir / j["audio_rel"]
            if dst.exists() and (args.skip_existing and not args.force):
                x, sr = sf.read(dst, dtype="float32")
                per_job.append({
                    "job_id": j["job_id"], "audio_rel": j["audio_rel"], "skipped_existing": True,
                    "duration_s": round(len(x) / sr, 4), "peak": round(float(np.max(np.abs(x))), 4),
                    "ref_rel": ref_rel,
                })
                continue
            try:
                t0 = time.time()
                y = model.speak(phonemes=j["phonemes"], voice=voice, speed=1.0)
                dt = time.time() - t0
                y = np.asarray(y, dtype=np.float32).reshape(-1)
                dst.parent.mkdir(parents=True, exist_ok=True)
                sf.write(dst, y, 24000, subtype="PCM_16")
                dur = len(y) / 24000.0
                rec = {
                    "job_id": j["job_id"], "domain": j["domain"], "kind": j["kind"],
                    "speaker_id": j["speaker_id"], "target_id": j["target_id"],
                    "condition": j["condition"], "ref_rel": ref_rel,
                    "audio_rel": j["audio_rel"], "duration_s": round(dur, 4),
                    "synth_s": round(dt, 3), "rtf": round(dt / max(dur, 1e-6), 4),
                    "peak": round(float(np.max(np.abs(y))) if len(y) else 0.0, 4),
                    "rms": round(float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if len(y) else 0.0, 5),
                    "n_samples": int(len(y)),
                    "nonfinite": bool(not np.all(np.isfinite(y))),
                    "clipping_frac_ge_0.99": round(float(np.mean(np.abs(y) >= 0.99)) if len(y) else 0.0, 5),
                }
                per_job.append(rec)
            except Exception as e:  # noqa: BLE001
                failures.append({"job_id": j["job_id"], "error": f"{type(e).__name__}: {e}"})
                log(f"SYNTH FAILED {j['job_id']}: {type(e).__name__}: {e}")

    ok = [r for r in per_job if not r.get("skipped_existing")]
    durs = [r["duration_s"] for r in per_job]
    report = {
        "schema": "paradee-voice/real-speaker-probe-synthesis/v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runtime": "ParadeeVoice(backend='continuous') -> ContinuousBackend (ONNX Runtime CPU)",
        "model_dir": str(model_dir),
        "assets_dir": str(assets_dir),
        "model_files": {
            "synthesis_int8_sha256": sha256_file(model_dir / "synthesis_int8.onnx") if (model_dir / "synthesis_int8.onnx").exists() else None,
            "encoder_int8_sha256": sha256_file(model_dir.parent / "encoder/encoder_int8.onnx") if (model_dir.parent / "encoder/encoder_int8.onnx").exists() else None,
        },
        "n_jobs_manifest": len(rows),
        "n_jobs_ok": len(per_job),
        "n_jobs_failed": len(failures),
        "n_refs": len(per_ref),
        "elapsed_s": round(time.time() - t_all, 1),
        "synth_s_total": round(float(sum(r.get("synth_s", 0.0) for r in ok)), 2),
        "audio_s_total": round(float(sum(r["duration_s"] for r in ok)), 2),
        "rtf_mean": round(float(np.mean([r["rtf"] for r in ok])), 4) if ok else None,
        "duration_s": {
            "mean": round(float(np.mean(durs)), 3) if durs else None,
            "min": round(float(np.min(durs)), 3) if durs else None,
            "max": round(float(np.max(durs)), 3) if durs else None,
            "total": round(float(np.sum(durs)), 1) if durs else None,
        },
        "sanity": {
            "n_nonfinite": int(sum(1 for r in per_job if r.get("nonfinite"))),
            "n_clipped": int(sum(1 for r in per_job if r.get("clipping_frac_ge_0.99", 0) > 0.0)),
            "max_peak": round(float(max([r.get("peak", 0.0) for r in per_job] or [0.0])), 4),
        },
        "per_ref": per_ref,
        "failures": failures,
        "per_job": per_job,
    }
    (root / "synthesis_report.json").write_text(json.dumps(report, indent=2) + "\n")
    log(f"done: {len(per_job)} ok / {len(failures)} failed in {report['elapsed_s']}s; "
        f"audio {report['audio_s_total']}s, rtf {report['rtf_mean']}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
