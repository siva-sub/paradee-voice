#!/usr/bin/env python3
"""Prepare the real-speaker external probe (LibriTTS-R dev.clean subset).

Downloads the two LibriTTS-R ``dev.clean`` parquet shards that hold the chosen
six unseen speakers (3 F / 3 M), extracts natural reference clips and anchor
utterances, constructs reference-length / noisy-reference conditions, and
writes synthesis manifests for:

  * real-speaker primary probe : 6 speakers x 20 heldout_200 target sentences
  * real-speaker sensitivity   : 4 speakers x 5 targets x 5 reference conditions
                                 (3 s, 10 s, AWGN 10 dB, AWGN 5 dB, competing
                                 speaker at 10 dB SIR) + the clean 7 s baseline
  * synthetic control          : 8 Kokoro voices x same 20 targets, using the
                                 same single-reference ONNX runtime protocol

All target texts/phonemes come from the upstream ``heldout_200.jsonl`` first
20 rows (same sentences as the Phase-1 compact ONNX pilot), so text quality is
controlled and synthetic/real results are directly comparable.

Run locally (system python3 has pyarrow; stdlib ``wave`` for audio):
  python3 scripts/real_speaker_prepare.py --out results/real_speaker_probe/data

Outputs (relative to --out):
  refs/<speaker>/ref_{main,short,long,noisy10,noisy5,speech10}.wav
  refs/kokoro_<voice>/ref_0.wav
  real_anchor/<speaker>/ua_000.wav .. ua_019.wav
  heldout_targets.jsonl        target_id, text, phonemes, n_words
  probe_manifest.jsonl         one row per synthesis job
  real_anchor_manifest.jsonl   anchor utterance metadata + transcript
  dataset_provenance.json      source, revision, hashes, selection, licences
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

DATASET_REPO = "mythicinfinity/libritts_r"
DATASET_REVISION = "0d1718db351207d5a493135a62d5ed8cc4733830"  # 2024-02-09
DATASET_LICENSE = "CC BY 4.0"
DATASET_CITATION = (
    "Koizumi, Y., Zen, H., Karita, S., Yatabe, K., Narita, T., & Toda, T. (2023). "
    "LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus. Interspeech 2023. "
    "Derived from LibriTTS (Zen et al., 2019) / LibriSpeech (Panayotov et al., 2015) "
    "read LibriVox public-domain audiobooks."
)
SHARD_FILES = {
    0: ("data/dev.clean/dev.clean-00000-of-00004.parquet",
        "9a28bb17d91a289abf81196d95d9bc2de644166d3e95eb81b5c6c4a51aa1c23f"),
    1: ("data/dev.clean/dev.clean-00001-of-00004.parquet",
        "1e6518ed09a46dc23de23af5adc565dfd2e3903160403d7e03e9e760dbdaf1ea"),
}
SPEAKERS_TXT_URL = (
    "https://huggingface.co/datasets/s3prl/librispeech_metadata/resolve/main/SPEAKERS.TXT"
)

# Selected unseen LibriTTS-R dev.clean speakers (3 M / 3 F); all have >= 150
# dev.clean utterances. Gender and LibriVox reader name from LibriSpeech
# SPEAKERS.TXT (verified at run time).
SPEAKERS = [
    {"id": "3752", "gender": "M", "name": "Mark Welch", "shard": 0},
    {"id": "2803", "gender": "M", "name": "aquielisunari", "shard": 0},
    {"id": "2086", "gender": "M", "name": "Nicodemus", "shard": 1},
    {"id": "2035", "gender": "F", "name": "Sharon Bautista", "shard": 0},
    {"id": "5895", "gender": "F", "name": "iamartin", "shard": 0},
    {"id": "1988", "gender": "F", "name": "Ransom", "shard": 1},
]
SENSITIVITY_SPEAKERS = ["3752", "2803", "2035", "1988"]  # 2 M / 2 F
SENSITIVITY_CONDITIONS = [
    "ref_short", "ref_long", "ref_noisy10", "ref_noisy5", "ref_speech10",
]
SYNTH_VOICES = [
    # (voice, split) -- same 8 voices / split as the Phase-1 compact ONNX pilot.
    ("af_nicole", "dev"), ("am_michael", "dev"), ("bf_alice", "dev"), ("bm_lewis", "dev"),
    ("af_bella", "test"), ("am_fenrir", "test"), ("bf_emma", "test"), ("bm_george", "test"),
]
REF_LENGTH_TARGETS = (3.0, 7.0, 10.0)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(f"[prepare {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_wav_bytes(b: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(b), "rb") as w:
        assert w.getnchannels() == 1, f"expected mono, got {w.getnchannels()} channels"
        sr = w.getframerate()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
        v = np.where(v >= (1 << 23), v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"unsupported sample width {sw}")
    return x, sr


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
        assert w.getnchannels() == 1
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
        v = np.where(v >= (1 << 23), v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"unsupported sample width {sw}")
    return x, sr


def write_wav(path: str | Path, x: np.ndarray, sr: int = 24000) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = np.clip(x, -1.0, 1.0)
    pcm = np.round(x * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def download(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        got = sha256_file(dest)
        if expected_sha256 is None or got == expected_sha256:
            log(f"cached {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
            return dest
        log(f"cached {dest.name} hash mismatch; re-downloading")
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total and done // (50 << 20) != (done - len(chunk)) // (50 << 20):
                        log(f"  {dest.name}: {done/1e6:.0f}/{total/1e6:.0f} MB")
    os.replace(tmp, dest)
    if expected_sha256 is not None:
        got = sha256_file(dest)
        if got != expected_sha256:
            raise RuntimeError(f"sha256 mismatch for {dest.name}: {got} != {expected_sha256}")
    log(f"downloaded {dest.name} ({dest.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s)")
    return dest


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def peak_guard(x: np.ndarray, limit: float = 0.98) -> np.ndarray:
    p = float(np.max(np.abs(x))) if x.size else 0.0
    if p > limit:
        x = x * (limit / p)
    return x.astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset extraction
# ---------------------------------------------------------------------------


def extract_rows(shards: list[Path], speakers: set[str], rows_dir: Path, cache: Path) -> list[dict]:
    """Extract selected speakers' rows to temporary 24 kHz WAVs; return metadata."""
    meta_path = cache / "rows_meta.json"
    if meta_path.exists():
        rows = json.loads(meta_path.read_text())
        if all((rows_dir / f"{r['uid']}.wav").exists() for r in rows):
            log(f"reusing {len(rows)} extracted rows from {cache}")
            return rows
    rows: list[dict] = []
    for sp in sorted(shards):
        t0 = time.time()
        pf = pq.ParquetFile(sp)
        for rg in range(pf.metadata.num_row_groups):
            meta = pf.read_row_group(rg, columns=[
                "speaker_id", "id", "text_normalized", "text_original", "path",
            ]).to_pylist()
            idx = [i for i, m in enumerate(meta) if str(m["speaker_id"]) in speakers]
            if not idx:
                continue
            aud = pf.read_row_group(rg, columns=["audio"]).column("audio")
            for i in idx:
                m = meta[i]
                a = aud[i].as_py()
                raw = a["bytes"] if isinstance(a, dict) else a
                x, sr = read_wav_bytes(raw)
                uid = str(m["id"])
                dst = rows_dir / f"{uid}.wav"
                write_wav(dst, x, sr)
                rows.append({
                    "uid": uid,
                    "speaker_id": str(m["speaker_id"]),
                    "text": m["text_normalized"],
                    "text_original": m["text_original"],
                    "source_path": m["path"],
                    "duration_s": round(len(x) / sr, 4),
                    "sr": int(sr),
                    "wav": f"{uid}.wav",
                })
        log(f"extracted from {sp.name} in {time.time()-t0:.1f}s (total rows {len(rows)})")
    rows.sort(key=lambda r: (r["speaker_id"], r["uid"]))
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(rows, indent=1))
    return rows


# ---------------------------------------------------------------------------
# Reference / anchor selection
# ---------------------------------------------------------------------------


def pick_by_duration(rows: list[dict], lo: float, hi: float, target: float,
                     exclude: set[str], uid_prefix: str = "") -> dict | None:
    cands = [r for r in rows if r["uid"] not in exclude and lo <= r["duration_s"] <= hi
             and (not uid_prefix or r["uid"].startswith(uid_prefix))]
    if not cands:
        return None
    return min(cands, key=lambda r: (abs(r["duration_s"] - target), r["uid"]))


def build_long_ref(rows: list[dict], main: dict, exclude: set[str], target: float = 10.0) -> list[dict]:
    """Pick natural ~10 s reference: a single 9.5-10.5 s utterance if available,
    else concatenate the main clip with 1-3 natural utterances (0.35 s pauses)."""
    singles = [r for r in rows if r["uid"] not in exclude and 9.5 <= r["duration_s"] <= 10.5]
    if singles:
        return [min(singles, key=lambda r: (abs(r["duration_s"] - target), r["uid"]))]
    parts = [main]
    used = {main["uid"]} | exclude
    total = main["duration_s"]
    # Prefer short natural utterances (1.5-4 s) to top up the 7 s main clip.
    cands = sorted([r for r in rows if r["uid"] not in used and 1.2 <= r["duration_s"] <= 4.5],
                   key=lambda r: (abs(r["duration_s"] - 2.6), r["uid"]))
    for c in cands:
        new_total = total + 0.35 + c["duration_s"]
        if new_total <= 10.7:
            parts.append(c)
            used.add(c["uid"])
            total = new_total
            if total >= 9.5:
                break
    if total < 9.5:
        for c in sorted([r for r in rows if r["uid"] not in used and 3.0 <= r["duration_s"] <= 7.0],
                        key=lambda r: (-r["duration_s"], r["uid"])):
            new_total = total + 0.35 + c["duration_s"]
            if new_total <= 10.9:
                parts.append(c)
                used.add(c["uid"])
                total = new_total
                if total >= 9.5:
                    break
    return parts


def concat_parts(parts: list[dict], rows_dir: Path, gap_s: float = 0.35, sr: int = 24000) -> np.ndarray:
    gap = np.zeros(int(round(gap_s * sr)), dtype=np.float32)
    chunks = []
    for i, p in enumerate(parts):
        x, _ = read_wav(rows_dir / p["wav"])
        if i:
            chunks.append(gap)
        chunks.append(x)
    return np.concatenate(chunks)


def select_anchors(rows: list[dict], exclude: set[str], n: int | None = 20) -> list[dict]:
    cands = sorted([r for r in rows if r["uid"] not in exclude and 3.0 <= r["duration_s"] <= 12.0],
                   key=lambda r: r["uid"])
    if len(cands) < (n or 20):
        cands = sorted([r for r in rows if r["uid"] not in exclude and 2.0 <= r["duration_s"] <= 15.0],
                       key=lambda r: r["uid"])
    if n is None:
        return cands
    if len(cands) <= n:
        return cands
    idx = np.unique(np.round(np.linspace(0, len(cands) - 1, n)).astype(int))
    return [cands[i] for i in idx]


def make_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    n = rng.standard_normal(len(x)).astype(np.float32)
    alpha = rms(x) / max(rms(n), 1e-9) / (10.0 ** (snr_db / 20.0))
    return x + alpha * n


def mix_interference(x: np.ndarray, inter: np.ndarray, sir_db: float = 10.0) -> np.ndarray:
    if len(inter) < len(x):
        reps = int(math.ceil(len(x) / len(inter)))
        inter = np.tile(inter, reps)
    inter = inter[:len(x)].astype(np.float32)
    alpha = rms(x) / max(rms(inter), 1e-9) / (10.0 ** (sir_db / 20.0))
    return x + alpha * inter


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/real_speaker_probe/data"))
    ap.add_argument("--cache", default="/tmp/libritts_r_probe")
    ap.add_argument("--tmp-rows", default="/tmp/libritts_r_probe/rows")
    ap.add_argument("--synth-refs", default=str(REPO / "results/onnx_pilot/refs"))
    ap.add_argument("--heldout", default=str(REPO / "vendor/paradee/training/data/heldout_200.jsonl"))
    ap.add_argument("--n-targets", type=int, default=20)
    ap.add_argument("--n-anchors", type=int, default=20)
    ap.add_argument("--n-sens-targets", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if args.force and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows_dir = Path(args.tmp_rows)
    rows_dir.mkdir(parents=True, exist_ok=True)

    # ---- download dataset shards (pinned revision, sha256-verified) --------
    shard_paths = []
    for idx in sorted({s["shard"] for s in SPEAKERS}):
        rel, sha = SHARD_FILES[idx]
        url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}/{rel}"
        shard_paths.append(download(url, cache / Path(rel).name, sha))
    speakers_txt = download(SPEAKERS_TXT_URL, cache / "SPEAKERS.TXT")

    # ---- verify speaker metadata against SPEAKERS.TXT ----------------------
    spk_info = {}
    for line in speakers_txt.read_text(errors="replace").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 5 and parts[0].isdigit():
            spk_info[parts[0]] = {"gender": parts[1], "subset": parts[2], "name": parts[4]}
    for s in SPEAKERS:
        info = spk_info.get(s["id"])
        if info is None:
            raise RuntimeError(f"speaker {s['id']} not found in SPEAKERS.TXT")
        if info["gender"] != s["gender"] or info["name"] != s["name"]:
            raise RuntimeError(f"SPEAKERS.TXT mismatch for {s['id']}: {info} vs {s}")
        if info["subset"] != "dev-clean":
            raise RuntimeError(f"speaker {s['id']} subset is {info['subset']}, expected dev-clean")
    log(f"speaker metadata verified for {len(SPEAKERS)} speakers")

    # ---- extract selected speakers' rows -----------------------------------
    all_rows = extract_rows(shard_paths, {s["id"] for s in SPEAKERS}, rows_dir, cache)
    by_spk = {s["id"]: [r for r in all_rows if r["speaker_id"] == s["id"]] for s in SPEAKERS}
    for s in SPEAKERS:
        log(f"speaker {s['id']} ({s['gender']}, {s['name']}): {len(by_spk[s['id']])} rows")

    # ---- synthetic control reference clips (single ref_0 per Kokoro voice) --
    synth_refs_out = {}
    for voice, split in SYNTH_VOICES:
        src = Path(args.synth_refs) / voice / "ref_0.wav"
        if not src.exists():
            raise FileNotFoundError(f"missing synthetic reference {src}")
        dst = out / "refs" / f"kokoro_{voice}" / "ref_0.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copyfile(src, dst)
        x, sr = read_wav(dst)
        synth_refs_out[voice] = {"path": f"refs/kokoro_{voice}/ref_0.wav", "duration_s": round(len(x) / sr, 3), "sr": sr, "split": split}

    # ---- target sentences (first 20 heldout_200, same as Phase-1 pilot) -----
    held = [json.loads(l) for l in open(args.heldout, encoding="utf-8")][: args.n_targets]
    onnx_pilot = REPO / "results/onnx_pilot/manifest.jsonl"
    if onnx_pilot.exists():
        pilot = [json.loads(l) for l in open(onnx_pilot, encoding="utf-8")]
        for h in held:
            matches = [r for r in pilot if r["id"] == h["id"]]
            if matches:
                assert matches[0]["text"] == h["text"], f"text mismatch for {h['id']}"
                assert matches[0]["phonemes"] == h["phonemes"], f"phoneme mismatch for {h['id']}"
    targets = []
    for h in held:
        targets.append({
            "target_id": h["id"],
            "text": h["text"],
            "phonemes": h["phonemes"],
            "n_words": len(str(h["text"]).split()),
        })
    (out / "heldout_targets.jsonl").write_text("\n".join(json.dumps(t) for t in targets) + "\n")
    sens_targets = targets[: args.n_sens_targets]
    log(f"targets: {len(targets)} heldout sentences ({targets[0]['target_id']}..{targets[-1]['target_id']}); sensitivity subset {len(sens_targets)}")

    # ---- per-speaker references + anchors -----------------------------------
    manifest: list[dict] = []
    anchor_manifest: list[dict] = []
    prov_speakers: list[dict] = []
    ref_cache: dict[str, dict[str, tuple[np.ndarray, int]]] = {}
    ref_main_float: dict[str, np.ndarray] = {}

    # First pass: choose ref_main for every speaker (needed for competing-speaker mix).
    chosen_main: dict[str, dict] = {}
    used_uids: dict[str, set[str]] = {}
    for s in SPEAKERS:
        sid = s["id"]
        rows = by_spk[sid]
        main = pick_by_duration(rows, 6.0, 8.5, REF_LENGTH_TARGETS[1], set())
        if main is None:
            main = pick_by_duration(rows, 5.0, 9.5, REF_LENGTH_TARGETS[1], set())
        if main is None:
            raise RuntimeError(f"no suitable ~7 s reference for speaker {sid}")
        chosen_main[sid] = main
        used_uids[sid] = {main["uid"]}
        x, sr = read_wav(rows_dir / main["wav"])
        ref_main_float[sid] = x.astype(np.float32)
        ref_cache[sid] = {"ref_main": (x.astype(np.float32), sr)}

    for s in SPEAKERS:
        sid = s["id"]
        rows = by_spk[sid]
        main = chosen_main[sid]
        used = used_uids[sid]
        spk_dir = out / "refs" / sid
        spk_dir.mkdir(parents=True, exist_ok=True)
        conditions = {"ref_main": {"parts": [main], "kind": "natural"}}
        if sid in SENSITIVITY_SPEAKERS:
            short = pick_by_duration(rows, 2.5, 3.5, REF_LENGTH_TARGETS[0], used)
            if short is None:
                short = pick_by_duration(rows, 2.0, 4.0, REF_LENGTH_TARGETS[0], used)
            if short is None:
                raise RuntimeError(f"no ~3 s reference for speaker {sid}")
            used.add(short["uid"])
            long_parts = build_long_ref(rows, main, used, REF_LENGTH_TARGETS[2])
            for p in long_parts:
                used.add(p["uid"])
            conditions["ref_short"] = {"parts": [short], "kind": "natural"}
            conditions["ref_long"] = {"parts": long_parts, "kind": "natural"}
            # Noisy / interfering references derived from ref_main.
            x = ref_main_float[sid]
            rng = np.random.default_rng(args.seed + int(sid) * 101 + 1)
            awgn10 = peak_guard(make_awgn(x, 10.0, rng))
            awgn5 = peak_guard(make_awgn(x, 5.0, rng))
            # Competing speaker: use the next selected speaker's clean ref_main.
            others = [o["id"] for o in SPEAKERS if o["id"] != sid]
            inter_sid = next((o for o in others if o in SENSITIVITY_SPEAKERS), others[0])
            inter = ref_main_float[inter_sid]
            speech10 = peak_guard(mix_interference(x, inter, sir_db=10.0))
            conditions["ref_noisy10"] = {"array": awgn10, "kind": "awgn_10db", "snr_db": 10.0}
            conditions["ref_noisy5"] = {"array": awgn5, "kind": "awgn_5db", "snr_db": 5.0, "interference_speaker": None}
            conditions["ref_noisy5"]["interference_speaker"] = None
            conditions["ref_speech10"] = {"array": speech10, "kind": "competing_speaker_10db_sir", "sir_db": 10.0, "interference_speaker": inter_sid}
        else:
            conditions["ref_noisy5"] = None  # placeholder to keep order? removed below

        # Write reference WAVs and build manifest rows.
        ref_info = {}
        for cond, spec in conditions.items():
            if spec is None:
                continue
            if "array" in spec:
                x = spec["array"]
                sr = 24000
            else:
                x = concat_parts(spec["parts"], rows_dir, gap_s=0.35, sr=24000)
                sr = 24000
            dst = spk_dir / f"{cond}.wav"
            write_wav(dst, x, sr)
            ref_info[cond] = {
                "path": f"refs/{sid}/{cond}.wav",
                "duration_s": round(len(x) / sr, 3),
                "kind": spec["kind"],
                "source_uids": [p["uid"] for p in spec.get("parts", [])],
                "source_texts": [p["text"] for p in spec.get("parts", [])],
                "source_durations_s": [p["duration_s"] for p in spec.get("parts", [])],
            }
            for k in ("snr_db", "sir_db", "interference_speaker"):
                if k in spec:
                    ref_info[cond][k] = spec[k]
            ref_cache[sid][cond] = (x.astype(np.float32), sr)

        # Anchors: real utterances not used in any reference condition.
        anchors = select_anchors(rows, used, n=args.n_anchors)
        if len(anchors) < 10:
            raise RuntimeError(f"too few anchor utterances for speaker {sid}: {len(anchors)}")
        adir = out / "real_anchor" / sid
        adir.mkdir(parents=True, exist_ok=True)
        for j, r in enumerate(anchors):
            x, sr = read_wav(rows_dir / r["wav"])
            write_wav(adir / f"ua_{j:03d}.wav", x, sr)
            anchor_manifest.append({
                "id": f"ua_{j:03d}", "speaker_id": sid, "utterance_id": r["uid"],
                "text": r["text"], "duration_s": round(len(x) / sr, 3),
                "audio": f"real_anchor/{sid}/ua_{j:03d}.wav",
            })

        # ---- manifest rows: primary + sensitivity ---------------------------
        for k, t in enumerate(targets):
            manifest.append({
                "job_id": f"real/{sid}/{t['target_id']}",
                "domain": "real", "kind": "primary", "speaker_id": sid,
                "target_id": t["target_id"], "target_index": k,
                "condition": "ref_main", "ref_rel": f"refs/{sid}/ref_main.wav",
                "audio_rel": f"audio/real/{sid}/{t['target_id']}.wav",
                "text": t["text"], "phonemes": t["phonemes"], "n_words": t["n_words"],
                "split": "real",
            })
        if sid in SENSITIVITY_SPEAKERS:
            for cond in SENSITIVITY_CONDITIONS:
                for k, t in enumerate(sens_targets):
                    manifest.append({
                        "job_id": f"sens/{sid}/{cond}/{t['target_id']}",
                        "domain": "real", "kind": "sensitivity", "speaker_id": sid,
                        "target_id": t["target_id"], "target_index": k,
                        "condition": cond, "ref_rel": f"refs/{sid}/{cond}.wav",
                        "audio_rel": f"audio/sensitivity/{sid}/{cond}/{t['target_id']}.wav",
                        "text": t["text"], "phonemes": t["phonemes"], "n_words": t["n_words"],
                        "split": "real",
                    })
        prov_speakers.append({
            "speaker_id": sid, "label": f"lit_{sid}", "gender": s["gender"], "name": s["name"],
            "gender_source": "LibriSpeech SPEAKERS.TXT (reader name is the LibriVox account name)",
            "dataset_rows": len(rows), "refs": ref_info,
            "anchor_utterance_ids": [r["uid"] for r in anchors],
            "anchor_durations_s": [round(r["duration_s"], 3) for r in anchors],
        })
        log(f"speaker {sid}: ref_main {main['uid']} {main['duration_s']}s; conditions {list(ref_info)}; anchors {len(anchors)}")

    # ---- synthetic control manifest rows ------------------------------------
    for voice, split in SYNTH_VOICES:
        for k, t in enumerate(targets):
            manifest.append({
                "job_id": f"synth/{voice}/{t['target_id']}",
                "domain": "synthetic", "kind": "primary", "speaker_id": voice,
                "target_id": t["target_id"], "target_index": k,
                "condition": "ref_main", "ref_rel": synth_refs_out[voice]["path"],
                "audio_rel": f"audio/synth/{voice}/{t['target_id']}.wav",
                "text": t["text"], "phonemes": t["phonemes"], "n_words": t["n_words"],
                "split": split,
            })
    (out / "probe_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in manifest) + "\n")
    (out / "real_anchor_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in anchor_manifest) + "\n")

    n_real = sum(1 for r in manifest if r["domain"] == "real" and r["kind"] == "primary")
    n_sens = sum(1 for r in manifest if r["kind"] == "sensitivity")
    n_synth = sum(1 for r in manifest if r["domain"] == "synthetic")
    log(f"manifest rows: real primary {n_real}, sensitivity {n_sens}, synthetic {n_synth}")

    # ---- provenance ---------------------------------------------------------
    prov = {
        "schema": "paradee-voice/real-speaker-probe/v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": "Research external-validity probe of the Phase-1 offline continuous ONNX prototype on real unseen speakers; not a release artifact.",
        "dataset": {
            "name": "LibriTTS-R dev.clean subset",
            "hf_repo": DATASET_REPO,
            "hf_revision": DATASET_REVISION,
            "hf_url": f"https://huggingface.co/datasets/{DATASET_REPO}",
            "license": DATASET_LICENSE,
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "citation": DATASET_CITATION,
            "files": [
                {"path": rel, "sha256": sha, "bytes": (cache / Path(rel).name).stat().st_size}
                for idx, (rel, sha) in sorted(SHARD_FILES.items())
            ],
            "speakers_txt": {
                "url": SPEAKERS_TXT_URL,
                "sha256": sha256_file(speakers_txt),
                "note": "LibriSpeech speaker metadata (gender, subset, LibriVox reader name) used to verify speaker set/gender; dev.clean speaker IDs match LibriSpeech dev-clean.",
            },
            "split": "dev.clean (40 speakers in total; 6 selected)",
            "selection": "3 M + 3 F speakers with >= 150 dev.clean utterances from the two parquet shards holding them; deterministic duration-closest reference selection; deterministic evenly spaced anchors.",
            "consent_caveat": (
                "LibriTTS-R audio is read LibriVox public-domain audiobook speech (CC BY 4.0 corpus). "
                "Readers consented to public distribution of recordings, not explicitly to voice cloning; "
                "these cloned outputs are a research probe and must not be released or attributed to the speakers."
            ),
        },
        "targets": {
            "source": "vendor/paradee/training/data/heldout_200.jsonl (first 20 rows)",
            "provenance": "Upstream Paradee held-out prompts (WikiText-derived; research-only prompts, see docs/LICENSING.md). Same target IDs/texts/phonemes as the Phase-1 compact ONNX pilot (results/onnx_pilot/manifest.jsonl), verified by assertion.",
            "n_targets": len(targets),
            "sensitivity_subset": [t["target_id"] for t in sens_targets],
        },
        "synthesis_protocol": {
            "runtime": "paradee_voice.api.ParadeeVoice(backend='continuous', model_dir='/data/models/continuous_pilot', assets_dir='/data/assets/paradee_v13')",
            "model": "models/continuous_pilot/synthesis_int8.onnx + models/encoder/encoder_int8.onnx (exported Phase-1 compact ONNX bundle)",
            "reference_protocol": "single reference WAV per clone (runtime encode_reference: compact encoder embedding + explicit acoustic descriptors, 290-d feature)",
            "synthetic_control": "8 Kokoro voices, single ref_0.wav each, same runtime/script/targets as real speakers",
            "speed": 1.0,
        },
        "speakers": prov_speakers,
        "synthetic_control": {
            "voices": [{"voice": v, "split": sp, **synth_refs_out[v]} for v, sp in SYNTH_VOICES],
            "ref_source": "results/onnx_pilot/refs/<voice>/ref_0.wav (Kokoro-82M reference clips used by the Phase-1 compact ONNX pilot)",
            "teacher_audio": "volume path /data/runs/onnx_pilot_eval/teacher/<voice>/<voice>_<split>_<idx:03d>.wav (Kokoro-82M renders of the same 20 targets; idx = held_000..019)",
        },
        "reference_conditions": {
            "ref_main": "clean natural utterance closest to 7.0 s (6.0-8.5 s window)",
            "ref_short": "clean natural utterance closest to 3.0 s (2.5-3.5 s window)",
            "ref_long": "clean ~10 s reference: a single 9.5-10.5 s utterance if available, else ref_main concatenated with 1-3 natural utterances (0.35 s pauses)",
            "ref_noisy10": "ref_main + white Gaussian noise at 10 dB SNR (seed = {seed} + speaker*101 + 1)".format(seed=args.seed),
            "ref_noisy5": "ref_main + white Gaussian noise at 5 dB SNR (same seed stream)",
            "ref_speech10": "ref_main + another selected speaker's clean ref_main at 10 dB speech-to-interference ratio (interference_speaker per speaker)",
        },
        "heldout_200_source_license_note": "Upstream prompt texts are research-only (WikiText-derived); see docs/LICENSING.md. Target audio here is synthesized, not redistributed real audio.",
        "audio_format": "24 kHz mono PCM16 WAV",
        "seed": args.seed,
    }
    (out / "dataset_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")

    if not args.keep_tmp:
        # Remove the bulky temp row cache; selected WAVs are copied into --out.
        shutil.rmtree(rows_dir, ignore_errors=True)
    log(f"done; wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
