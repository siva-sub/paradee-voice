#!/usr/bin/env python3
"""Extract extra LibriTTS-R dev.clean speakers (shards 2/3) for real-domain mapper training."""
import io, json, sys, wave
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, requests

SHARDS = [Path("/tmp/libritts_extra/dev.clean-00002-of-00004.parquet"), Path("/tmp/libritts_extra/dev.clean-00003-of-00004.parquet")]
OUT = Path("results/real_extra"); OUT.mkdir(parents=True, exist_ok=True)
EXIST = {"3752", "2803", "2086", "2035", "5895", "1988"}
SPK_URL = "https://huggingface.co/datasets/s3prl/librispeech_metadata/resolve/main/SPEAKERS.TXT"
spk_txt = Path("/tmp/libritts_extra/SPEAKERS.TXT")
if not spk_txt.exists():
    spk_txt.write_bytes(requests.get(SPK_URL, timeout=120).content)
gender = {}
for line in spk_txt.read_text(errors="replace").splitlines():
    p = [x.strip() for x in line.split("|")]
    if len(p) >= 5 and p[0].isdigit():
        gender[p[0]] = p[1]
# count speakers
counts = {}
for sp in SHARDS:
    pf = pq.ParquetFile(sp)
    for rg in range(pf.metadata.num_row_groups):
        col = pf.read_row_group(rg, columns=["speaker_id"]).column("speaker_id").to_pylist()
        for sid in col:
            counts[str(sid)] = counts.get(str(sid), 0) + 1
cands = [(s, c) for s, c in counts.items() if c >= 60 and s not in EXIST and gender.get(s) in ("M", "F")]
cands.sort(key=lambda x: -x[1])
sel = []
for g in ("M", "F"):
    sel += [s for s, c in cands if gender[s] == g][:6]
sel = sorted(set(sel))
print("selected", [(s, gender[s], counts[s]) for s in sel])

def read_wav(raw):
    with wave.open(io.BytesIO(raw), "rb") as w:
        assert w.getnchannels() == 1
        sr = w.getframerate(); sw = w.getsampwidth(); data = w.readframes(w.getnframes())
    x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0 if sw == 2 else np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    return x, sr

def write_wav(path, x, sr):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

got = {s: [] for s in sel}
for sp in SHARDS:
    pf = pq.ParquetFile(sp)
    for rg in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["speaker_id", "id", "audio", "text_normalized"])
        spk = tbl.column("speaker_id").to_pylist(); ids = tbl.column("id").to_pylist(); aud = tbl.column("audio").to_pylist(); txt = tbl.column("text_normalized").to_pylist()
        for i, s in enumerate(spk):
            s = str(s)
            if s not in got or len(got[s]) >= 16: continue
            a = aud[i]; raw = a["bytes"] if isinstance(a, dict) else a
            x, sr = read_wav(raw); dur = len(x) / sr
            if dur < 1.5 or dur > 10.0: continue
            got[s].append({"id": str(ids[i]), "x": x, "sr": sr, "dur": dur, "text": txt[i]})
    print("after", sp.name, {s: len(got[s]) for s in sel})
manifest = {}
for s in sel:
    clips = sorted(got[s], key=lambda r: r["dur"])
    if len(clips) < 6: continue
    d = OUT / s; d.mkdir(exist_ok=True)
    # reference: longest clip 5.5-8.5 s else longest
    main = next((c for c in reversed(clips) if 5.5 <= c["dur"] <= 8.5), clips[-1])
    short = next((c for c in clips if 2.5 <= c["dur"] <= 4.0), clips[0])
    chosen = [c for c in clips if c is not main and c is not short][:10]
    rows = []
    for name, c in [("ref_main", main), ("ref_short", short)] + [(f"clip_{i:02d}", c) for i, c in enumerate(chosen)]:
        write_wav(d / f"{name}.wav", c["x"], c["sr"])
        rows.append({"file": f"{name}.wav", "id": c["id"], "dur": round(c["dur"], 2), "text": c["text"]})
    manifest[s] = {"speaker_id": s, "gender": gender[s], "n_utterances": counts[s], "ref_main": "ref_main.wav", "clips": rows}
    print(s, gender[s], "clips", len(rows), "ref_main", rows[0]["dur"])
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("speakers", len(manifest))
