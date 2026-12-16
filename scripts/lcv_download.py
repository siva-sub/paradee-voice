#!/usr/bin/env python3
"""Download selected LibriVox Character Voices clips from the HF dataset."""
from __future__ import annotations
import argparse, json, shutil, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="/data/runs/lcv/selection.json")
    ap.add_argument("--root", default="/data/runs/lcv")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download
    root = Path(args.root); audio = root / "audio"; audio.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(args.selection))
    rows = [r for sp in ("test", "val", "train") for r in sel["rows"][sp]]
    def one(r):
        dst = audio / f"{r['id']}.wav"
        if dst.exists() and dst.stat().st_size > 1000:
            return r["id"], "cached"
        p = hf_hub_download(repo_id=sel["dataset"], repo_type="dataset", filename=r["file_name"],
                            local_dir=str(root / "hf"))
        shutil.copyfile(p, dst)
        return r["id"], "ok"
    todo = [r for r in rows if not ((audio / f"{r['id']}.wav").exists() and (audio / f"{r['id']}.wav").stat().st_size > 1000)]
    print(f"rows {len(rows)} todo {len(todo)}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for f in as_completed(futs):
            rid, st = f.result(); done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} {rid} {st}", flush=True)
    print("done", len(rows), flush=True)

if __name__ == "__main__":
    main()
