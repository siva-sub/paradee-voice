#!/usr/bin/env python3
"""Build compact voice direction/design controller dataset and train it from scratch.

Data: Breeze TTS 2 reference clips (research/NC; used only as reference teacher)
and their natural-language design/direction instructions.  Targets are measured
from the reference audio: F0, speaking rate, RMS energy, whisper flag, and the
nearest compact-base voice (4 English voices).  The controller is a small hashed
n-gram MLP (~0.5M) that predicts prosody controls and a voice choice; it is
trained from scratch and exported to ONNX.  It is NOT a TTS model; it controls
the compact 8M Paradee base (8.46 MB) for direction/design.
"""
from __future__ import annotations
import argparse, json, math, re, zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VOICES = ["af_heart", "bf_isabella", "am_puck", "bm_fable"]
FEAT_DIM = 2048


def features(text: str) -> np.ndarray:
    text = text.lower().strip()
    toks = re.findall(r"[a-z0-9']+", text)
    grams = list(toks)
    for t in toks:
        for n in (3, 4, 5):
            for i in range(max(0, len(t) - n + 1)):
                grams.append(t[i:i+n])
    for a, b in zip(toks, toks[1:]):
        grams.append(a + "_" + b)
    v = np.zeros(FEAT_DIM, dtype=np.float32)
    for g in grams:
        v[zlib.crc32(g.encode()) % FEAT_DIM] += 1.0
    n = np.linalg.norm(v)
    if n > 0: v /= n
    return v


def _is_female(ins: str, f0: float) -> bool:
    s = ins.lower()
    fem = bool(re.search(r"\b(female|woman|girl|auntie|lady|mother|grandmother|daughter|sister|she|her)\b", s))
    male = bool(re.search(r"\b(male|man|boy|gentleman|father|grandfather|son|brother|he|his)\b", s))
    if fem and not male: return True
    if male and not fem: return False
    return f0 > 165.0


def design_voice(ins: str, f0: float) -> int:
    s = ins.lower()
    female = _is_female(ins, f0)
    uk = bool(re.search(r"british|uk\b|newsreader|refined|haughty|english accent", s))
    if female: return 1 if uk else 0
    return 3 if uk else 2


def measure(path: str, text: str) -> dict:
    import librosa, soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != 24000:
        y = librosa.resample(y, orig_sr=sr, target_sr=24000); sr = 24000
    dur = len(y) / sr
    f0, vflag, vprob = librosa.pyin(y, fmin=60, fmax=500, sr=sr, frame_length=2048, hop_length=256)
    f0v = f0[vflag & np.isfinite(f0)]
    f0_med = float(np.median(f0v)) if len(f0v) else 0.0
    words = len(re.findall(r"[A-Za-z']+", text))
    rate = words / max(dur, 0.1)
    rms_db = float(20 * np.log10(max(1e-9, float(np.sqrt(np.mean(y*y))))))
    return {"duration": round(dur, 3), "f0_med": round(f0_med, 2), "rate": round(rate, 3), "rms_db": round(rms_db, 2)}


def whisper_target(ins: str) -> float:
    s = ins.lower()
    return 1.0 if re.search(r"whisper|耳语|轻柔", s) else 0.0


def collect() -> list[dict]:
    jobs = {}
    for f in ["results/breeze/jobs_batch1.json", "results/breeze_ctrl_jobs.json", "results/breeze_dir_jobs.json", "results/breeze_lora_jobs.json"]:
        if not Path(f).exists(): continue
        for j in json.load(open(f)):
            jobs[j["id"]] = j
    rows = []
    def add(jid, audio, ref=None, split="train", mode="design"):
        if jid not in jobs or not Path(audio).exists(): return
        j = jobs[jid]
        ins = j.get("instruction", "")
        text = j["text"]
        m = measure(audio, text)
        m.update({"id": jid, "audio": audio, "text": text, "instruction": ins, "mode": mode, "split": split})
        if mode == "design":
            m["female"] = _is_female(ins, m["f0_med"])
            m["voice"] = design_voice(ins, m["f0_med"])
            m["whisper"] = whisper_target(ins)
        else:
            rm = measure(ref, j.get("ref_text", ""))
            m["ref_audio"] = ref; m["ref_meas"] = rm
            m["d_pitch"] = round(12 * math.log2(max(1.0, m["f0_med"]) / max(1.0, rm["f0_med"])), 3) if rm["f0_med"] and m["f0_med"] else 0.0
            m["rate_ratio"] = round(m["rate"] / max(0.1, rm["rate"]), 3)
            m["d_energy"] = round(m["rms_db"] - rm["rms_db"], 3)
            m["whisper"] = whisper_target(ins)
        rows.append(m)
    # Design: batch1 + btr train; ctrl held out
    for jid in ["design_en_warm_woman","design_en_sg_auntie","design_en_old_storyteller","design_en_newsreader","design_en_haughty"]:
        add(jid, f"results/breeze/out1/{jid}.wav", split="train", mode="design")
    for i in range(18):
        jid = f"btr_design_{i:02d}"
        add(jid, f"results/breeze/btr/breeze_audio/breeze_{jid}.wav", split="train" if i < 12 else "skip", mode="design")
    for i in range(11):
        jid = f"c_en_{['warm_woman','bright_woman','haughty_woman','old_woman','brit_man','deep_old_man','young_man','whisper_man','sad_woman','angry_man','sg_auntie'][i]}"
        add(jid, f"results/breeze/ctrl/{jid}.wav", split="eval", mode="design")
    # Direction: d_* train; batch1 serious/excited/whisper train, sad/sg_auntie eval
    refs = {"news": "results/breeze/out1/design_en_newsreader.wav", "sg": "results/breeze/out1/design_en_sg_auntie.wav"}
    for ref, rap in refs.items():
        for i in range(6):
            jid = f"d_{ref}_{i:02d}"
            add(jid, f"results/breeze/dir/{jid}.wav", ref=rap, split="train", mode="direction")
    for jid, split in [("direction_en_serious","train"),("direction_en_excited","train"),("direction_en_whisper","train"),("direction_en_sad","eval"),("direction_en_sg_auntie","eval")]:
        add(jid, f"results/breeze/out1/{jid}.wav", ref="results/private_voice/ref_main.wav", split=split, mode="direction")
    return rows


def build():
    rows = [r for r in collect() if r["split"] != "skip"]
    design = [r for r in rows if r["mode"] == "design" and r["split"] == "train"]
    f0_f = np.median([r["f0_med"] for r in design if r["female"]]); f0_m = np.median([r["f0_med"] for r in design if not r["female"]])
    med_db = float(np.median([r["rms_db"] for r in design]))
    for r in rows:
        if r["mode"] == "design":
            gmed = f0_f if r["female"] else f0_m
            r["pitch_delta"] = round(12 * math.log2(max(1.0, r["f0_med"]) / max(1.0, gmed)), 3)
            r["energy_offset"] = round(r["rms_db"] - med_db, 3)
    out = {"rows": rows, "stats": {"f0_female_med": f0_f, "f0_male_med": f0_m, "rms_db_med": med_db}}
    Path("results/control").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("results/control/dataset.json", "w"), indent=1)
    print("rows", len(rows), "design train/eval", sum(r['mode']=='design' and r['split']=='train' for r in rows), sum(r['mode']=='design' and r['split']=='eval' for r in rows), "direction train/eval", sum(r['mode']=='direction' and r['split']=='train' for r in rows), sum(r['mode']=='direction' and r['split']=='eval' for r in rows))
    print(json.dumps(out["stats"], indent=1))


def train():
    import torch, torch.nn as nn
    torch.manual_seed(42); np.random.seed(42)
    data = json.load(open("results/control/dataset.json")); rows = data["rows"]
    design_tr = [r for r in rows if r["mode"] == "design" and r["split"] == "train"]
    design_ev = [r for r in rows if r["mode"] == "design" and r["split"] == "eval"]
    dir_tr = [r for r in rows if r["mode"] == "direction" and r["split"] == "train"]
    dir_ev = [r for r in rows if r["mode"] == "direction" and r["split"] == "eval"]
    def X(rs): return torch.tensor(np.stack([features(r["instruction"]) for r in rs]), dtype=torch.float32)
    def Y(rs, keys): return torch.tensor(np.array([[r[k] for k in keys] for r in rs], dtype=np.float32))
    class MLP(nn.Module):
        def __init__(self, out_dim):
            super().__init__(); self.net = nn.Sequential(nn.Linear(FEAT_DIM, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, out_dim))
        def forward(self, x): return self.net(x)
    # design: [voice logits(4), pitch_delta, rate, energy_offset, whisper_logit]
    dkeys = ["pitch_delta", "rate", "energy_offset"]
    dm = np.array([[r[k] for k in dkeys] for r in design_tr], dtype=np.float32)
    dmean, dstd = dm.mean(0), dm.std(0) + 1e-6
    Xd, Xde = X(design_tr), X(design_ev)
    voice = torch.tensor([r["voice"] for r in design_tr]); voice_e = torch.tensor([r["voice"] for r in design_ev])
    reg = torch.tensor((np.array([[r[k] for k in dkeys] for r in design_tr], dtype=np.float32) - dmean) / dstd)
    wh = torch.tensor([r["whisper"] for r in design_tr]); wh_e = torch.tensor([r["whisper"] for r in design_ev])
    design = MLP(8); opt = torch.optim.AdamW(design.parameters(), lr=3e-3, weight_decay=2e-2)
    for ep in range(600):
        opt.zero_grad(); o = design(Xd)
        loss = nn.functional.cross_entropy(o[:, :4], voice) + nn.functional.mse_loss(o[:, 4:7], reg) + 0.2 * nn.functional.binary_cross_entropy_with_logits(o[:, 7], wh)
        loss.backward(); opt.step()
    with torch.no_grad():
        o = design(Xde); acc = (o[:, :4].argmax(1) == voice_e).float().mean().item()
        pred = o[:, 4:7].numpy() * dstd + dmean
        design_mae = np.abs(pred - np.array([[r[k] for k in dkeys] for r in design_ev], dtype=np.float32)).mean(0).tolist()
        design_wacc = ((torch.sigmoid(o[:, 7]) > 0.5).float() == wh_e).float().mean().item()
    print("design eval: voice acc", round(acc, 3), "MAE pitch/rate/db", [round(x, 3) for x in design_mae], "whisper acc", round(design_wacc, 3))
    # direction: [d_pitch, log_rate_ratio, d_energy, whisper_logit]
    rkeys = ["d_pitch", "rate_ratio", "d_energy"]
    rm = np.array([[r["d_pitch"], math.log(r["rate_ratio"]), r["d_energy"]] for r in dir_tr], dtype=np.float32)
    rmean, rstd = rm.mean(0), rm.std(0) + 1e-6
    Xr, Xre = X(dir_tr), X(dir_ev)
    rreg = torch.tensor((np.array([[r["d_pitch"], math.log(r["rate_ratio"]), r["d_energy"]] for r in dir_tr], dtype=np.float32) - rmean) / rstd)
    wr = torch.tensor([r["whisper"] for r in dir_tr]); wr_e = torch.tensor([r["whisper"] for r in dir_ev])
    direction = MLP(4); opt2 = torch.optim.AdamW(direction.parameters(), lr=3e-3, weight_decay=2e-2)
    for ep in range(600):
        opt2.zero_grad(); o = direction(Xr)
        loss = nn.functional.mse_loss(o[:, :3], rreg) + 0.2 * nn.functional.binary_cross_entropy_with_logits(o[:, 3], wr)
        loss.backward(); opt2.step()
    with torch.no_grad():
        o = direction(Xre); pred = o[:, :3].numpy() * rstd + rmean
        true = np.array([[r["d_pitch"], math.log(r["rate_ratio"]), r["d_energy"]] for r in dir_ev], dtype=np.float32)
        dir_mae = np.abs(pred - true).mean(0).tolist(); dir_wacc = ((torch.sigmoid(o[:, 3]) > 0.5).float() == wr_e).float().mean().item()
    print("direction eval: MAE pitch/lograte/db", [round(x, 3) for x in dir_mae], "whisper acc", round(dir_wacc, 3))
    class Controller(nn.Module):
        def __init__(self):
            super().__init__(); self.design = design; self.direction = direction
            self.register_buffer("dmean", torch.tensor(dmean)); self.register_buffer("dstd", torch.tensor(dstd))
            self.register_buffer("rmean", torch.tensor(rmean)); self.register_buffer("rstd", torch.tensor(rstd))
        def forward(self, feat, mode):
            # mode: 0 design, 1 direction; returns 8 design + 4 direction values (normalized reg -> physical)
            do = self.design(feat); ro = self.direction(feat)
            d = torch.cat([do[:, :4], do[:, 4:7] * self.dstd + self.dmean, do[:, 7:8]], dim=1)
            r = torch.cat([ro[:, :3] * self.rstd + self.rmean, ro[:, 3:4]], dim=1)
            return torch.where(mode[:, None] > 0.5, torch.cat([torch.zeros_like(d[:, :8]), r], dim=1), torch.cat([d, torch.zeros_like(r)], dim=1))
    ctrl = Controller().eval()
    Path("models/voice_control").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": ctrl.state_dict(), "design_mean": dmean.tolist(), "design_std": dstd.tolist(), "dir_mean": rmean.tolist(), "dir_std": rstd.tolist(), "voices": VOICES, "stats": data["stats"], "feat_dim": FEAT_DIM}, "models/voice_control/controller.pt")
    try:
        import onnx
        dummy = torch.zeros(1, FEAT_DIM); dm = torch.zeros(1)
        torch.onnx.export(ctrl, (dummy, dm), "models/voice_control/controller.onnx", input_names=["features", "mode"], output_names=["controls"], dynamic_axes={"features": {0: "batch"}, "mode": {0: "batch"}, "controls": {0: "batch"}}, opset_version=17)
        import onnx
        m = onnx.load("models/voice_control/controller.onnx", load_external_data=True)
        onnx.save_model(m, "models/voice_control/controller.onnx", save_as_external_data=False)
        for p in ["models/voice_control/controller.onnx.data"]:
            if Path(p).exists(): Path(p).unlink()
        print("exported onnx (single file)")
    except Exception as e:
        print("onnx export skipped:", e)
    json.dump({"design_eval": {"voice_acc": acc, "mae_pitch_semitones_rate_wps_energy_db": design_mae, "whisper_acc": design_wacc, "n_eval": len(design_ev)}, "direction_eval": {"mae_pitch_semitones_lograte_energy_db": dir_mae, "whisper_acc": dir_wacc, "n_eval": len(dir_ev)}, "n_design_train": len(design_tr), "n_direction_train": len(dir_tr), "controller_params": sum(p.numel() for p in ctrl.parameters())}, open("models/voice_control/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "train", "all"]); args = ap.parse_args()
    if args.cmd in ("build", "all"): build()
    if args.cmd in ("train", "all"): train()
