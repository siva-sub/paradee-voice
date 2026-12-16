#!/usr/bin/env python3
"""Train compact voice-design + intonation controller v2 from Breeze TTS 2 measurements.

Adds utterance-level intonation targets (F0 range/std, final contour slope,
energy variation) and text features (punctuation/emphasis cues) to the v1 design/
direction controller.  Small-n pilot; from scratch; no Breeze weights used.
"""
from __future__ import annotations
import argparse, json, math, re
from pathlib import Path
import numpy as np
from control_build import features, _is_female, design_voice, whisper_target, measure

ROOT = Path(__file__).resolve().parent.parent
VOICES = ["af_heart", "bf_isabella", "am_puck", "bm_fable"]

def utt_stats(path, text, ins):
    import librosa, soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != 24000: y = librosa.resample(y, orig_sr=sr, target_sr=24000); sr = 24000
    dur = len(y) / sr
    f0, vflag, vprob = librosa.pyin(y, fmin=60, fmax=500, sr=sr, frame_length=2048, hop_length=256)
    st = 12 * np.log2(np.maximum(f0, 1.0) / 100.0)
    v = vflag & np.isfinite(f0) & (f0 > 0)
    stv = st[v]
    f0_med = float(np.median(f0[v])) if v.any() else 0.0
    st_med = float(np.median(stv)) if len(stv) else 0.0
    range_st = float(np.std(stv)) if len(stv) else 0.0
    k = max(1, int(0.2 * len(stv)))
    final_slope = float(np.mean(stv[-k:]) - np.mean(stv)) if len(stv) > 2 else 0.0
    hop = 256; nfr = max(1, len(y) // hop); rms = np.array([np.sqrt(np.mean(y[i*hop:(i+1)*hop]**2)+1e-12) for i in range(nfr)])
    db = 20 * np.log10(rms + 1e-9)
    rms_db = float(10 * np.log10(np.mean(y*y) + 1e-12))
    energy_var = float(np.std(db))
    pause_ratio = float(np.mean(db < (np.median(db) - 18.0)))
    words = len(re.findall(r"[A-Za-z']+", text))
    return {"duration": round(dur, 2), "f0_med": round(f0_med, 2), "pitch_st": round(st_med, 2), "range_st": round(range_st, 3), "final_slope": round(final_slope, 3), "rate": round(words / max(dur, 0.1), 3), "rms_db": round(rms_db, 2), "energy_var": round(energy_var, 2), "pause_ratio": round(pause_ratio, 3), "whisper": whisper_target(ins)}

def collect():
    jobs = {}
    for f in ["results/breeze/jobs_batch1.json","results/breeze_ctrl_jobs.json","results/breeze_dir_jobs.json","results/breeze_lora_jobs.json","results/breeze_expr_jobs.json"]:
        if Path(f).exists():
            for j in json.load(open(f)): jobs[j["id"]] = j
    rows = []
    def add(jid, audio, split="train", mode="design", ref=None):
        if jid not in jobs or not Path(audio).exists(): return
        j = jobs[jid]; ins = j.get("instruction", ""); text = j["text"]
        m = utt_stats(audio, text, ins)
        m.update({"id": jid, "audio": audio, "text": text, "instruction": ins, "mode": mode, "split": split})
        if mode == "design":
            m["female"] = _is_female(ins, m["f0_med"]); m["voice"] = design_voice(ins, m["f0_med"])
        else:
            r = utt_stats(ref, j.get("ref_text", ""), "")
            m["ref_meas"] = r
            m["d_pitch"] = round(12 * math.log2(max(1.0, m["f0_med"]) / max(1.0, r["f0_med"])), 3) if r["f0_med"] and m["f0_med"] else 0.0
            m["log_rate_ratio"] = round(math.log(max(0.1, m["rate"]) / max(0.1, r["rate"])), 3)
            m["d_energy"] = round(m["rms_db"] - r["rms_db"], 3)
            m["range_ratio"] = round(max(0.2, m["range_st"]) / max(0.2, r["range_st"]), 3)
            m["d_final"] = round(m["final_slope"] - r["final_slope"], 3)
        rows.append(m)
    # design train: batch1 + btr en; eval: ctrl en; held-out expressive: expr design
    for jid in ["design_en_warm_woman","design_en_sg_auntie","design_en_old_storyteller","design_en_newsreader","design_en_haughty"]:
        add(jid, f"results/breeze/out1/{jid}.wav", "train", "design")
    for i in range(18):
        add(f"btr_design_{i:02d}", f"results/breeze/btr/breeze_audio/breeze_btr_design_{i:02d}.wav", "train" if i < 12 else "skip", "design")
    for i, name in enumerate(['warm_woman','bright_woman','haughty_woman','old_woman','brit_man','deep_old_man','young_man','whisper_man','sad_woman','angry_man','sg_auntie']):
        add(f"c_en_{name}", f"results/breeze/ctrl/c_en_{name}.wav", "eval", "design")
    for jid in ["e_design_warm","e_design_old","e_design_news","e_design_sg","e_design_oldwoman","e_design_haughty","e_design_brit"]:
        add(jid, f"results/breeze/expr/{jid}.wav", "expr", "design")
    # direction train: dir refs + batch1 serious/excited/whisper; eval: batch1 sad/sg; expr: e_dir_*
    refs = {"news": "results/breeze/out1/design_en_newsreader.wav", "sg": "results/breeze/out1/design_en_sg_auntie.wav"}
    for ref, rap in refs.items():
        for i in range(6):
            add(f"d_{ref}_{i:02d}", f"results/breeze/dir/d_{ref}_{i:02d}.wav", "train", "direction", rap)
    for jid, split in [("direction_en_serious","train"),("direction_en_excited","train"),("direction_en_whisper","train"),("direction_en_sad","eval"),("direction_en_sg_auntie","eval")]:
        add(jid, f"results/breeze/out1/{jid}.wav", split, "direction", "results/private_voice/ref_main.wav")
    for jid in ["e_dir_excited","e_dir_serious","e_dir_auntie","e_dir_whisper","e_dir_sad"]:
        add(jid, f"results/breeze/expr/{jid}.wav", "expr", "direction", "results/breeze/out1/design_en_newsreader.wav" if jid in ("e_dir_excited","e_dir_serious","e_dir_sad") else "results/breeze/out1/design_en_sg_auntie.wav")
    rows = [r for r in rows if r["split"] != "skip"]
    design = [r for r in rows if r["mode"] == "design" and r["split"] == "train"]
    f0f = float(np.median([r["f0_med"] for r in design if r["female"]])); f0m = float(np.median([r["f0_med"] for r in design if not r["female"]]))
    med_db = float(np.median([r["rms_db"] for r in design]))
    for r in rows:
        if r["mode"] == "design":
            g = f0f if r["female"] else f0m
            r["pitch_delta"] = round(12 * math.log2(max(1.0, r["f0_med"]) / max(1.0, g)), 3)
            r["energy_offset"] = round(r["rms_db"] - med_db, 3)
            r["whisper"] = whisper_target(r["instruction"])
    out = {"rows": rows, "stats": {"f0_female_med": f0f, "f0_male_med": f0m, "rms_db_med": med_db}}
    Path("results/control").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("results/control/dataset_v2.json", "w"), indent=1)
    print({k: len(v) for k, v in [("design_train", design), ("design_eval", [r for r in rows if r['mode']=='design' and r['split']=='eval']), ("design_expr", [r for r in rows if r['mode']=='design' and r['split']=='expr']), ("dir_train", [r for r in rows if r['mode']=='direction' and r['split']=='train']), ("dir_eval", [r for r in rows if r['mode']=='direction' and r['split']=='eval']), ("dir_expr", [r for r in rows if r['mode']=='direction' and r['split']=='expr'])]})
    print(out["stats"])

def train():
    import torch, torch.nn as nn
    torch.manual_seed(7); np.random.seed(7)
    data = json.load(open("results/control/dataset_v2.json")); rows = data["rows"]
    def feats(r): return features(r["instruction"] + " || " + r["text"])
    def X(rs): return torch.tensor(np.stack([feats(r) for r in rs]), dtype=torch.float32)
    class MLP(nn.Module):
        def __init__(self, out_dim):
            super().__init__(); self.net = nn.Sequential(nn.Linear(2048, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, out_dim))
        def forward(self, x): return self.net(x)
    # ---- design ----
    dtr = [r for r in rows if r["mode"] == "design" and r["split"] == "train"]
    dev = [r for r in rows if r["mode"] == "design" and r["split"] == "eval"]
    dexpr = [r for r in rows if r["mode"] == "design" and r["split"] == "expr"]
    dkeys = ["pitch_delta","rate","energy_offset","range_st","final_slope"]; wkeys = ["whisper"]
    dm = np.array([[r[k] for k in dkeys] for r in dtr], dtype=np.float32); dmean, dstd = dm.mean(0), dm.std(0) + 1e-6
    Xd = X(dtr); Xde = X(dev) if dev else None; Xdx = X(dexpr) if dexpr else None
    voice = torch.tensor([r["voice"] for r in dtr]); voice_e = torch.tensor([r["voice"] for r in dev]) if dev else None; voice_x = torch.tensor([r["voice"] for r in dexpr]) if dexpr else None
    reg = torch.tensor((np.array([[r[k] for k in dkeys] for r in dtr], dtype=np.float32) - dmean) / dstd)
    wh = torch.tensor([r["whisper"] for r in dtr]); wh_e = torch.tensor([r["whisper"] for r in dev]) if dev else None; wh_x = torch.tensor([r["whisper"] for r in dexpr]) if dexpr else None
    dmodel = MLP(10); opt = torch.optim.AdamW(dmodel.parameters(), lr=2e-3, weight_decay=3e-2)
    for ep in range(700):
        opt.zero_grad(); o = dmodel(Xd)
        loss = nn.functional.cross_entropy(o[:, :4], voice) + nn.functional.mse_loss(o[:, 4:9], reg) + 0.2 * nn.functional.binary_cross_entropy_with_logits(o[:, 9], wh)
        loss.backward(); opt.step()
    with torch.no_grad():
        def dev_metrics(Xv, vv, wv, rr, keys=dkeys):
            o = dmodel(Xv); acc = (o[:, :4].argmax(1) == vv).float().mean().item()
            pred = o[:, 4:9].numpy() * dstd + dmean; true = np.array([[r[k] for k in keys] for r in rr], dtype=np.float32)
            mae = np.abs(pred - true).mean(0).tolist(); wacc = ((torch.sigmoid(o[:, 9]) > 0.5).float() == wv).float().mean().item()
            return acc, mae, wacc
        dacc, dmae, dwacc = dev_metrics(Xde, voice_e, wh_e, dev) if dexpr is not None or len(dev) else (0, [0]*5, 0)
        if Xdx is not None: dacc_x, dmae_x, dwacc_x = dev_metrics(Xdx, voice_x, wh_x, dexpr)
        else: dacc_x, dmae_x, dwacc_x = 0, [0]*5, 0
    print("design eval:", round(dacc,3), [round(x,3) for x in dmae], round(dwacc,3))
    print("design expr:", round(dacc_x,3), [round(x,3) for x in dmae_x], round(dwacc_x,3))
    # ---- direction ----
    rtr = [r for r in rows if r["mode"] == "direction" and r["split"] == "train"]
    rev = [r for r in rows if r["mode"] == "direction" and r["split"] == "eval"]
    rexpr = [r for r in rows if r["mode"] == "direction" and r["split"] == "expr"]
    rkeys = ["d_pitch","log_rate_ratio","d_energy","range_ratio","d_final"]
    rm = np.array([[r[k] for k in rkeys] for r in rtr], dtype=np.float32); rmean, rstd = rm.mean(0), rm.std(0) + 1e-6
    Xr = X(rtr); Xre = X(rev) if rev else None; Xrx = X(rexpr) if rexpr else None
    rreg = torch.tensor((np.array([[r[k] for k in rkeys] for r in rtr], dtype=np.float32) - rmean) / rstd)
    wr = torch.tensor([r["whisper"] for r in rtr]); wr_e = torch.tensor([r["whisper"] for r in rev]) if rev else None; wr_x = torch.tensor([r["whisper"] for r in rexpr]) if rexpr else None
    rmodel = MLP(6); opt2 = torch.optim.AdamW(rmodel.parameters(), lr=2e-3, weight_decay=3e-2)
    for ep in range(700):
        opt2.zero_grad(); o = rmodel(Xr)
        loss = nn.functional.mse_loss(o[:, :5], rreg) + 0.2 * nn.functional.binary_cross_entropy_with_logits(o[:, 5], wr)
        loss.backward(); opt2.step()
    with torch.no_grad():
        def rmet(Xv, wv, rr):
            o = rmodel(Xv); pred = o[:, :5].numpy() * rstd + rmean; true = np.array([[r[k] for k in rkeys] for r in rr], dtype=np.float32)
            return np.abs(pred - true).mean(0).tolist(), ((torch.sigmoid(o[:, 5]) > 0.5).float() == wv).float().mean().item()
        rmae, rwacc = rmet(Xre, wr_e, rev) if Xre is not None else ([0]*5, 0)
        rmae_x, rwacc_x = rmet(Xrx, wr_x, rexpr) if Xrx is not None else ([0]*5, 0)
    print("direction eval MAE:", [round(x,3) for x in rmae], "whisper", round(rwacc,3))
    print("direction expr MAE:", [round(x,3) for x in rmae_x], "whisper", round(rwacc_x,3))
    class ControllerV2(nn.Module):
        def __init__(self):
            super().__init__(); self.design = dmodel; self.direction = rmodel
            self.register_buffer("dmean", torch.tensor(dmean)); self.register_buffer("dstd", torch.tensor(dstd))
            self.register_buffer("rmean", torch.tensor(rmean)); self.register_buffer("rstd", torch.tensor(rstd))
        def forward(self, feat, mode):
            do = self.design(feat); ro = self.direction(feat)
            d = torch.cat([do[:, :4], do[:, 4:9] * self.dstd + self.dmean, do[:, 9:10]], dim=1)  # 10
            r = torch.cat([ro[:, :5] * self.rstd + self.rmean, ro[:, 5:6]], dim=1)  # 6
            z = torch.zeros(feat.shape[0], 10, device=feat.device); zr = torch.zeros(feat.shape[0], 6, device=feat.device)
            isdir = mode[:, None] > 0.5
            return torch.cat([torch.where(isdir, z, d), torch.where(isdir, r, zr)], dim=1)  # 16
    ctrl = ControllerV2().eval(); Path("models/voice_control_v2").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": ctrl.state_dict(), "feat_dim": 2048, "voices": VOICES, "stats": data["stats"], "design_outputs": ["voice0","voice1","voice2","voice3","pitch_delta","rate","energy_offset","range_st","final_slope","whisper"], "direction_outputs": ["d_pitch","log_rate_ratio","d_energy","range_ratio","d_final","whisper"]}, "models/voice_control_v2/controller.pt")
    import onnx
    dummy = torch.zeros(1, 2048); dm = torch.zeros(1)
    torch.onnx.export(ctrl, (dummy, dm), "models/voice_control_v2/controller.onnx", input_names=["features", "mode"], output_names=["controls"], dynamic_axes={"features": {0: "batch"}, "mode": {0: "batch"}, "controls": {0: "batch"}}, opset_version=18)
    m = onnx.load("models/voice_control_v2/controller.onnx", load_external_data=True); onnx.save_model(m, "models/voice_control_v2/controller.onnx", save_as_external_data=False)
    if Path("models/voice_control_v2/controller.onnx.data").exists(): Path("models/voice_control_v2/controller.onnx.data").unlink()
    json.dump({"design_eval": {"voice_acc": dacc, "mae": dict(zip(dkeys + ["whisper"], dmae + [dwacc])), "n": len(dev)}, "design_expr": {"voice_acc": dacc_x, "mae": dict(zip(dkeys + ["whisper"], dmae_x + [dwacc_x])), "n": len(dexpr)}, "direction_eval": {"mae": dict(zip(rkeys + ["whisper"], rmae + [rwacc])), "n": len(rev)}, "direction_expr": {"mae": dict(zip(rkeys + ["whisper"], rmae_x + [rwacc_x])), "n": len(rexpr)}, "n_train_design": len(dtr), "n_train_direction": len(rtr), "controller_params": sum(p.numel() for p in ctrl.parameters())}, open("models/voice_control_v2/metrics.json", "w"), indent=1)
    print("saved v2; params", sum(p.numel() for p in ctrl.parameters()))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build","train","all"]); a = ap.parse_args()
    if a.cmd in ("build","all"): collect()
    if a.cmd in ("train","all"): train()
