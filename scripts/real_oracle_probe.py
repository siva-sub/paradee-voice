#!/usr/bin/env python3
"""Diagnostic: can the *frozen* Paradee-8M core represent real speakers in its
native 32+16-d style space?  For each real reference we optimise only the two
style vectors against the reference ECAPA embedding (plus F0-stat consistency
and a style-norm penalty), starting from the nearest synthetic voice or the
synthetic mean.  Also computes the zero-shot nearest-synthetic-voice retrieval
baseline.  This is an oracle capacity probe, NOT a zero-shot cloning method.
"""
from __future__ import annotations
import argparse, json, sys, time, random
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/runs/real_oracle_probe")
    ap.add_argument("--speakers", default="3752,2803,2086,2035,5895,1988,siva")
    ap.add_argument("--inits", default="nearest,mean")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=30)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    from paradee_voice import eval_metrics as em
    from paradee_voice.models import load_upstream_paradee, StyleAdapter, build_alignment, decode_with_style, text_forward_with_style
    from paradee_voice.data import PilotCorpus
    from paradee_voice.probe_utils import ensure_paradee_assets
    from paradee_voice.speaker_features import extract_descriptors, combine_features
    from speechbrain.inference.speaker import EncoderClassifier
    import torchaudio
    dev = torch.device("cuda")
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    assets = ensure_paradee_assets()
    ts, vd, _ = load_upstream_paradee(assets, device="cpu"); ts = ts.to(dev); vd = vd.to(dev)
    for p in list(ts.parameters()) + list(vd.parameters()): p.requires_grad_(False)
    ck = torch.load("/data/runs/continuous_rich_corrected/last.pt", map_location=dev, weights_only=False); ts.load_state_dict(ck["model"])
    ta = StyleAdapter(290, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"]); ta.eval()
    ck2 = torch.load("/data/runs/continuous_spk_vhead/last.pt", map_location=dev, weights_only=False); vd.load_state_dict(ck2["model"])
    da = StyleAdapter(290, text_dim=0, dec_dim=16, hidden=256).to(dev); da.load_state_dict(ck2["adapter"]); da.eval()
    spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir="/data/runs/baseline_eval/cache/ecapa", run_opts={"device": str(dev)})
    for p in spk.parameters(): p.requires_grad_(False)
    spk.eval()
    corpus = PilotCorpus("/data/corpus/kokoro28", feature_kind="rich")
    held = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")]
    rows = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/probe_manifest.jsonl")]
    vocab = json.load(open(Path(assets) / "config.json"))["vocab"]
    for r in held: r["ids"] = [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]
    opt_s = [held[5], held[8]]           # optimisation sentences
    eval_s = held[0:4]                   # evaluation sentences (disjoint)
    # synthetic voice bank: ECAPA centroid + mean feature + adapters -> styles
    train_voices = corpus.splits["train"]
    S0 = {}
    for v in train_voices:
        refs = corpus.ref_feats["voices"][v]
        E = np.stack([r["ecapa"] for r in refs]).mean(0); E = E / (np.linalg.norm(E) + 1e-9)
        f = corpus.mean_feature(v)[None].to(dev).float()
        with torch.no_grad():
            st, _ = ta(f); _, sd = da(f)
        S0[v] = {"ecapa": E, "style_text": st[0].detach().clone(), "style_dec": sd[0].detach().clone()}
    base_text = torch.stack([x["style_text"] for x in S0.values()]).mean(0)
    base_dec = torch.stack([x["style_dec"] for x in S0.values()]).mean(0)
    # real references
    refs = {}
    for s in args.speakers.split(","):
        if s == "siva":
            p = Path("/data/runs/private_voice/ref_main.wav")
        else:
            p = Path("/data/runs/real_speaker_probe/data/refs") / s / "ref_main.wav"
        x, sr = sf.read(p, dtype="float32")
        e = em.EcapaEncoder(device="cuda", savedir="/data/runs/baseline_eval/cache/ecapa").embed_files([str(p)])[0]
        e = np.asarray(e, np.float32); e = e / (np.linalg.norm(e) + 1e-9)
        desc = extract_descriptors(x, sr)
        feat = combine_features(e, desc)
        refs[s] = {"path": str(p), "ecapa": e, "f0": float(desc[0]), "f0_std": float(desc[1]), "feat": feat}
        # nearest synthetic voice by ECAPA
        best = max(train_voices, key=lambda v: float(S0[v]["ecapa"] @ e))
        refs[s]["nearest"] = best
        print(f"{s}: nearest {best} ({float(S0[best]['ecapa'] @ e):.3f}) f0 {desc[0]:.1f}", flush=True)
    # differentiable synth (single utterance)
    def gen(ids_list, st, sd):
        ids = torch.tensor([ids_list], device=dev, dtype=torch.long)
        L = torch.tensor([ids.shape[1]], device=dev)
        dur, _, _, asr_tok, d = text_forward_with_style(ts, ids, L, st)
        pred_dur = torch.round(dur).clamp(min=1).long()[0]
        aln = build_alignment(pred_dur)[None]
        en = d.transpose(-1, -2) @ aln
        F0, N = ts.predictor.F0Ntrain(en, st)
        asr = asr_tok @ aln
        y = decode_with_style(vd, asr, F0, N, sd)
        return y, F0
    def spk_emb(y):
        y16 = torchaudio.functional.resample(y, 24000, 16000)
        e = spk.encode_batch(y16).reshape(y16.shape[0], -1)
        return torch.nn.functional.normalize(e, dim=-1)
    def evaluate(st, sd, tag, s):
        same = []
        ts.eval(); vd.eval()
        with torch.no_grad():
            for r in eval_s:
                torch.manual_seed(1234)
                y, _ = gen(r["ids"], st, sd)
                e = spk_emb(y)[0]
                same.append(float(e @ torch.tensor(refs[s]["ecapa"], device=dev)))
        ts.train(); vd.train()
        return float(np.mean(same))
    ts.train(); vd.train()
    report = {}
    for s in args.speakers.split(","):
        ref = refs[s]
        res = {"nearest": ref["nearest"], "f0_ref": round(ref["f0"], 1), "f0_std_ref": round(ref["f0_std"], 1), "inits": {}}
        # retrieval baseline from nearest synthetic voice
        nv = S0[ref["nearest"]]
        ret_same = evaluate(nv["style_text"][None], nv["style_dec"][None], "retrieval", s)
        res["retrieval_nearest"] = round(ret_same, 4)
        print(f"{s}: retrieval {ret_same:.4f}", flush=True)
        for init_name in args.inits.split(","):
            if init_name == "nearest":
                st0 = nv["style_text"].clone(); sd0 = nv["style_dec"].clone()
            elif init_name == "mean":
                st0 = base_text.clone(); sd0 = base_dec.clone()
            elif init_name == "current":
                f = ref["feat"][None].to(dev).float()
                with torch.no_grad(): st0 = ta(f)[0][0]; sd0 = da(f)[0][0]
            else:
                st0 = base_text.clone(); sd0 = base_dec.clone()
            st = torch.nn.Parameter(st0.clone()); sd = torch.nn.Parameter(sd0.clone())
            opt = torch.optim.Adam([st, sd], lr=args.lr)
            best = {"same": -9, "step": -1}; hist = []
            for step in range(1, args.steps + 1):
                r = opt_s[(step - 1) % len(opt_s)]
                torch.manual_seed(1000 + step)
                y, F0 = gen(r["ids"], st[None], sd[None])
                e = spk_emb(y)[0]
                l_spk = 1.0 - (e * torch.tensor(ref["ecapa"], device=dev)).sum()
                # F0-stat consistency on predicted F0
                fm = F0 > 30
                if fm.any():
                    f0v = F0[fm]
                    l_f0 = (f0v.mean() - ref["f0"]).abs() / 50.0 + (f0v.std() - ref["f0_std"]).abs() / 30.0
                else:
                    l_f0 = torch.zeros((), device=dev)
                l_reg = 1e-3 * ((st ** 2).mean() + (sd ** 2).mean())
                loss = l_spk + 0.3 * l_f0 + l_reg
                opt.zero_grad(); loss.backward(); opt.step()
                if step % args.eval_every == 0 or step == args.steps:
                    val = evaluate(st[None], sd[None], init_name, s)
                    hist.append({"step": step, "loss": round(float(loss.detach()), 4), "ecapa": round(val, 4)})
                    if val > best["same"]:
                        best = {"same": val, "step": step, "style_text": st.detach().clone(), "style_dec": sd.detach().clone()}
                    print(f"{s} {init_name} step {step} loss {float(loss):.4f} ecapa {val:.4f}", flush=True)
            # save best eval samples
            d = out / s / init_name; d.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                for i, r in enumerate(eval_s):
                    torch.manual_seed(5000 + i)
                    y, _ = gen(r["ids"], best["style_text"][None], best["style_dec"][None])
                    sf.write(d / f"held_{i:03d}.wav", y[0].detach().float().cpu().numpy(), 24000)
            best.pop("style_text"); best.pop("style_dec")
            res["inits"][init_name] = {"best": best, "history": hist}
            print(f"{s}: {init_name} best ecapa {best['same']:.4f} @ {best['step']}", flush=True)
        report[s] = res
        (out / "report.json").write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
