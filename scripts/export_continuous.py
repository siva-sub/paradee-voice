#!/usr/bin/env python3
"""Export the continuous-conditioned pilot as one ONNX graph.

Inputs: input_ids [1,T] int64, speed [1] float32, features [1,D] float32
        (reference feature vector; adapters are inside the graph)
Output: waveform [1,S] float32 at 24 kHz.

The graph joins the released Paradee 1.3 text/decoder weights (fine-tuned on the
Kokoro28 pilot), the rich-feature style adapters, and the frame-rate source-filter
head rewrite (Conv1D DFT bases, no complex ops). It mirrors upstream
export_paradee_v1_2.py; int8 weights / fp16 vectors / generated DFT bases.

Usage:
  python scripts/export_continuous.py --text-ckpt ... --vhead-ckpt ... --feature-dim 290 --out /data/models/continuous_pilot
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/app/src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--assets", default="/data/assets/paradee_v13")
    ap.add_argument("--text-ckpt", required=True)
    ap.add_argument("--vhead-ckpt", required=True)
    ap.add_argument("--feature-dim", type=int, default=290)
    ap.add_argument("--out", default="/data/models/continuous_pilot")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    from paradee_voice.models import load_upstream_paradee, StyleAdapter
    from paradee_voice.data import PilotCorpus
    from torch.nn.utils import remove_weight_norm
    from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ts, vd, cfg = load_upstream_paradee(args.assets, device="cpu")
    corpus = PilotCorpus(args.corpus, feature_kind="rich" if args.feature_dim == 290 else "ecapa_stats")
    ck = torch.load(args.text_ckpt, map_location="cpu", weights_only=False); ts.load_state_dict(ck["model"])
    ta = StyleAdapter(corpus.feature_dim, text_dim=32, dec_dim=0, hidden=256); ta.load_state_dict(ck["adapter"])
    ck2 = torch.load(args.vhead_ckpt, map_location="cpu", weights_only=False); vd.load_state_dict(ck2["model"])
    da = StyleAdapter(corpus.feature_dim, text_dim=0, dec_dim=16, hidden=256); da.load_state_dict(ck2["adapter"])
    ts.eval(); vd.eval(); ta.eval(); da.eval()

    def strip(m):
        for x in m.modules():
            try: remove_weight_norm(x)
            except Exception: pass
            if is_parametrized(x, "weight"):
                try: remove_parametrizations(x, "weight", leave_parametrized=True)
                except Exception: pass
    strip(ts); strip(vd)

    class ConvSTFT(nn.Module):
        def __init__(self, n, hop):
            super().__init__(); self.n, self.hop, self.K = n, hop, n // 2 + 1
            w = torch.hann_window(n, dtype=torch.float64); k = torch.arange(self.K, dtype=torch.float64)[:, None]
            ang = 2 * torch.pi * ((k * torch.arange(n, dtype=torch.float64)) % n) / n
            c = torch.full((self.K, 1), 2.0, dtype=torch.float64); c[0] = c[-1] = 1
            self.register_buffer("fwd", (torch.cat([torch.cos(ang), -torch.sin(ang)]) * w).float()[:, None])
            self.register_buffer("inv", (torch.cat([torch.cos(ang) * c, -torch.sin(ang) * c]) / n * w).float()[:, None])
            self.register_buffer("w2", (w ** 2).float()[None, None])
        def transform(self, x):
            y = F.conv1d(F.pad(x[:, None], (self.n // 2, self.n // 2), mode="reflect"), self.fwd, stride=self.hop)
            return y[:, :self.K], y[:, self.K:]
        def inverse(self, re, im):
            y = F.conv_transpose1d(torch.cat([re, im], 1), self.inv, stride=self.hop)[:, 0]
            env = F.conv_transpose1d(torch.ones_like(re[:1, :1]), self.w2, stride=self.hop)[:, 0]
            return (y / env.clamp_min(1e-8))[:, self.n // 2: -(self.n // 2)]

    class HeadX(nn.Module):
        def __init__(self, h):
            super().__init__(); self.h = h; self.st = ConvSTFT(h.n_fft, h.hop); self.sb = ConvSTFT(150, 75)
            self.register_buffer("k", torch.arange(1, h.K + 1).float()[None, :, None])
            self.register_buffer("fr", torch.linspace(0, 24000 / 2, h.nb)[None, :, None])
        def forward(self, x, f0):
            h = self.h; n = x.shape[2]; T = n * h.up; S = n * 300
            z = h.norm0(h.inp(x).transpose(1, 2)).transpose(1, 2)
            for b in h.blocks: z = b(z)
            hn = h.norm1(z.transpose(1, 2)); o = h.out(hn).view(1, T, h.C * h.G + 1); o = torch.cat([o, o[:, -1:]], 1)
            g = (o[..., :-1].reshape(1, T + 1, h.C, h.G) @ h.M.T).permute(0, 2, 3, 1)
            gh, gn = torch.exp(g[:, 0].clamp(max=6)), torch.exp(g[:, 3].clamp(max=6))
            um = torch.sqrt(g[:, 1] ** 2 + g[:, 2] ** 2).clamp_min(1e-4); ur, ui = g[:, 1] / um, g[:, 2] / um
            r = f0.double() * 300 / 24000; c = torch.cumsum(r, 1); c = (c - torch.floor(c)).float()
            d = torch.cat([r[:, 1:], torch.zeros_like(r[:, :1])], 1).float()
            t = torch.arange(S, device=x.device); p = (t.float() + 0.5) / 300 - 0.5
            i = torch.clamp(torch.floor(p), min=0).long(); i = torch.minimum(i, (n - 1) * torch.ones_like(i)); frac = torch.clamp(p - i.float(), 0, 1)
            cyc = c[:, i] + frac * d[:, i]; f0s = f0[:, t // 300]; uv = (f0s > 10).float()
            amp = ((f0s[:, None] * self.k < 11000).float() * uv[:, None])
            e = (torch.sin(2 * torch.pi * self.k * cyc[:, None]) * amp).sum(1) * 0.1
            nz = torch.randn_like(e)
            Er, Ei = self.st.transform(e); Nr, Ni = self.st.transform(nz); j = 0
            for m in range(1, h.mod + 1):
                for fn in (torch.cos, torch.sin):
                    a = g[:, 4 + j]; mr, mi = self.st.transform(nz * uv * fn(2 * torch.pi * m * cyc)); Nr = Nr + a * mr; Ni = Ni + a * mi; j += 1
            f0f = torch.cat([f0[:, torch.arange(T, device=x.device) // h.up], f0[:, -1:]], 1).clamp_min(60)
            ang = 2 * torch.pi * (self.fr / f0f[:, None]) * (0.5 * torch.tanh(o[..., -1])[:, None])
            Hr = gh * (ur * torch.cos(ang) - ui * torch.sin(ang)); Hi = gh * (ur * torch.sin(ang) + ui * torch.cos(ang))
            y = self.st.inverse(Er * Hr - Ei * Hi + Nr * gn, Er * Hi + Ei * Hr + Ni * gn)
            if h.burst:
                gb = torch.exp((h.out_b(hn).view(1, n * 4, h.Gb) @ h.Mb.T).clamp(max=6)).transpose(1, 2); gb = torch.cat([gb, gb[..., -1:]], -1)
                br, bi = self.sb.transform(nz.flip(-1)); y = y + self.sb.inverse(br * gb, bi * gb)
            return y

    class ParadeeStyle(nn.Module):
        def __init__(self, ts, vd, ta, da):
            super().__init__(); self.ts, self.vd, self.ta, self.da = ts, vd, ta, da; self.head = HeadX(vd.head)
        def text(self, ids, s):
            t = self.ts; p = t.predictor
            d_en = t.bert_encoder(t.bert(ids, attention_mask=torch.ones_like(ids))).transpose(-1, -2)
            x = d_en; T = ids.shape[1]; sx = s[:, :, None].expand(-1, -1, T); x = torch.cat([x, sx], 1)
            for b in p.text_encoder.lstms:
                if isinstance(b, nn.LSTM): x = b(x.transpose(-1, -2))[0].transpose(-1, -2)
                else: x = torch.cat([b(x.transpose(-1, -2), s).transpose(-1, -2), sx], 1)
            d = x.transpose(-1, -2); dur = torch.sigmoid(p.duration_proj(p.lstm(d)[0])).sum(-1)[0]
            e = t.text_encoder; h = e.embedding(ids).transpose(1, 2)
            for c in e.cnn: h = c(h)
            return d, dur, t.asr_proj(e.lstm(h.transpose(1, 2))[0]).transpose(-1, -2)
        def trunk(self, asr, F0_curve, N, s):
            v = self.vd; F0 = v.F0_conv(F0_curve.unsqueeze(1)); Nn = v.N_conv(N.unsqueeze(1))
            x = v.encode(torch.cat([asr, F0, Nn], 1), s); asr_res = v.asr_res(asr); res = True
            for block in v.decode:
                if res: x = torch.cat([x, asr_res, F0, Nn], 1)
                x = block(x, s)
                if block.upsample_type != "none": res = False
            return x
        def forward(self, input_ids, speed, features):
            st, _ = self.ta(features); _, sd = self.da(features)
            d, dur, asr_tok = self.text(input_ids, st)
            n = torch.clamp(torch.round(dur / speed), min=1).long()
            end = torch.cumsum(n, 0); start = end - n; f = torch.arange(end[-1])[None]
            aln = ((f >= start[:, None]) & (f < end[:, None])).float()[None]
            F0, N = self.ts.predictor.F0Ntrain(d.transpose(-1, -2) @ aln, st)
            return self.head(self.trunk(asr_tok @ aln, F0, N, sd), F0)

    m = ParadeeStyle(ts, vd, ta, da).eval()
    # reference batch from dev/test rows
    rows = corpus.dev_rows[:4] + corpus.test_rows[:4]
    feats = torch.stack([corpus.mean_feature(r["voice"]) for r in rows])
    ids = rows[0]["ids"][None]
    with torch.no_grad():
        y_t = m(ids, torch.ones(1), feats[:1])
    print(f"torch sample: {y_t.shape[-1] / 24000:.2f} s, peak {y_t.abs().max():.2f}, finite {torch.isfinite(y_t).all()}", flush=True)

    # export
    path = out / "synthesis.onnx"
    torch.onnx.export(m, (ids, torch.ones(1), feats[:1]), str(path), input_names=["input_ids", "speed", "features"],
                      output_names=["waveform"], dynamic_axes={"input_ids": {1: "tokens"}, "waveform": {1: "samples"}},
                      opset_version=17, dynamo=False)
    print(f"exported {path}: {os.path.getsize(path)/1e6:.2f} MB", flush=True)

    # int8 copy (same scheme as upstream export_paradee_v1_2.py)
    import onnx
    from onnx import numpy_helper, helper, TensorProto
    g = onnx.load(str(path)); nq = nh = nb = 0; new_nodes = []
    def basis(n, inverse):
        w = torch.hann_window(n, dtype=torch.float64); k = torch.arange(n // 2 + 1, dtype=torch.float64)[:, None]
        ang = 2 * torch.pi * ((k * torch.arange(n, dtype=torch.float64)) % n) / n
        c = torch.full((n // 2 + 1, 1), 2.0, dtype=torch.float64); c[0] = c[-1] = 1
        return ((torch.cat([torch.cos(ang) * c, -torch.sin(ang) * c]) / n * w) if inverse else (torch.cat([torch.cos(ang), -torch.sin(ang)]) * w)).float()[:, None].numpy()
    def basis_nodes(name, n, inverse):
        p = name + "_gen_"; K = n // 2 + 1; row = np.ones((2 * K, 1), np.float32)
        if inverse: row[:] = 2 / n; row[[0, K - 1, K, 2 * K - 1]] = 1 / n
        g.graph.initializer.extend([numpy_helper.from_array(np.arange(K, dtype=np.int64)[:, None], p + "k"), numpy_helper.from_array(np.arange(n, dtype=np.int64)[None], p + "n"),
            numpy_helper.from_array(np.array(n, np.int64), p + "N"), numpy_helper.from_array(np.array(2 * np.pi / n, np.float32), p + "c"),
            numpy_helper.from_array(torch.hann_window(n).numpy()[None], p + "w"), numpy_helper.from_array(row, p + "row"), numpy_helper.from_array(np.array([1], np.int64), p + "ax")])
        return [helper.make_node("Mul", [p + "k", p + "n"], [p + "kn"]), helper.make_node("Mod", [p + "kn", p + "N"], [p + "m"]),
                helper.make_node("Cast", [p + "m"], [p + "mf"], to=TensorProto.FLOAT), helper.make_node("Mul", [p + "mf", p + "c"], [p + "a"]),
                helper.make_node("Cos", [p + "a"], [p + "cos"]), helper.make_node("Sin", [p + "a"], [p + "sin"]), helper.make_node("Neg", [p + "sin"], [p + "nsin"]),
                helper.make_node("Concat", [p + "cos", p + "nsin"], [p + "cs"], axis=0), helper.make_node("Mul", [p + "cs", p + "w"], [p + "b0"]), helper.make_node("Mul", [p + "b0", p + "row"], [p + "b"]),
                helper.make_node("Unsqueeze", [p + "b", p + "ax"], [name])]
    for init in list(g.graph.initializer):
        w = numpy_helper.to_array(init); name = init.name
        if w.dtype != np.float32: continue
        hit = [(n, inv) for n in (600, 150) for inv in (False, True) if w.shape == (n + 2, 1, n) and np.abs(w - basis(n, inv)).max() < 1e-4 * np.abs(w).max()]
        if hit: g.graph.initializer.remove(init); new_nodes += basis_nodes(name, *hit[0]); nb += 1
        elif w.ndim >= 2 and w.size >= 1024:
            sc = np.abs(w).reshape(w.shape[0], -1).max(1) / 127; sc[sc == 0] = 1
            q = np.clip(np.round(w / sc.reshape((-1,) + (1,) * (w.ndim - 1))), -127, 127).astype(np.int8); g.graph.initializer.remove(init)
            g.graph.initializer.extend([numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(sc.astype(np.float16), name + "_s16"), numpy_helper.from_array(np.zeros(len(sc), np.int8), name + "_z")])
            new_nodes += [helper.make_node("Cast", [name + "_s16"], [name + "_s"], to=TensorProto.FLOAT), helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_z"], [name], axis=0)]; nq += 1
        elif w.size >= 64 and np.abs(w).max() < 6e4:
            g.graph.initializer.remove(init); g.graph.initializer.append(numpy_helper.from_array(w.astype(np.float16), name + "_16"))
            new_nodes.append(helper.make_node("Cast", [name + "_16"], [name], to=TensorProto.FLOAT)); nh += 1
    for n_ in reversed(new_nodes): g.graph.node.insert(0, n_)
    qpath = out / "synthesis_int8.onnx"; onnx.checker.check_model(g); onnx.save(g, str(qpath))
    print(f"int8 weights {nq}, fp16 vectors {nh}, DFT bases {nb} -> {qpath}: {os.path.getsize(qpath)/1e6:.2f} MB", flush=True)

    # ORT timing/length
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    for p in (path, qpath):
        sess = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        feed = {"input_ids": ids.numpy(), "speed": np.ones(1, np.float32), "features": feats[:1].numpy()}
        t = time.perf_counter(); y = sess.run(None, feed)[0]; dt = time.perf_counter() - t
        print(f"{p.name}: out {y.shape[-1] / 24000:.2f} s, torch {y_t.shape[-1] / 24000:.2f} s, {y.shape[-1] / 24000 / dt:.1f}x RT on 1 thread", flush=True)
    meta = {"text_ckpt": args.text_ckpt, "vhead_ckpt": args.vhead_ckpt, "feature_dim": args.feature_dim,
            "fp32_bytes": os.path.getsize(path), "int8_bytes": os.path.getsize(qpath),
            "inputs": ["input_ids", "speed", "features"], "output": "waveform", "sample_rate": 24000}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
