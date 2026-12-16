#!/usr/bin/env python3
"""Export the compact speaker encoder (0.58M) to ONNX fp32/int8."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/app/src")
from paradee_voice.models import CompactSpeakerEncoder

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/runs/encoder/encoder.pt")
    ap.add_argument("--out", default="/data/models/encoder")
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m = CompactSpeakerEncoder(); m.load_state_dict(ck["model"]); m.eval()
    x = torch.randn(1, 80, 300)
    with torch.no_grad(): y = m(x)
    p = out / "encoder.onnx"
    torch.onnx.export(m, x, str(p), input_names=["mel"], output_names=["embedding"],
                      dynamic_axes={"mel": {2: "frames"}}, opset_version=17, dynamo=False)
    import onnx
    from onnx import numpy_helper, helper, TensorProto
    g = onnx.load(str(p)); nq = 0; new_nodes = []
    for init in list(g.graph.initializer):
        w = numpy_helper.to_array(init); name = init.name
        if w.dtype == np.float32 and w.ndim >= 2 and w.size >= 1024:
            sc = np.abs(w).reshape(w.shape[0], -1).max(1) / 127; sc[sc == 0] = 1
            q = np.clip(np.round(w / sc.reshape((-1,) + (1,) * (w.ndim - 1))), -127, 127).astype(np.int8)
            g.graph.initializer.remove(init)
            g.graph.initializer.extend([numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(sc.astype(np.float16), name + "_s16"), numpy_helper.from_array(np.zeros(len(sc), np.int8), name + "_z")])
            new_nodes += [helper.make_node("Cast", [name + "_s16"], [name + "_s"], to=TensorProto.FLOAT), helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_z"], [name], axis=0)]; nq += 1
        elif w.dtype == np.float32 and w.size >= 64:
            g.graph.initializer.remove(init); g.graph.initializer.append(numpy_helper.from_array(w.astype(np.float16), name + "_16"))
            new_nodes.append(helper.make_node("Cast", [name + "_16"], [name], to=TensorProto.FLOAT))
    for n in reversed(new_nodes): g.graph.node.insert(0, n)
    q = out / "encoder_int8.onnx"; onnx.checker.check_model(g); onnx.save(g, str(q))
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    for path in (p, q):
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        t = time.perf_counter(); yy = s.run(None, {"mel": x.numpy()})[0]; dt = time.perf_counter() - t
        print(f"{path.name}: {os.path.getsize(path)/1e6:.2f} MB, out {yy.shape}, cos to torch {float((torch.from_numpy(yy)[0] @ y[0]).item()):.4f}, first-call {dt*1000:.1f} ms")
    (out / "meta.json").write_text(json.dumps({"ckpt": args.ckpt, "fp32_bytes": os.path.getsize(p), "int8_bytes": os.path.getsize(q),
        "input": "log-mel [1,80,T] (16 kHz, n_fft 400, hop 160, n_mels 80, log, per-utterance mean/var norm)", "output": "L2-normalised [1,192] embedding", "step": ck.get("step")}, indent=2))

if __name__ == "__main__":
    main()
