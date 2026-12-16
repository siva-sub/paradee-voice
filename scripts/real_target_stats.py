import torch, numpy as np
d=torch.load("/data/corpus/kokoro28/voices/af_heart.pt", map_location="cpu", weights_only=False)
rows=d["targets"][:8]
allN=[]; allF=[]
for r in rows:
    N=r["N"].float(); F=r["F0"].float(); a=r["audio"].float()/32767.0
    allN.append(N); allF.append(F)
    print("row", len(N), "N mean/std", round(float(N.mean()),2), round(float(N.std()),2), "F0 mean/std", round(float(F.mean()),2), round(float(F.std()),2), "F0>30 frac", round(float((F>30).float().mean()),2), "audio rms", round(float(a.pow(2).mean().sqrt()),4))
N=torch.cat(allN); print("all N mean/std", float(N.mean()), float(N.std()), "quant", [float(torch.quantile(N,q)) for q in [0.01,0.05,0.25,0.5,0.75,0.95,0.99]])
F=torch.cat(allF); print("all F0>30 frac", float((F>30).float().mean()))
