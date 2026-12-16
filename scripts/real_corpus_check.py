import torch, numpy as np, json
from pathlib import Path
root=Path("/data/corpus/real_pilot")
meta=json.load(open(root/"meta.json")); print(meta["splits"])
for s in ["3752","2086","251","1462"]:
    d=torch.load(root/"voices"/f"{s}.pt", map_location="cpu", weights_only=False)
    print("\n",s,"targets",len(d["targets"]))
    for r in d["targets"][:3]:
        F=int(r["pred_dur"].sum()); print(" ",r["target_id"],"T",len(r["ids"]),"F",F,"F0 len",r["F0"].numel(),"N len",r["N"].numel(),"audio",r["audio"].numel(),"F0>30",round(float((r["F0"]>30).float().mean()),2),"N mean/std",round(float(r["N"].mean()),2),round(float(r["N"].std()),2),"t_en",tuple(r["t_en"].shape),"dur_audio",round(r["audio"].numel()/24000,2))
