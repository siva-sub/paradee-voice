import sys, torch
sys.path.insert(0, "/app/src")
from paradee_voice.data import PilotCorpus, text_batch
from paradee_voice.models import (load_upstream_paradee, StyleAdapter, MultiStyleAdapter, TEXT_BANK_SLOTS,
    text_forward_with_style, text_forward_with_bank)
from paradee_voice.probe_utils import ensure_paradee_assets
dev = torch.device("cuda")
assets = ensure_paradee_assets()
corpus = PilotCorpus("/data/corpus/kokoro28", feature_kind="rich")
ts, vd, cfg = load_upstream_paradee(assets, device="cpu"); ts = ts.to(dev).eval()
for p in ts.parameters(): p.requires_grad_(False)
ck = torch.load("/data/runs/continuous_rich_corrected/last.pt", map_location=dev, weights_only=False)
ts.load_state_dict(ck["model"])
ta = StyleAdapter(corpus.feature_dim, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"]); ta.eval()
ms = MultiStyleAdapter(corpus.feature_dim, TEXT_BANK_SLOTS, 32, hidden=256, base=ts.style[:4].detach().mean(0)).to(dev)
ms.init_from_style_adapter(ck["adapter"], slice(0, 32)); ms.to(dev).eval()
# verify adapter outputs
rows = corpus.dev_rows[:4]
feats = torch.stack([corpus.mean_feature(r["voice"]) for r in rows]).to(dev).float()
with torch.no_grad():
    s_ref, _ = ta(feats)
    bank = ms(feats)
print("adapter shape", s_ref.shape, bank.shape, "max diff slots vs ref", (bank - s_ref[:, None, :]).abs().max().item())
batch = text_batch(corpus, rows, features=feats.detach().cpu())
ids = batch["ids"].to(dev); L = batch["lengths"].to(dev); aln = batch["aln"].to(dev)
ts.eval()
with torch.no_grad():
    torch.manual_seed(123); d1, f1, n1, a1, _ = text_forward_with_style(ts, ids, L, s_ref, aln)
    torch.manual_seed(123); d2, f2, n2, a2, _ = text_forward_with_bank(ts, ids, L, bank, aln)
for name, x, y in [("dur", d1, d2), ("F0", f1, f2), ("N", n1, n2), ("asr", a1, a2)]:
    print(name, x.shape, y.shape, "max abs diff", (x-y).abs().max().item(), "mean abs", (x-y).abs().mean().item())
# decoder parity
from paradee_voice.models import decode_with_style, decode_with_bank, DEC_BANK_SLOTS
ck2 = torch.load("/data/runs/continuous_rich_corrected_vhead/last.pt", map_location=dev, weights_only=False)
vd = vd.to(dev); vd.load_state_dict(ck2["model"]); vd.eval()
da = StyleAdapter(corpus.feature_dim, text_dim=0, dec_dim=16, hidden=256).to(dev); da.load_state_dict(ck2["adapter"]); da.eval()
msd = MultiStyleAdapter(corpus.feature_dim, DEC_BANK_SLOTS, 16, hidden=256, base=vd.style[:4].detach().mean(0)).to(dev)
msd.init_from_style_adapter(ck2["adapter"], slice(0, 16)); msd.to(dev).eval()
with torch.no_grad():
    _o = da(feats); print("dec adapter dims", da.text_dim, da.dec_dim, [x.shape for x in _o])
    s_ref2 = _o[1] if _o[1].numel() else _o[0]; bank2 = msd(feats)
    print("dec adapter diff", (bank2 - s_ref2[:, None, :]).abs().max().item())
    asr = a1 @ aln; F0 = f1; N = n1
    torch.manual_seed(7); y1 = decode_with_style(vd, asr, F0, N, s_ref2)
    torch.manual_seed(7); y2 = decode_with_bank(vd, asr, F0, N, bank2)
    print("decoder waveform max abs diff", (y1-y2).abs().max().item(), "mean", (y1-y2).abs().mean().item())
