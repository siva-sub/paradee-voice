"""Torch-dependent tests; skipped when torch is unavailable (run on Modal)."""
import pytest
pytest.importorskip("torch")
import torch
from paradee_voice.models import (StyleAdapter, CompactSpeakerEncoder, TextStyleEncoder, build_alignment,
                                 MultiStyleAdapter, TEXT_BANK_SLOTS, DEC_BANK_SLOTS)


def test_adapter_shapes():
    a = StyleAdapter(196, text_dim=32, dec_dim=0)
    st, sd = a(torch.randn(4, 196))
    assert st.shape == (4, 32) and sd.shape == (4, 0)
    b = StyleAdapter(196, text_dim=0, dec_dim=16)
    st, sd = b(torch.randn(4, 196))
    assert st.shape == (4, 0) and sd.shape == (4, 16)
    assert a.param_count() == 124840 and b.param_count() == 120728


def test_compact_encoder_shapes():
    m = CompactSpeakerEncoder()
    assert m.param_count() == 578273
    e = m(torch.randn(2, 80, 300))
    assert e.shape == (2, 192)
    assert torch.allclose(e.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_design_encoder_shapes():
    m = TextStyleEncoder(128)
    assert m.param_count() == 644352
    mu, lv = m(torch.randint(0, 128, (2, 20)), pad_mask=torch.zeros(2, 20, dtype=torch.bool))
    assert mu.shape == (2, 64) and lv.shape == (2, 64)


def test_alignment_expands_frames():
    a = build_alignment(torch.tensor([2, 1, 3]))
    assert a.shape == (3, 6)
    assert a.sum(0).tolist() == [1.0] * 6
    assert a.sum(1).tolist() == [2.0, 1.0, 3.0]


def test_multistyle_adapter_shapes():
    ta = MultiStyleAdapter(290, TEXT_BANK_SLOTS, 32)
    ta.set_feature_stats(torch.zeros(290), torch.ones(290))
    out = ta(torch.randn(2, 290))
    assert out.shape == (2, TEXT_BANK_SLOTS, 32) and torch.isfinite(out).all()
    da = MultiStyleAdapter(290, DEC_BANK_SLOTS, 16)
    da.set_feature_stats(torch.zeros(290), torch.ones(290))
    out2 = da(torch.randn(2, 290))
    assert out2.shape == (2, DEC_BANK_SLOTS, 16) and torch.isfinite(out2).all()


def test_style_bank_forward_parity():
    """Equal slots must reproduce the Phase-1 global-style forward exactly."""
    import json
    from pathlib import Path
    from paradee_voice.models import load_upstream_paradee, text_forward_with_style, text_forward_with_bank, decode_with_style, decode_with_bank
    from paradee_voice.probe_utils import ensure_paradee_assets
    from paradee_voice.data import PilotCorpus, text_batch
    corpus = PilotCorpus("/data/corpus/kokoro28", feature_kind="rich")
    ts, vd, _ = load_upstream_paradee(ensure_paradee_assets(), device="cpu")
    ts.eval()
    rows = corpus.train_rows[:2]
    feats = torch.stack([corpus.mean_feature(r["voice"]) for r in rows]).float()
    batch = text_batch(corpus, rows, features=feats)
    ids, L, aln = batch["ids"], batch["lengths"], batch["aln"]
    bank = feats.new_zeros((2, TEXT_BANK_SLOTS, 32)) + torch.randn(2, 1, 32) * 0.01
    styles = bank[:, 0, :]
    with torch.no_grad():
        torch.manual_seed(1); a = text_forward_with_style(ts, ids, L, styles, aln)
        torch.manual_seed(1); b = text_forward_with_bank(ts, ids, L, bank, aln)
    for x, y in zip(a[:4], b[:4]):
        assert torch.allclose(x, y, atol=1e-6), (x - y).abs().max()
