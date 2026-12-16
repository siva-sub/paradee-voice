"""Paradee Voice model extensions: explicit-style synthesis and conditioning modules.

The upstream Paradee-8M v1.3 model selects one row from a 32-d text-side style
table and one from a 16-d decoder-side style table. This module exposes the same
two halves with *explicit* per-example style vectors, which is the hook for
continuous reference conditioning, voice design and direction.

Nothing here changes upstream weights; callers load released checkpoints and can
choose which modules to freeze or unfreeze.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

TEXT_STYLE_DIM = 32
DEC_STYLE_DIM = 16


def _training_dir() -> Path:
    for c in (Path("/app/vendor/paradee/training"), Path(__file__).resolve().parents[2] / "vendor/paradee/training"):
        if (c / "scripts/student.py").exists():
            return c
    raise FileNotFoundError("upstream Paradee training code not found")


def load_upstream_paradee(assets_dir: str | Path, device="cpu", n_voices: int = 8):
    """Load upstream `TextStudent` + `VDecoder` from the released 1.3 PyTorch files."""
    tr = _training_dir()
    if str(tr / "scripts") not in sys.path:
        sys.path.insert(0, str(tr / "scripts"))
    from student import TextStudent
    from vhead import VDecoder

    assets_dir = Path(assets_dir)
    cfg = json.load(open(assets_dir / "config.json", encoding="utf-8"))
    ts = TextStudent("s+mlp", n_voices=n_voices).to(device).eval()
    sd = torch.load(assets_dir / "pytorch/text_side.pt", map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    missing, unexpected = ts.load_state_dict(sd, strict=False)
    if [k for k in missing if "style" not in k] or unexpected:
        raise RuntimeError(f"text_side mismatch: missing={missing} unexpected={unexpected}")
    vd = VDecoder(head="v2", n_voices=n_voices).to(device).eval()
    sd = torch.load(assets_dir / "pytorch/decoder.pt", map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    missing, unexpected = vd.load_state_dict(sd, strict=False)
    if [k for k in missing if not k.startswith(("head.out_b", "head.out_mod"))] or unexpected:
        raise RuntimeError(f"decoder mismatch: missing={missing} unexpected={unexpected}")
    return ts, vd, cfg


def text_forward_with_style(ts, ids, lengths, s_text, aln=None, mask=None):
    """Text side with explicit style.

    ids [B,T] long, lengths [B], s_text [B,32] or [32], aln optional [B,T,F].
    Returns dur [B,T] (pre-round), and if aln is given (F0 [B,2F], N [B,2F]).
    Always returns asr_tok [B,512,T] and the per-token encoding `d` [B,32,T].
    """
    ids = ids.long()
    B, T = ids.shape
    if mask is None:
        mask = torch.arange(T, device=ids.device)[None] >= lengths[:, None]
    s_text = torch.as_tensor(s_text, device=ids.device, dtype=torch.float32)
    if s_text.dim() == 1:
        s_text = s_text[None].expand(B, -1)
    bert = ts.bert(ids, attention_mask=(~mask).int())
    d_en = ts.bert_encoder(bert).transpose(-1, -2)
    d = ts.predictor.text_encoder(d_en, s_text, lengths, mask)
    x, _ = ts.predictor.lstm(d)
    dur = torch.sigmoid(ts.predictor.duration_proj(x)).sum(-1)
    t_en = ts.text_encoder(ids, lengths, mask)
    asr_tok = ts.asr_proj(t_en.transpose(-1, -2)).transpose(-1, -2)
    if aln is None:
        return dur, None, None, asr_tok, d
    en = d.transpose(-1, -2) @ aln
    F0, N = ts.predictor.F0Ntrain(en, s_text)
    return dur, F0, N, asr_tok, d


def build_alignment(pred_dur, F=None):
    """pred_dur [T] long -> [T,F] one-hot expansion matrix."""
    idx = torch.repeat_interleave(torch.arange(len(pred_dur), device=pred_dur.device), pred_dur)
    if F is None:
        F = len(idx)
    a = torch.zeros(len(pred_dur), F, device=pred_dur.device)
    a[idx[:F], torch.arange(min(F, len(idx)), device=pred_dur.device)] = 1
    return a


def decode_with_style(vd, asr, F0_curve, N, s_dec, noise=None, c0=None):
    """Decoder half with explicit style.

    asr [B,512,F], F0_curve [B,2F], N [B,2F], s_dec [B,16] or [16].
    Returns waveform [B, 600*F].
    """
    if s_dec.dim() == 1:
        s_dec = s_dec[None].expand(asr.shape[0], -1)
    F0 = vd.F0_conv(F0_curve.unsqueeze(1))
    Nn = vd.N_conv(N.unsqueeze(1))
    x = vd.encode(torch.cat([asr, F0, Nn], 1), s_dec)
    asr_res = vd.asr_res(asr)
    res = True
    for block in vd.decode:
        if res:
            x = torch.cat([x, asr_res, F0, Nn], 1)
        x = block(x, s_dec)
        if block.upsample_type != "none":
            res = False
    return vd.head(x, F0_curve, noise=noise, c0=c0)


@torch.no_grad()
def synth_with_styles(ts, vd, ids, s_text, s_dec, speed: float = 1.0, noise=None):
    """Full text->waveform synthesis with explicit style vectors.

    ids: [T] or [1,T] long. Returns float32 numpy waveform.
    """
    dev = next(ts.parameters()).device
    ids = torch.as_tensor(ids, device=dev, dtype=torch.long)
    if ids.dim() == 1:
        ids = ids[None]
    T = ids.shape[1]
    L = torch.tensor([T], device=dev)
    s_text = torch.as_tensor(s_text, device=dev, dtype=torch.float32).reshape(1, -1)
    s_dec = torch.as_tensor(s_dec, device=dev, dtype=torch.float32).reshape(1, -1)
    dur, _, _, asr_tok, d = text_forward_with_style(ts, ids, L, s_text)
    pred_dur = torch.round(dur / speed).clamp(min=1).long()[0]
    aln = build_alignment(pred_dur)[None]
    en = d.transpose(-1, -2) @ aln
    F0, N = ts.predictor.F0Ntrain(en, s_text)
    asr = asr_tok @ aln
    y = decode_with_style(vd, asr, F0, N, s_dec, noise=noise)
    return y[0].detach().float().cpu().numpy()


class StyleAdapter(nn.Module):
    """Map a reference-speaker feature vector to Paradee's native style vectors.

    in_dim -> hidden -> (text 32-d, decoder 16-d). Output is `base + delta`, with
    delta initialised near zero so a freshly initialised adapter starts at the
    mean released voice and fine-tuning moves away smoothly.
    """

    def __init__(self, in_dim: int, text_dim: int = TEXT_STYLE_DIM, dec_dim: int = DEC_STYLE_DIM,
                 hidden: int = 256, dropout: float = 0.1, base_text=None, base_dec=None):
        super().__init__()
        self.in_dim, self.text_dim, self.dec_dim = in_dim, text_dim, dec_dim
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, text_dim + dec_dim),
        )
        nn.init.trunc_normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        base_text = torch.zeros(text_dim) if base_text is None else torch.as_tensor(base_text).float()
        base_dec = torch.zeros(dec_dim) if base_dec is None else torch.as_tensor(base_dec).float()
        self.register_buffer("base_text", base_text)
        self.register_buffer("base_dec", base_dec)

    def set_feature_stats(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def forward(self, features):
        x = (features - self.feat_mean) / self.feat_std
        out = self.net(x)
        base = torch.cat([self.base_text, self.base_dec], dim=0)
        out = base + out
        return out[:, :self.text_dim], out[:, self.text_dim:]

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class CompactSpeakerEncoder(nn.Module):
    """Small log-mel speaker encoder for offline reference enrolment.

    Input: log-mel [B, 80, T] (16 kHz, 10 ms hop; normalised by the caller).
    Output: L2-normalised embedding [B, out_dim] (default 192 to match ECAPA).
    Designed for ~0.4-0.7M parameters.
    """

    def __init__(self, n_mels: int = 80, channels=(32, 64, 96, 128), out_dim: int = 192, dropout: float = 0.1):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.SiLU(),
            nn.Conv2d(c1, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.SiLU(),
        )
        self.block2 = self._block(c1, c2, stride=2)
        self.block3 = self._block(c2, c3, stride=2)
        self.block4 = self._block(c3, c4, stride=2)
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.att = nn.Linear(c4, 1)
        self.proj = nn.Sequential(nn.Linear(2 * c4, 256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, out_dim))

    @staticmethod
    def _block(cin, cout, stride=2):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.BatchNorm2d(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.SiLU(),
        )

    def forward(self, mel):
        # mel [B, n_mels, T] -> [B, 1, n_mels, T]
        x = mel.unsqueeze(1)
        x = self.stem(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.mean(2)                             # [B, c4, T'] (frequency mean; ONNX-friendly)
        x = x.transpose(1, 2)                     # [B, T', c4]
        w = torch.softmax(self.att(x), dim=1)     # [B, T', 1]
        mu = (w * x).sum(1)
        var = (w * (x - mu[:, None]) ** 2).sum(1)
        sd = torch.sqrt(var.clamp_min(1e-6))
        e = self.proj(torch.cat([mu, sd], dim=-1))
        return F.normalize(e, dim=-1)

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class TextStyleEncoder(nn.Module):
    """Compact character-level description encoder -> Gaussian voice latent.

    This is the voice-design front end: a small transformer reads an English
    description and predicts (mu, logvar) over a `z_dim` identity latent. The
    latent is passed through the same StyleAdapter as a reference embedding, so
    design and cloning share one native style interface. Param budget ~0.3-0.8M.
    """

    def __init__(self, vocab_size: int, z_dim: int = 64, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 3, max_len: int = 128, dropout: float = 0.1):
        super().__init__()
        self.z_dim, self.max_len = z_dim, max_len
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2 * z_dim)

    def forward(self, tokens, pad_mask=None):
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device)[None]
        x = self.tok(tokens) + self.pos(pos)
        x = self.enc(x, src_key_padding_mask=pad_mask)
        if pad_mask is not None:
            keep = (~pad_mask).float().unsqueeze(-1)
            x = (x * keep).sum(1) / keep.sum(1).clamp_min(1.0)
        else:
            x = x.mean(1)
        h = self.head(self.norm(x))
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 4.0)

    def sample(self, tokens, pad_mask=None, generator=None):
        mu, logvar = self.forward(tokens, pad_mask)
        eps = torch.randn(mu.shape, device=mu.device, generator=generator)
        return mu + torch.exp(0.5 * logvar) * eps, mu, logvar

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


# ============================================================================
# Phase 2: per-block (multi-vector) style conditioning
# ============================================================================
TEXT_BANK_SLOTS = 10   # 0 primary concat/LSTM, 1-3 DurationEncoder AdaLN, 4-6 F0 AdaLN, 7-9 N AdaLN
DEC_BANK_SLOTS = 5     # 0 encode, 1-4 decode AdaIN blocks


class MultiStyleAdapter(nn.Module):
    """Reference feature -> per-block style bank (K slots x slot_dim).

    Shares the Phase-1 StyleAdapter trunk and per-slot heads; initialises every
    slot from the corresponding Phase-1 adapter output so the initial function
    matches global conditioning, then lets each block specialise.
    """

    def __init__(self, in_dim: int, n_slots: int, slot_dim: int, hidden: int = 256,
                 dropout: float = 0.1, base=None):
        super().__init__()
        self.in_dim, self.n_slots, self.slot_dim = in_dim, n_slots, slot_dim
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, slot_dim) for _ in range(n_slots)])
        for h in self.heads:
            nn.init.trunc_normal_(h.weight, std=0.01); nn.init.zeros_(h.bias)
        base = torch.zeros(slot_dim) if base is None else torch.as_tensor(base).float()
        self.register_buffer("base", base[None].repeat(n_slots, 1))

    def set_feature_stats(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def forward(self, features):
        x = (features - self.feat_mean) / self.feat_std
        h = self.net(x)
        out = torch.stack([head(h) for head in self.heads], dim=1)  # [B, K, D]
        return out + self.base[None]

    def init_from_style_adapter(self, adapter_state: dict, slot_slice: slice):
        """Copy Phase-1 adapter trunk and selected output slice into every slot.

        `adapter_state` is a flattened `StyleAdapter.state_dict()` (keys like
        `net.0.weight`, `net.7.weight`, `base_text`, `feat_mean`).
        """
        for k in ("0.weight", "0.bias", "1.weight", "1.bias", "4.weight", "4.bias"):
            src = adapter_state[f"net.{k}"].float()
            dst = self.net[int(k.split(".")[0])]
            getattr(dst, "weight" if k.endswith("weight") else "bias").data.copy_(src)
        last = adapter_state["net.7.weight"].float()[slot_slice]  # [slot_dim, hidden]
        last_b = adapter_state["net.7.bias"].float()[slot_slice]
        for head in self.heads:
            head.weight.data.copy_(last); head.bias.data.copy_(last_b)
        base_key = "base_text" if self.n_slots == TEXT_BANK_SLOTS else "base_dec"
        base = adapter_state[base_key].float()
        self.base.copy_(base[None].repeat(self.n_slots, 1))
        self.feat_mean.copy_(adapter_state["feat_mean"].float())
        self.feat_std.copy_(adapter_state["feat_std"].float())

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


def _duration_encoder_with_bank(ts, d_en, bank, lengths, mask):
    """DurationEncoder forward with per-layer AdaLN styles (bank slots 1..3)."""
    p = ts.predictor
    x = d_en.permute(2, 0, 1)                    # [T,B,192]
    primary = bank[:, 0, :]                      # [B,32]
    s = primary.expand(x.shape[0], x.shape[1], -1)  # [T,B,32]
    x = torch.cat([x, s], axis=-1)               # [T,B,224]
    x.masked_fill_(mask.unsqueeze(-1).transpose(0, 1), 0.0)
    x = x.transpose(0, 1).transpose(-1, -2)      # [B,224,T]
    slot = 1
    for block in p.text_encoder.lstms:
        if isinstance(block, nn.LSTM):
            lengths_cpu = lengths if lengths.device == torch.device("cpu") else lengths.to("cpu")
            x = x.transpose(-1, -2)              # [B,T,224]
            x = nn.utils.rnn.pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
            block.flatten_parameters()
            x, _ = block(x)
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)
            x = F.dropout(x, p=0.1, training=False)
            x = x.transpose(-1, -2)              # [B,192,T]
            x_pad = torch.zeros(x.shape[0], x.shape[1], mask.shape[-1], device=x.device)
            x_pad[:, :, :x.shape[-1]] = x
            x = x_pad
        else:
            ms = bank[:, slot, :]
            slot += 1
            x = block(x.transpose(-1, -2), ms).transpose(-1, -2)
            x = torch.cat([x, s.permute(1, 2, 0)], axis=1)
            x.masked_fill_(mask.unsqueeze(-1).transpose(-1, -2), 0.0)
    return x.transpose(-1, -2)                   # [B,T,224]


def text_forward_with_bank(ts, ids, lengths, bank, aln=None, mask=None):
    """Text side with per-block style bank [B,10,32]. Mirrors text_forward_with_style."""
    ids = ids.long(); B, T = ids.shape
    if mask is None:
        mask = torch.arange(T, device=ids.device)[None] >= lengths[:, None]
    bank = torch.as_tensor(bank, device=ids.device, dtype=torch.float32)
    bert = ts.bert(ids, attention_mask=(~mask).int())
    d_en = ts.bert_encoder(bert).transpose(-1, -2)
    d = _duration_encoder_with_bank(ts, d_en, bank, lengths, mask)   # [B,T,224]
    x, _ = ts.predictor.lstm(d)
    dur = torch.sigmoid(ts.predictor.duration_proj(x)).sum(-1)
    t_en = ts.text_encoder(ids, lengths, mask)
    asr_tok = ts.asr_proj(t_en.transpose(-1, -2)).transpose(-1, -2)
    if aln is None:
        return dur, None, None, asr_tok, d
    en = d.transpose(-1, -2) @ aln                                   # [B,224,F]
    sx, _ = ts.predictor.shared(en.transpose(-1, -2))                # [B,F,192]
    F0 = sx.transpose(-1, -2); Nn = sx.transpose(-1, -2)
    for i, block in enumerate(ts.predictor.F0):
        F0 = block(F0, bank[:, 4 + i, :])
    for i, block in enumerate(ts.predictor.N):
        Nn = block(Nn, bank[:, 7 + i, :])
    F0 = ts.predictor.F0_proj(F0).squeeze(1)
    Nn = ts.predictor.N_proj(Nn).squeeze(1)
    return dur, F0, Nn, asr_tok, d


def decode_with_bank(vd, asr, F0_curve, N, bank, noise=None, c0=None):
    """Decoder half with per-block style bank [B,5,16]."""
    if bank.dim() == 2:
        bank = bank[:, None, :].expand(-1, DEC_BANK_SLOTS, -1)
    F0 = vd.F0_conv(F0_curve.unsqueeze(1)); Nn = vd.N_conv(N.unsqueeze(1))
    x = vd.encode(torch.cat([asr, F0, Nn], 1), bank[:, 0, :])
    asr_res = vd.asr_res(asr); res = True
    for i, block in enumerate(vd.decode):
        if res:
            x = torch.cat([x, asr_res, F0, Nn], 1)
        x = block(x, bank[:, 1 + i, :])
        if block.upsample_type != "none":
            res = False
    return vd.head(x, F0_curve, noise=noise, c0=c0)


@torch.no_grad()
def synth_with_banks(ts, vd, ids, text_bank, dec_bank, speed: float = 1.0, noise=None):
    """Full synthesis with per-block styles. Returns float32 numpy waveform."""
    dev = next(ts.parameters()).device
    ids = torch.as_tensor(ids, device=dev, dtype=torch.long)
    if ids.dim() == 1:
        ids = ids[None]
    T = ids.shape[1]; L = torch.tensor([T], device=dev)
    text_bank = torch.as_tensor(text_bank, device=dev, dtype=torch.float32)
    dec_bank = torch.as_tensor(dec_bank, device=dev, dtype=torch.float32)
    if text_bank.dim() == 2:
        text_bank = text_bank[None]
    if dec_bank.dim() == 2:
        dec_bank = dec_bank[None]
    dur, _, _, asr_tok, d = text_forward_with_bank(ts, ids, L, text_bank)
    pred_dur = torch.round(dur / speed).clamp(min=1).long()[0]
    aln = build_alignment(pred_dur)[None]
    _, F0, N, _, _ = text_forward_with_bank(ts, ids, L, text_bank, aln=aln)
    asr = asr_tok @ aln
    y = decode_with_bank(vd, asr, F0, N, dec_bank, noise=noise)
    return y[0].detach().float().cpu().numpy()


# Alias bank slot layout for docs/tests
TEXT_BANK_LAYOUT = {"primary": 0, "duration_adaln": [1, 2, 3], "f0_blocks": [4, 5, 6], "n_blocks": [7, 8, 9]}
DEC_BANK_LAYOUT = {"encode": 0, "decode_blocks": [1, 2, 3, 4]}
