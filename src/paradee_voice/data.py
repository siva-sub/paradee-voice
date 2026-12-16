"""Data loading and collation for the Kokoro28 continuous-conditioning pilot."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F


class PilotCorpus:
    """Pilot corpus, optionally merging additional synthetic-speaker corpora.

    `extra_dirs` (e.g. `kokoro28_blends`) contribute train-only speakers. They
    must provide `voices/*.pt`, `refs/<voice>/ref_j.wav`, and `ref_features.pt`.
    """

    def __init__(self, corpus_dir: str | Path, feature_file: str | None = None, extra_dirs=None, feature_kind: str = "ecapa_stats"):
        self.dir = Path(corpus_dir)
        self.roots = [self.dir] + [Path(x) for x in (extra_dirs or [])]
        self.feature_kind = feature_kind
        self.meta = json.load(open(self.dir / "meta.json", encoding="utf-8"))
        self.voices = {}
        self.voice_root = {}
        for root in self.roots:
            for vp in sorted((root / "voices").glob("*.pt")):
                v = vp.stem
                self.voices[v] = torch.load(vp, map_location="cpu", weights_only=False)
                self.voice_root[v] = root
        # splits: main meta defines train/dev/test; extra roots are train-only
        self.splits = {"train": list(self.meta["splits"]["train"]), "dev": list(self.meta["splits"]["dev"]),
                       "test": list(self.meta["splits"]["test"])}
        for root in self.roots[1:]:
            for vp in sorted((root / "voices").glob("*.pt")):
                v = vp.stem
                if v not in self.splits["train"] + self.splits["dev"] + self.splits["test"]:
                    self.splits["train"].append(v)
        # Text-side positions are fixed at 512 (BOS + up to 510 phonemes + EOS);
        # drop overlong real rows (e.g. LCV target spans with >510 phonemes).
        self.train_rows = [r for v in self.splits["train"] if v in self.voices for r in self.voices[v]["targets"] if len(r["ids"]) <= 512]
        self.dev_rows = [r for v in self.splits["dev"] if v in self.voices for r in self.voices[v]["targets"] if len(r["ids"]) <= 512]
        self.test_rows = [r for v in self.splits["test"] if v in self.voices for r in self.voices[v]["targets"] if len(r["ids"]) <= 512]
        # ref features
        feat_voices = {}
        for root in self.roots:
            ff = Path(feature_file) if (feature_file and root == self.dir) else root / "ref_features.pt"
            if not ff.exists():
                raise FileNotFoundError(f"missing ref features {ff}; run precompute_features.py")
            d = torch.load(ff, map_location="cpu", weights_only=False)
            feat_voices.update(d["voices"])
        self.ref_feats = {"voices": feat_voices}
        self.descriptors = {}
        if feature_kind == "rich":
            import os
            for root in self.roots:
                dp = root / "ref_descriptors.pt"
                if not dp.exists():
                    raise FileNotFoundError(f"missing {dp}; run compute_descriptors.py")
                d = torch.load(dp, map_location="cpu", weights_only=False)
                self.descriptors.update(d["voices"])
        allf = []
        for v in self.splits["train"]:
            for r in feat_voices.get(v, []):
                if feature_kind == "rich":
                    allf.append(self.descriptors[v][r["ref_idx"]]["rich"])
                else:
                    allf.append(torch.cat([r["ecapa"], r["stats"]]))
        X = torch.stack(allf)
        self.feature_mean = X.mean(0); self.feature_std = X.std(0).clamp_min(1e-6)
        self.feature_dim = self.feature_mean.numel()
        self.ref_feats["feature_mean"] = self.feature_mean
        self.ref_feats["feature_std"] = self.feature_std

    def ref_wav(self, voice, j: int) -> Path:
        root = self.voice_root[voice]
        return root / "refs" / voice / f"ref_{j}.wav"

    def target_wav_path(self, voice, target_id: str) -> Path:
        # used by eval scripts; not materialised for training rows
        root = self.voice_root[voice]
        return root / "refs" / voice / f"ref_0.wav"

    def _ref_list(self, voice):
        return self.ref_feats["voices"][voice]

    def sample_feature(self, voice, ref_idx: int | None = None, rng: random.Random | None = None):
        """One reference clip's feature (training-style enrolment)."""
        refs = self._ref_list(voice)
        if ref_idx is None:
            ref_idx = (rng or random).randrange(len(refs))
        if self.feature_kind == "rich":
            return self.descriptors[voice][ref_idx]["rich"].float()
        r = refs[ref_idx]
        return torch.cat([r["ecapa"], r["stats"]])

    def mean_feature(self, voice, k: int | None = None):
        """Average feature over reference clips (evaluation-style enrolment)."""
        refs = self._ref_list(voice)
        if k is not None:
            refs = refs[:k]
        if self.feature_kind == "rich":
            D = [self.descriptors[voice][r["ref_idx"]]["descriptor"] for r in refs]
            e = torch.stack([r["ecapa"] for r in refs]).mean(0)
            e = F.normalize(e, dim=0)
            # rich = [ecapa, descriptors]; average descriptors
            return torch.cat([e, torch.stack(D).mean(0)])
        e = torch.stack([r["ecapa"] for r in refs]).mean(0)
        e = F.normalize(e, dim=0)
        st = torch.stack([r["stats"] for r in refs]).mean(0)
        return torch.cat([e, st])


def _align_matrix(pred_dur, Fmax=None):
    pred_dur = torch.as_tensor(pred_dur, dtype=torch.long)
    idx = torch.repeat_interleave(torch.arange(len(pred_dur)), pred_dur)
    F = len(idx) if Fmax is None else Fmax
    a = torch.zeros(len(pred_dur), F)
    n = min(F, len(idx))
    a[idx[:n], torch.arange(n)] = 1
    return a


def text_batch(corpus: PilotCorpus, rows, features=None, rng=None):
    """Pad full teacher utterances for text-side training/eval.

    features: optional [B, D]; if None sample one reference per row.
    Returns dict of tensors (not yet moved to device).
    """
    B = len(rows)
    if features is None:
        features = torch.stack([corpus.sample_feature(r["voice"], rng=rng) for r in rows])
    T = max(len(r["ids"]) for r in rows)
    Fmax = max(int(r["pred_dur"].sum()) for r in rows)
    ids = torch.zeros(B, T, dtype=torch.long)
    L = torch.tensor([len(r["ids"]) for r in rows], dtype=torch.long)
    dur = torch.zeros(B, T)
    aln = torch.zeros(B, T, Fmax)
    F0 = torch.zeros(B, 2 * Fmax)
    N = torch.zeros(B, 2 * Fmax)
    t_en = torch.zeros(B, 512, T)
    tm = torch.zeros(B, T, dtype=torch.bool)
    fm = torch.zeros(B, 2 * Fmax, dtype=torch.bool)
    for i, r in enumerate(rows):
        t = len(r["ids"]); f = int(r["pred_dur"].sum())
        ids[i, :t] = r["ids"].long()
        dur[i, :t] = r["dur"].float()
        t_en[i, :, :t] = r["t_en"].float()
        aln[i, :t, :f] = _align_matrix(r["pred_dur"], f)
        F0[i, :2 * f] = r["F0"][:2 * f].float()
        N[i, :2 * f] = r["N"][:2 * f].float()
        tm[i, :t] = True; fm[i, :2 * f] = True
    return {"ids": ids, "lengths": L, "dur": dur, "aln": aln, "F0": F0, "N": N,
            "t_en": t_en, "tm": tm, "fm": fm, "features": features.float(),
            "voices": [r["voice"] for r in rows]}


def decoder_batch(corpus: PilotCorpus, rows, seg: int = 64, features=None, rng=None, train: bool = True):
    """Random (or first) fixed-length frame segments with matched teacher features/audio."""
    B = len(rows)
    if features is None:
        features = torch.stack([corpus.sample_feature(r["voice"], rng=rng) for r in rows])
    Fmax = seg
    asr = torch.zeros(B, 512, Fmax)
    F0 = torch.zeros(B, 2 * Fmax)
    N = torch.zeros(B, 2 * Fmax)
    audio = torch.zeros(B, 600 * Fmax)
    lens = torch.zeros(B, dtype=torch.long)
    c0 = torch.zeros(B)
    for i, r in enumerate(rows):
        f_total = int(r["pred_dur"].sum())
        if train and f_total > seg:
            a = (rng or random).randint(0, f_total - seg)
        else:
            a = 0 if not train else max(0, (f_total - seg) // 2)
        f = min(seg, f_total)
        if f <= 0:
            continue
        c0[i] = (r["F0"][:2 * a].double() * 300 / 24000).sum() % 1
        aln = _align_matrix(r["pred_dur"], f_total)
        if "cond_F0" in r and "cond_N" in r and "cond_asr" in r:
            # student-consistent conditioning (for real-domain decoder fine-tuning)
            asr[i, :, :f] = r["cond_asr"].float()[:, a:a + f]
            F0[i, :2 * f] = r["cond_F0"][2 * a:2 * (a + f)].float()
            N[i, :2 * f] = r["cond_N"][2 * a:2 * (a + f)].float()
        else:
            a_full = r["t_en"].float() @ aln  # [512, F_total]
            asr[i, :, :f] = a_full[:, a:a + f]
            F0[i, :2 * f] = r["F0"][2 * a:2 * (a + f)].float()
            N[i, :2 * f] = r["N"][2 * a:2 * (a + f)].float()
        au = r["audio"][600 * a:600 * (a + f)].float() / 32767.0
        audio[i, :600 * f] = au
        lens[i] = f
    return {"asr": asr, "F0": F0, "N": N, "audio": audio, "lens": lens, "c0": c0.float(),
            "features": features.float(), "voices": [r["voice"] for r in rows]}
