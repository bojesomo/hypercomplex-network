"""Reproduction of HMKD (Du, Tong, Hao et al., "An uncertainty-aware heterogeneous multi-level
knowledge distillation framework for lightweight audio-visual recognition of fish feeding
intensity", Information Processing in Agriculture, 2026), for local comparison.

Fusion topology, shared by the teacher (S3D + CNN6) and the student (MoViNet-A0 + EfficientAT):

  RAGate (Eqs. 7-10)   physical reliability r_k = clip(sigmoid(kappa_k * norm(E_k)), 0.05, 0.95)
                       from waveform energy (audio) and inter-frame difference energy (video),
                       blended with a semantic gate w_base = MLP([mean F_a; mean F_v]); the blend
                       coefficient alpha grows linearly with training progress.
  BRFF (Eqs. 11-14)    residual projections to a 512-d space, bidirectional multi-head cross-
                       attention (8 heads), then LBP-Lite: Z* = Z + U(P_a Z_a (.) P_v Z_v), rank 128.
  RADF (Eqs. 15-16)    Clip-DropMix on the sequences while training, global average pooling, a shared
                       prediction layer giving y_a and y_v, and class-wise fusion weights
                       alpha = act(W [y'_a ; y'_v] + b), W in R^{C x 2C};
                       Y = alpha (.) y_a + (1 - alpha) (.) y_v.

Things the paper does not specify, chosen here and marked ASSUMPTION:
  * audio and video sequences are resampled to a common length (``seq_len``) so that the
    LBP-Lite Hadamard product (Eqs. 13-14) is defined;
  * the reliability statistics use log energies, batch statistics while training and running
    statistics at evaluation (so batch size 1 works);
  * Clip-DropMix: with probability ``dropmix_p`` per sample, one time step is either zeroed or swapped
    between modalities (50/50);
  * ``alpha_act='softmax'`` follows Eq. 15 literally (softmax over classes); 'sigmoid' is the
    per-class alternative.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import build_backbone


def _resample(x, T):  # (B, T0, D) -> (B, T, D)
    return x if x.shape[1] == T else F.adaptive_avg_pool1d(x.transpose(1, 2), T).transpose(1, 2)


class RAGate(nn.Module):
    def __init__(self, a_dim, v_dim, clip=(0.05, 0.95), kappa_a=1.0, kappa_v=1.0, hidden=256, momentum=0.1):
        super().__init__()
        self.clip, self.kappa = clip, (kappa_a, kappa_v)
        self.base = nn.Sequential(nn.Linear(a_dim + v_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.momentum = momentum
        self.register_buffer('run_mean', torch.zeros(2))
        self.register_buffer('run_std', torch.ones(2))

    def _norm(self, e, k):  # ASSUMPTION: running statistics at evaluation
        if self.training and e.shape[0] > 1:
            m, s = e.mean(), e.std().clamp_min(1e-6)
            with torch.no_grad():
                self.run_mean[k].lerp_(m.detach(), self.momentum)
                self.run_std[k].lerp_(s.detach(), self.momentum)
        else:
            m, s = self.run_mean[k], self.run_std[k]
        return (e - m) / s

    def forward(self, fa, fv, wav, video, alpha: float):
        with torch.no_grad():  # physical statistics: no gradient (paper Sec. 2.3.2)
            ea = torch.log(wav.float().pow(2).mean(-1) + 1e-8)
            ev = torch.log((video[:, :, 1:] - video[:, :, :-1]).abs().mean((1, 2, 3, 4)) + 1e-8) \
                if video.shape[2] > 1 else torch.zeros_like(ea)
        ra = torch.sigmoid(self.kappa[0] * self._norm(ea, 0)).clamp(*self.clip)
        rv = torch.sigmoid(self.kappa[1] * self._norm(ev, 1)).clamp(*self.clip)
        w_base = torch.sigmoid(self.base(torch.cat([fa.mean(1), fv.mean(1)], -1))).squeeze(-1)
        w_star = w_base * ra / (w_base * ra + (1 - w_base) * rv + 1e-8)
        wa = (1 - alpha) * w_base + alpha * w_star
        return wa, 1 - wa


class BRFFLayer(nn.Module):
    def __init__(self, dim=512, heads=8, lowrank=128, dropout=0.1):
        super().__init__()
        self.att_a = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.att_v = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln_a, self.ln_v = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.Pa, self.Pv = nn.Linear(dim, lowrank, bias=False), nn.Linear(dim, lowrank, bias=False)
        self.U = nn.Linear(lowrank, dim)

    def forward(self, ra, rv):
        za = self.ln_a(ra + self.att_a(ra, rv, rv, need_weights=False)[0])     # Eq. 11
        zv = self.ln_v(rv + self.att_v(rv, ra, ra, need_weights=False)[0])     # Eq. 12
        inter = self.U(self.Pa(za) * self.Pv(zv))                              # LBP-Lite
        return za, zv, za + inter, zv + inter                                  # Eqs. 13-14


class HMKDNet(nn.Module):
    def __init__(self, audio: dict, video: dict, num_classes: int = 4, a_dim: int = 512, v_dim: int = 1024,
                 hidden: int = 512, heads: int = 8, layers: int = 1, lowrank: int = 128, seq_len: int = 8,
                 gate_clip=(0.05, 0.95), kappa_a: float = 1.0, kappa_v: float = 1.0, dropmix_p: float = 0.5,
                 alpha_act: str = 'softmax', dropout: float = 0.1):
        super().__init__()
        self.audio = build_backbone(audio)
        self.video = build_backbone(video)
        ca, cv = self.audio.stage_dims[-1], self.video.stage_dims[-1]
        # heterogeneous front ends are projected to the teacher's dimensions (512 audio, 1024 video)
        self.enc_a = nn.Identity() if ca == a_dim else nn.Linear(ca, a_dim)
        self.enc_v = nn.Identity() if cv == v_dim else nn.Linear(cv, v_dim)
        self.gate = RAGate(a_dim, v_dim, gate_clip, kappa_a, kappa_v)
        self.res_a = nn.Linear(a_dim, hidden)     # residual linear projection (residual when dims match)
        self.res_v = nn.Linear(v_dim, hidden)
        self.a_residual, self.v_residual = a_dim == hidden, v_dim == hidden
        self.brff = nn.ModuleList([BRFFLayer(hidden, heads, lowrank, dropout) for _ in range(layers)])
        self.pred = nn.Linear(hidden, num_classes)                             # shared prediction layer
        self.prior_a, self.prior_v = nn.Linear(hidden, num_classes), nn.Linear(hidden, num_classes)
        self.fuse_W = nn.Linear(2 * num_classes, num_classes)                  # W in R^{C x 2C}, b
        self.alpha_act, self.dropmix_p, self.seq_len = alpha_act, dropmix_p, seq_len
        self.dim = hidden
        self.progress = 1.0
        self.missing: Optional[str] = None

    def set_progress(self, p: float):
        self.progress = float(min(max(p, 0.0), 1.0))

    def _dropmix(self, za, zv):
        if not self.training or self.dropmix_p <= 0:
            return za, zv
        B, T, _ = za.shape
        za, zv = za.clone(), zv.clone()
        for b in range(B):
            if torch.rand(()) < self.dropmix_p:
                t = int(torch.randint(T, ()))
                if torch.rand(()) < 0.5:
                    za[b, t] = 0
                    zv[b, t] = 0
                else:
                    za[b, t], zv[b, t] = zv[b, t].clone(), za[b, t].clone()
        return za, zv

    def forward(self, waveform, video):
        fa = self.enc_a(self.audio(waveform)[-1])                              # (B, Ta, 512)
        fv = self.enc_v(self.video(video)[-1])                                 # (B, Tv, 1024)
        fa, fv = _resample(fa, self.seq_len), _resample(fv, self.seq_len)      # ASSUMPTION: common length
        wa, wv = self.gate(fa, fv, waveform, video, self.progress)
        if self.missing == 'audio':
            wa, wv = torch.zeros_like(wa), torch.ones_like(wv)
        elif self.missing == 'video':
            wa, wv = torch.ones_like(wa), torch.zeros_like(wv)
        fa, fv = fa * wa[:, None, None], fv * wv[:, None, None]
        ra = fa + self.res_a(fa) if self.a_residual else self.res_a(fa)
        rv = fv + self.res_v(fv) if self.v_residual else self.res_v(fv)
        za_s, zv_s = ra, rv
        za, zv = ra, rv
        for layer in self.brff:
            za_att, zv_att, za, zv = layer(za, zv)
        za_d, zv_d = self._dropmix(za, zv)
        ha, hv = za_d.mean(1), zv_d.mean(1)
        ya, yv = self.pred(ha), self.pred(hv)
        logit_alpha = self.fuse_W(torch.cat([self.prior_a(ha), self.prior_v(hv)], -1))
        alpha = torch.softmax(logit_alpha, -1) if self.alpha_act == 'softmax' else torch.sigmoid(logit_alpha)
        y = alpha * ya + (1 - alpha) * yv
        return {'logits': y, 'logits_a': ya, 'logits_v': yv, 'feat': 0.5 * (ha + hv), 'feat_a': ha, 'feat_v': hv,
                'hmkd': {'f_res_a': za_s, 'f_res_v': zv_s, 'z_a': za_att, 'z_v': zv_att, 'gate_a': wa, 'alpha': alpha}}
