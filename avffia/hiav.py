"""HiAV-FFIA: a hierarchical audio-visual model for fish feeding intensity (event -> moment ->
segment -> clip), built on the AV-MixNet encoder. The session level (step 5) is a separate,
second-stage head in avffia/session.py.

Inspired by the scale hierarchy of MLLM-HWSI (Alawode et al., CVPR 2026: cell -> patch -> region ->
slide), with no language model. The levels map to feeding as:

  1. EVENT   the top-k motion hotspots per video frame and the top-k onset frequency bins per audio
             step, taken from an early, high-resolution stage of each CNN. An Event-Event
             Attention Fusion block (EEAF, the analogue of MLLM-HWSI's cell-to-patch CCAF)
             merges each step's events into one token, which are then pooled to T_m moments
             per modality.
  2. MOMENT  audio and video moment tokens are fused by hypercomplex component mixing
             ([a, v, a*v, a-v] as quaternion components, one Hamilton product). A learned
             relevance r_t in (0, 1) scores each moment (step 2: selection; it weights the
             pooling and is reported for interpretability).
  3. SEGMENT relevance-weighted pooling of consecutive moments (default 4 segments of 0.5 s).
  4. CLIP    attention pooling over segments, combined with AV-MixNet's own clip features.

Every level has a classifier. The hierarchical losses in avffia/losses.HierLoss add audio-video
contrastive alignment at the moment, segment and clip levels (step 3), and top-down cross-scale
consistency, clip -> segment -> moment (step 4).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cnn_mixer import _to_canonical
from .hyper import HyperBlock, hlinear
from .mixnet import AVMixNet


def _sincos(x: torch.Tensor, n: int = 4) -> torch.Tensor:
    """Sinusoidal features of coordinates in [0, 1]: (..., d) -> (..., d * 2n)."""
    freqs = (2.0 ** torch.arange(n, device=x.device, dtype=x.dtype)) * math.pi
    ang = x[..., None] * freqs
    return torch.cat([ang.sin(), ang.cos()], -1).flatten(-2)


class EventEncoder(nn.Module):
    """Step 1: pick the top-k salient positions per time step of a feature map and fuse them into one
    token per step (EEAF: a CLS query and one hypercomplex transformer block over the k events).

    Video map (B, C, T, H, W): saliency = temporal-difference magnitude (motion) + a learned 1x1 score.
    Audio map (B, C, T, F):    saliency = positive temporal difference (onsets) + a learned 1x1 score.
    """

    def __init__(self, channels: int, dim: int, k: int, kind: str, n_divs: int = 4, num_heads: int = 4):
        super().__init__()
        assert kind in ('audio', 'video')
        self.kind, self.k = kind, k
        self.score = nn.Linear(channels, 1)  # learned saliency, zero-initialised (starts at the motion/onset prior)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        self.proj = nn.Sequential(hlinear(channels, dim, n_divs), nn.LayerNorm(dim))
        self.pos = nn.Linear(16 if kind == 'video' else 8, dim)  # sinusoidal (y, x) or (f) features
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.block = HyperBlock(dim, num_heads, 2.0, n_divs, ls_init=1e-1)
        self.norm = nn.LayerNorm(dim)
        self.record = False
        self.last_idx: Optional[torch.Tensor] = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: video (B, C, T, H, W) or canonical audio (B, C, T, F) -> (B, T, D) step tokens."""
        B, C, T = h.shape[:3]
        grid = h.shape[3:]
        x = h.flatten(3).permute(0, 2, 3, 1)                                   # (B, T, P, C)
        P = x.shape[2]
        d = torch.cat([x[:, 1:2] - x[:, :1], x[:, 1:] - x[:, :-1]], 1) if T > 1 else torch.zeros_like(x)
        prior = (d.abs() if self.kind == 'video' else F.relu(d)).mean(-1)      # motion / onset strength
        sal = prior + self.score(x).squeeze(-1)                                 # (B, T, P)
        k = min(self.k, P)
        top = sal.topk(k, dim=-1)
        idx = top.indices                                                       # (B, T, k)
        # hard top-k is not differentiable: weight each selected event by a softmax over the selected
        # saliencies (scaled to mean 1) so the learned saliency score receives gradients
        wsel = torch.softmax(top.values, -1)[..., None] * k                    # (B, T, k, 1)
        if self.record:
            self.last_idx = idx.detach()
        ev = x.gather(2, idx[..., None].expand(-1, -1, -1, C))                  # (B, T, k, C)
        if self.kind == 'video':
            H, W = grid
            yy = (idx // W).float().add(0.5) / H
            xx = (idx % W).float().add(0.5) / W
            pos = _sincos(torch.stack([yy, xx], -1))
        else:
            pos = _sincos(((idx.float() + 0.5) / P)[..., None])
        tok = (self.proj(ev) + self.pos(pos)) * wsel                            # (B, T, k, D)
        tok = torch.cat([self.cls.expand(B * T, -1, -1), tok.flatten(0, 1)], 1)  # CLS first
        return self.norm(self.block(tok)[:, 0]).view(B, T, -1)


class ComponentFuse(nn.Module):
    """Fuse audio and video tokens as quaternion components [a, v, a*v, a-v] mixed by one Hamilton product."""

    def __init__(self, dim: int, n_divs: int = 4):
        super().__init__()
        self.na, self.nv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mix = hlinear(4 * dim, dim, 4 if n_divs > 1 else 1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, a, v):
        a, v = self.na(a), self.nv(v)
        return self.norm(self.mix(torch.cat([a, v, a * v, a - v], -1)))


class HiAVNet(AVMixNet):
    def __init__(self, *args, event_stage: int = 1, k_video: int = 8, k_audio: int = 4, moments: int = 8,
                 segment_len: int = 2, hier_dim: Optional[int] = None, use_events: bool = True,
                 use_relevance: bool = True, **kw):
        super().__init__(*args, **kw)
        D = hier_dim or self.dim
        n = kw.get('n_divs', 4)
        nc = self.head[-1].out_features
        self.head = nn.Identity()  # replaced by `final` below (keeps every parameter in use)
        self.event_stage, self.moments, self.segment_len = event_stage, moments, segment_len
        assert moments % segment_len == 0, 'moments must be a multiple of segment_len'
        self.use_events, self.use_relevance = use_events, use_relevance  # ablation switches (steps 1, 2)
        if use_events:
            self.ev_a = EventEncoder(self.audio.stage_dims[event_stage], D, k_audio, 'audio', n)
            self.ev_v = EventEncoder(self.video.stage_dims[event_stage], D, k_video, 'video', n)
        # last-stage time tokens add semantic context to each moment
        self.ctx_a = nn.Sequential(hlinear(self.audio.stage_dims[-1], D, n), nn.LayerNorm(D))
        self.ctx_v = nn.Sequential(hlinear(self.video.stage_dims[-1], D, n), nn.LayerNorm(D))
        self.fuse = ComponentFuse(D, n)
        self.relevance = nn.Linear(D, 1) if use_relevance else None
        self.seg_query = nn.Parameter(torch.zeros(D))
        self.clip_query = nn.Parameter(torch.zeros(D))
        self.head_m = nn.Linear(D, nc)
        self.head_s = nn.Linear(D, nc)
        self.head_c = nn.Linear(D, nc)
        # the clip head sees the hierarchical clip token and AV-MixNet's fused clip features
        self.final = nn.Sequential(hlinear(D + 3 * self.dim, self.dim, n), nn.GELU(), nn.Dropout(0.2),
                                   nn.Linear(self.dim, nc))
        self.hier_dim = D

    @staticmethod
    def _pool_time(x, T):  # (B, T0, D) -> (B, T, D)
        return F.adaptive_avg_pool1d(x.transpose(1, 2), T).transpose(1, 2)

    def set_record(self, flag: bool = True):
        if self.use_events:
            self.ev_a.record = self.ev_v.record = flag
        self.set_record_maps(flag)

    def forward(self, waveform: torch.Tensor, video: torch.Tensor):
        B = waveform.shape[0]
        keep = self._keep_masks(B, waveform.device)
        ha, hv = self.audio.prepare(waveform), self.video.prepare(video)
        summaries: Dict[int, torch.Tensor] = {}
        ev_maps = None
        for s in range(self.num_stages):
            ha, hv = self.audio.run_stage(s, ha), self.video.run_stage(s, hv)
            if str(s) in self.mixers:
                ha, hv, summaries[s] = self.mixers[str(s)](ha, hv, keep)
            if s == self.event_stage:
                ev_maps = (_to_canonical(ha, self.audio.map_layout), hv)

        # ---- AV-MixNet clip features (as in AVMixNet.forward)
        seqs = [F.interpolate(summaries[s].transpose(1, 2), size=self.head_time, mode='linear',
                              align_corners=False).transpose(1, 2) for s in self.mix_stages]
        z = self.agg(torch.cat(seqs, -1))
        zf = self.norm_z(z.mean(1) + z.amax(1))
        a_last = self.audio.tokens(self.num_stages - 1, ha)                    # (B, Ta, Ca)
        v_last = self.video.tokens(self.num_stages - 1, hv)                    # (B, Tv*g*g, Cv)
        af, vf = self.proj_a(a_last).mean(1), self.proj_v(v_last).mean(1)

        # ---- 1. events -> step tokens -> moments
        M = self.moments
        am = self._pool_time(self.ctx_a(a_last), M)
        if self.use_events:
            am = am + self._pool_time(self.ev_a(ev_maps[0]), M)
        Tv = hv.shape[2]
        v_time = self.ctx_v(v_last.view(B, Tv, -1, v_last.shape[-1]).mean(2))   # (B, Tv, D)
        vm = self._pool_time(v_time, M)
        if self.use_events:
            vm = vm + self._pool_time(self.ev_v(ev_maps[1]), M)
        if keep is not None:
            am, vm = am * keep[0][:, None, None], vm * keep[1][:, None, None]
        fm = self.fuse(am, vm)                                                 # (B, M, D) fused moments

        # ---- 2. relevance
        rel_logit = self.relevance(fm).squeeze(-1) if self.use_relevance else fm.new_zeros(fm.shape[:2])
        rel = torch.sigmoid(rel_logit)

        # ---- 3. segments: relevance-weighted pooling of consecutive moments
        G, L = M // self.segment_len, self.segment_len
        w = torch.softmax(rel_logit.view(B, G, L) + fm.view(B, G, L, -1) @ self.seg_query / math.sqrt(fm.shape[-1]), -1)
        fs = (fm.view(B, G, L, -1) * w[..., None]).sum(2)                      # (B, G, D)
        as_ = am.view(B, G, L, -1).mean(2)
        vs = vm.view(B, G, L, -1).mean(2)

        # ---- 4. clip: attention pooling over segments
        cw = torch.softmax(fs @ self.clip_query / math.sqrt(fs.shape[-1]) + rel.view(B, G, L).mean(-1).log(), -1)
        fc = (fs * cw[..., None]).sum(1)                                       # (B, D)

        af_f, vf_f = (af, vf) if keep is None else (af * keep[0][:, None], vf * keep[1][:, None])
        out = {
            'logits': self.final(torch.cat([fc, zf, af_f, vf_f], -1)),
            'feat': fc, 'feat_a': af, 'feat_v': vf, 'fused_tokens': summaries,
            'hier': {
                'moment_logits': self.head_m(fm), 'segment_logits': self.head_s(fs), 'clip_logits': self.head_c(fc),
                'a_moment': am, 'v_moment': vm, 'a_segment': as_, 'v_segment': vs,
                'a_clip': am.mean(1), 'v_clip': vm.mean(1), 'relevance': rel, 'segment_weights': cw,
                'keep': keep,
            },
        }
        if self.aux_heads:
            out['logits_a'] = self.head_a(af)
            out['logits_v'] = self.head_v(vf)
        return out
