"""Training objectives: supervised AV loss and multi-level knowledge distillation."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hyper import hlinear


class AVLoss(nn.Module):
    """Cross-entropy on the fused logits, plus down-weighted audio-only and video-only auxiliary losses.

    The auxiliary heads make each branch learn on its own, which counters modality imbalance:
    without them the video stream tends to dominate and the audio branch under-trains.
    """

    def __init__(self, aux_weight: float = 0.3, label_smoothing: float = 0.1):
        super().__init__()
        self.aux_weight = aux_weight
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, out: Dict[str, torch.Tensor], target: torch.Tensor) -> Dict[str, torch.Tensor]:
        losses = {'ce': self.ce(out['logits'], target)}
        if self.aux_weight > 0 and 'logits_a' in out:
            losses['aux'] = self.aux_weight * 0.5 * (self.ce(out['logits_a'], target) + self.ce(out['logits_v'], target))
        return losses


def kd_kl(student_logits, teacher_logits, T: float, style: str = 'hinton'):
    """``hinton``: both sides softened by T, scaled by T^2 (Hinton et al., 2015).
    ``uffia``: only the teacher is softened, KL(softmax(t / T) || softmax(s)), as in U-FFIA eq. (9)
    (Cui et al., 2024). They argue this suits cross-model KD, where the logit scales differ."""
    if style == 'uffia':
        return F.kl_div(F.log_softmax(student_logits, -1), F.softmax(teacher_logits / T, -1), reduction='batchmean')
    return F.kl_div(F.log_softmax(student_logits / T, -1), F.softmax(teacher_logits / T, -1),
                    reduction='batchmean') * T * T


class DistillLoss(nn.Module):
    """Teacher to student distillation at three levels.

    1. **Logits**: temperature-scaled KL on the fused logits, plus each unimodal auxiliary head
       distilled from the teacher's matching head (audio to audio, video to video).
    2. **Embeddings**: cosine alignment of the pooled fused, audio and video features, through
       small hypercomplex projectors (student dim to teacher dim).
    3. **Relations** (optional): match the within-batch similarity structure of the fused
       embeddings (RKD-style). This needs no projector and is robust to dimension mismatch.
    """

    def __init__(self, student_dim: int, teacher_dim: int, n_divs: int = 4, T: float = 2.0, alpha: float = 0.7,
                 beta: float = 1.0, gamma: float = 0.5, unimodal_weight: float = 0.5, style: str = 'hinton'):
        # U-FFIA's own setting is style='uffia', T=2.5, with CE and KD weighted 0.5 / 0.5 (alpha=1.0)
        super().__init__()
        self.style = style
        self.T, self.alpha, self.beta, self.gamma, self.uw = T, alpha, beta, gamma, unimodal_weight
        self.proj = nn.ModuleDict({k: hlinear(student_dim, teacher_dim, n_divs) for k in ('feat', 'feat_a', 'feat_v')})

    @staticmethod
    def _relation(x):
        x = F.normalize(x, dim=-1)
        return x @ x.t()

    def forward(self, s: Dict[str, torch.Tensor], t: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        losses = {}
        kd = kd_kl(s['logits'], t['logits'], self.T, self.style)
        if 'logits_a' in s and 'logits_a' in t:
            kd = kd + self.uw * 0.5 * (kd_kl(s['logits_a'], t['logits_a'], self.T, self.style) +
                                       kd_kl(s['logits_v'], t['logits_v'], self.T, self.style))
        losses['kd'] = self.alpha * kd
        if self.beta > 0:
            feat = 0.0
            for k, p in self.proj.items():
                feat = feat + (1 - F.cosine_similarity(p(s[k]), t[k].detach(), dim=-1)).mean()
            losses['feat'] = self.beta * feat / len(self.proj)
        if self.gamma > 0 and s['feat'].shape[0] > 1:
            losses['rel'] = self.gamma * F.smooth_l1_loss(self._relation(s['feat']), self._relation(t['feat']).detach())
        return losses


# ----------------------------------------------------------------------------- HiAV-FFIA
def info_nce(a: torch.Tensor, v: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Symmetric InfoNCE between paired rows of a and v, both of shape (N, D)."""
    a, v = F.normalize(a, dim=-1), F.normalize(v, dim=-1)
    logits = a @ v.t() / tau
    target = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


class HierLoss(nn.Module):
    """Losses for the HiAV-FFIA hierarchy (avffia/hiav.py), added to AVLoss.

    * Step 3, audio-video alignment: InfoNCE between the audio and video tokens of the same clip
      and time, at the moment level (negatives are other moments and other clips), the segment
      level and the clip level. Samples with a dropped modality are excluded.
    * Step 4, cross-scale consistency (top-down): the mean segment prediction matches the clip
      prediction, and the mean moment prediction matches each segment's (teacher side detached),
      KL(p_clip || mean p_seg) + KL(p_seg || mean p_moment).
    * Weak supervision: only clip labels exist, so the level heads are trained multiple-instance
      style. The clip label supervises the clip head and the mean of the segment and moment logits.
    """

    def __init__(self, align: float = 0.1, consistency: float = 0.5, level_ce: float = 0.3, tau: float = 0.1,
                 label_smoothing: float = 0.1):
        super().__init__()
        self.align, self.consistency, self.level_ce, self.tau = align, consistency, level_ce, tau
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, out, target):
        h = out['hier']
        losses = {}
        mom, seg, clip = h['moment_logits'], h['segment_logits'], h['clip_logits']  # (B,M,K) (B,G,K) (B,K)
        if self.level_ce > 0:
            losses['level_ce'] = self.level_ce * (self.ce(clip, target) + self.ce(seg.mean(1), target)
                                                  + self.ce(mom.mean(1), target)) / 3
        if self.consistency > 0:
            B, G, K = seg.shape
            L = mom.shape[1] // G
            kl = lambda p_teacher_logits, q_logits: F.kl_div(F.log_softmax(q_logits, -1),
                                                             F.softmax(p_teacher_logits.detach(), -1),
                                                             reduction='batchmean')
            c1 = kl(clip, seg.mean(1))
            mom_per_seg = mom.view(B, G, L, K).mean(2)                         # (B, G, K)
            c2 = kl(seg.reshape(B * G, K), mom_per_seg.reshape(B * G, K))
            losses['consistency'] = self.consistency * (c1 + c2)
        if self.align > 0:
            keep = h.get('keep')
            sel = torch.ones(mom.shape[0], dtype=torch.bool, device=mom.device) if keep is None \
                else (keep[0] > 0) & (keep[1] > 0)
            if sel.sum() > 1:
                am, vm = h['a_moment'][sel], h['v_moment'][sel]
                al = info_nce(am.flatten(0, 1), vm.flatten(0, 1), self.tau)
                al = al + info_nce(h['a_segment'][sel].flatten(0, 1), h['v_segment'][sel].flatten(0, 1), self.tau)
                al = al + info_nce(h['a_clip'][sel], h['v_clip'][sel], self.tau)
                losses['align'] = self.align * al / 3
        return losses
