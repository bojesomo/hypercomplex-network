"""HiAV-FFIA step 5: session-level context for clip classification.

Stage 2, on cached clip embeddings (scripts/extract_clip_embeddings.py): each clip's embedding
attends to the embeddings of K *other* clips from the same feeding session (inputs only, never
labels) through a zero-initialised, gated hypercomplex cross-attention, then is classified. The
same head with K = 0 is the matched no-context baseline.

Leakage rules, enforced by ``check_sessions`` / ``build_context``:
  * the session id comes from the folders *above* the class folder; a session id containing a class
    folder name is rejected (clips in one class folder share a label, and that would leak it);
  * context comes only from the same split and the same session, and never includes the clip itself;
  * file order inside a session is not reliable, so context is an **unordered set** (session-level
    conditioning: lighting, noise floor, tank state) unless an explicit ``order`` is provided;
  * the context is transductive (it uses other unlabelled clips of the same session at test time),
    so evaluate on the **session-disjoint** split and report it as such. On clip-level random splits a
    test clip's neighbours are in the training set; a warning is raised.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .hyper import HyperAttention, HyperMlp, hlinear

CLASS_FOLDERS = ('none', 'weak', 'medium', 'strong')


def check_sessions(sessions: Sequence[str], splits: Sequence[str]) -> Dict[str, object]:
    for s in set(sessions):
        parts = [p.lower() for p in str(s).replace('\\', '/').split('/')]
        if any(p in CLASS_FOLDERS for p in parts):
            raise ValueError(f'session id {s!r} contains a class folder name: context would leak the label. '
                             'Build the manifest so that sessions are the folders above the class folder.')
    per = defaultdict(set)
    for s, sp in zip(sessions, splits):
        per[s].add(sp)
    shared = sum(len(v) > 1 for v in per.values())
    return {'sessions': len(per), 'sessions_in_several_splits': shared, 'session_disjoint': shared == 0}


def build_index(sessions: Sequence[str], splits: Sequence[str], order: Optional[Sequence[float]] = None):
    """(split, session) -> list of clip indices (sorted by `order` when it is given)."""
    idx = defaultdict(list)
    for i, (s, sp) in enumerate(zip(sessions, splits)):
        idx[(sp, s)].append(i)
    if order is not None:
        for k in idx:
            idx[k].sort(key=lambda i: order[i])
    return idx


def build_context(i: int, sessions, splits, index, K: int, rng: Optional[random.Random] = None,
                  ordered: bool = False, order=None) -> List[int]:
    """K context indices for clip i from the same split and session, never i itself.
    Training (rng given): random sample with replacement if the session is small. Evaluation: deterministic.
    Ordered mode: the K clips *preceding* i (causal, as in streaming deployment)."""
    pool = index[(splits[i], sessions[i])]
    if ordered and order is not None:
        pos = pool.index(i)
        cand = pool[max(0, pos - K):pos]
    else:
        cand = [j for j in pool if j != i]
        if rng is not None:
            cand = rng.sample(cand, K) if len(cand) >= K else ([rng.choice(cand) for _ in range(K)] if cand else [])
        else:
            cand = cand[:K]
    assert i not in cand and all(splits[j] == splits[i] and sessions[j] == sessions[i] for j in cand)
    return cand


class SessionContextHead(nn.Module):
    def __init__(self, d_in: int, dim: int = 256, num_heads: int = 4, n_divs: int = 4, num_classes: int = 4,
                 dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), hlinear(d_in, dim, n_divs), nn.LayerNorm(dim))
        self.attn = HyperAttention(dim, num_heads, n_divs)
        self.norm_q, self.norm_c = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.zeros(1))  # zero-init: starts as the no-context head
        self.mlp = HyperMlp(dim, 2 * dim, n_divs, dropout)
        self.norm = nn.LayerNorm(dim)
        self.cls = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, z: torch.Tensor, ctx: Optional[torch.Tensor] = None):
        """z: (B, d_in); ctx: (B, K, d_in) or None."""
        q = self.inp(z)[:, None]                                               # (B, 1, D)
        if ctx is not None and ctx.shape[1] > 0:
            c = self.inp(ctx)
            q = q + torch.tanh(self.gate) * self.attn(self.norm_q(q), self.norm_c(c))
        q = q + self.mlp(self.norm(q))
        return self.cls(q[:, 0])
