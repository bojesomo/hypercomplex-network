"""Audio and video backbones with one shared multi-stage interface.

Every backbone returns a list of token tensors, one per stage, ordered from early (shallow)
to deep: ``[(B, N_0, C_0), ..., (B, N_{S-1}, C_{S-1})]``. ``stage_dims`` gives ``C_s``.
This is what lets the fusion network attach at any depth.

There are two families:

* **Hypercomplex students** (``HyperAudioNet``, ``HyperVideoNet``) are light, trained from
  scratch or by distillation. They are *stage-wise* (``stagewise = True``): the AV model runs
  them one stage at a time and can feed fused cross-modal information back into each stream,
  which gives true early fusion.
* **Pretrained wrappers** (timm, torchvision, Hugging Face) are used as feature extractors,
  frozen or partly fine-tuned. They expose their intermediate stages, and the hypercomplex
  fusion network runs beside them as a side network.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frontends import (IMAGENET_MEAN, IMAGENET_STD, KINETICS_MEAN, KINETICS_STD, KaldiFbank, LogMel,
                        VideoNormalize)
from .hyper import HyperInvertedResidual, hconv


class Backbone(nn.Module):
    stage_dims: List[int]
    stagewise: bool = False
    # Layout of a stage feature map after the batch and channel dims, for stage-wise backbones:
    # 'tf' (time, freq), 'ft' (freq, time), 'thw' (time, height, width). Used by the CNN mixer.
    map_layout: Optional[str] = None

    def __init__(self, freeze: bool = False, unfreeze: Sequence[str] = (), bn_eval: bool = False):
        super().__init__()
        self.freeze = freeze
        self.unfreeze = tuple(unfreeze)
        self.bn_eval = bn_eval  # keep pretrained BatchNorm statistics fixed (small video batches)

    @staticmethod
    def modulate(h, gate):
        """Channel-wise cross-modal modulation ``h * (1 + gate)``, with ``gate`` of shape ``(B, C)``."""
        return h * (1 + gate.view(*gate.shape, *([1] * (h.dim() - 2))))

    # -- freezing ---------------------------------------------------------------------
    def _apply_freeze(self, module: nn.Module):
        if not self.freeze:
            return
        for name, p in module.named_parameters():
            p.requires_grad = any(u in name for u in self.unfreeze)

    @property
    def fully_frozen(self) -> bool:
        return self.freeze and not self.unfreeze

    def train(self, mode: bool = True):
        super().train(mode)
        if self.bn_eval:
            for m in self.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        if self.fully_frozen:
            # Keep the BN statistics and dropout of a frozen extractor fixed, but let the
            # front-end apply SpecAugment when training.
            for m in self.modules():
                if m is not self:
                    m.training = isinstance(m, (LogMel, KaldiFbank)) and mode
        return self

    def forward(self, x) -> List[torch.Tensor]:
        if self.fully_frozen:
            with torch.no_grad():
                return [t.detach() for t in self.forward_stages(x)]
        return self.forward_stages(x)

    def forward_stages(self, x) -> List[torch.Tensor]:  # pragma: no cover - abstract
        raise NotImplementedError


def _grid_pool_tokens(fmap: torch.Tensor, grid: Optional[int]) -> torch.Tensor:
    """``(B, C, *spatial)`` to ``(B, N, C)``, average-pooling the trailing two dims to ``grid x grid``."""
    if grid is not None:
        if fmap.dim() == 4:
            fmap = F.adaptive_avg_pool2d(fmap, (min(grid, fmap.shape[-2]), min(grid, fmap.shape[-1])))
        elif fmap.dim() == 5:
            fmap = F.adaptive_avg_pool3d(fmap, (fmap.shape[2], min(grid, fmap.shape[-2]), min(grid, fmap.shape[-1])))
    return fmap.flatten(2).transpose(1, 2)


# ======================================================================================
# Hypercomplex student backbones (stage-wise)
# ======================================================================================
class _StagewiseNet(Backbone):
    stagewise = True

    def prepare(self, x):
        raise NotImplementedError

    def run_stage(self, i: int, h):
        return self.stages[i](h)

    def tokens(self, i: int, h) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def modulate(h, gate):
        """Channel-wise cross-modal modulation ``h * (1 + gate)``, with ``gate`` of shape ``(B, C)``."""
        return h * (1 + gate.view(*gate.shape, *([1] * (h.dim() - 2))))

    def forward_stages(self, x):
        h = self.prepare(x)
        out = []
        for i in range(len(self.stages)):
            h = self.run_stage(i, h)
            out.append(self.tokens(i, h))
        return out


class HyperAudioNet(_StagewiseNet):
    """Hypercomplex inverted-residual CNN on log-mel spectrograms.

    Input: waveform ``(B, L)``. Stage tokens are frequency-pooled time frames ``(B, T_s, C_s)``.
    """

    def __init__(self, dims=(48, 96, 160, 256), depths=(2, 2, 3, 2), strides=(2, 2, 2, 1), stem=32,
                 expand=4, n_divs=4, drop_path=0.05, frontend: Optional[dict] = None, **kw):
        super().__init__(**kw)
        self.frontend = LogMel(**(frontend or {}))
        self.stem = nn.Sequential(nn.Conv2d(1, stem, 3, 2, 1, bias=False), nn.BatchNorm2d(stem), nn.SiLU())
        dpr = torch.linspace(0, drop_path, sum(depths)).tolist()
        stages, cin, k = [], stem, 0
        for d, s, c in zip(depths, strides, dims):
            blocks = []
            for j in range(d):
                blocks.append(HyperInvertedResidual(cin, c, s if j == 0 else 1, expand, 3, 2, n_divs, drop_path=dpr[k]))
                cin, k = c, k + 1
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)
        self.stage_dims = list(dims)
        self._apply_freeze(self)

    def prepare(self, wav):
        return self.stem(self.frontend(wav))

    def tokens(self, i, h):  # h: (B, C, T, F) -> mean over frequency (and keep max for transients)
        return (h.mean(-1) + h.amax(-1)).transpose(1, 2)


class HyperVideoNet(_StagewiseNet):
    """Hypercomplex 3D inverted-residual CNN (X3D/MoViNet-like budget).

    Input: video ``(B, 3, T, H, W)`` in ``[0, 1]``. Stage tokens are ``T_s x g x g`` pooled cells.
    """

    def __init__(self, dims=(48, 96, 160, 256), depths=(1, 2, 3, 2),
                 strides=((1, 2, 2), (2, 2, 2), (2, 2, 2), (1, 2, 2)), stem=32, expand=4, n_divs=4,
                 drop_path=0.05, grid=2, size=None, **kw):
        super().__init__(**kw)
        self.norm = VideoNormalize(IMAGENET_MEAN, IMAGENET_STD, size=tuple(size) if size else None)
        self.stem = nn.Sequential(nn.Conv3d(3, stem, (3, 3, 3), (1, 2, 2), (1, 1, 1), bias=False),
                                  nn.BatchNorm3d(stem), nn.SiLU())
        dpr = torch.linspace(0, drop_path, sum(depths)).tolist()
        stages, cin, k = [], stem, 0
        for d, s, c in zip(depths, strides, dims):
            blocks = []
            for j in range(d):
                blocks.append(HyperInvertedResidual(cin, c, tuple(s) if j == 0 else 1, expand, 3, 3, n_divs,
                                                    drop_path=dpr[k]))
                cin, k = c, k + 1
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)
        self.stage_dims = list(dims)
        self.grid = grid
        self._apply_freeze(self)

    def prepare(self, video):
        return self.stem(self.norm(video))

    def tokens(self, i, h):
        return _grid_pool_tokens(h, self.grid)


# ======================================================================================
# Pretrained audio backbones
# ======================================================================================
def timm_stage_segments(model: nn.Module, indices: Sequence[int]):
    """Split a timm model into consecutive module segments ending at its feature stages.

    ``indices`` index ``model.feature_info`` (timm's ``out_indices``). Returns (segments, channels):
    each segment is a list of module names; running them in order on the input reproduces each
    stage output. This holds for sequential architectures (MobileNetV3/V4, EfficientViT, RepViT,
    StarNet, FastViT, EdgeNeXt, GhostNetV3, ConvNeXt-V2, MobileOne, EfficientNet, ...).
    ``check_timm_segments`` verifies it against ``forward_intermediates``.
    """
    fi = model.feature_info
    targets = [fi[i]['module'] for i in indices]
    flat = []

    def expand(prefix, mod):
        for name, child in mod.named_children():
            full = prefix + name
            if full in targets:
                flat.append((full, True))
            elif any(t.startswith(full + '.') for t in targets):
                expand(full + '.', child)
            else:
                flat.append((full, False))

    expand('', model)
    segs, cur = [], []
    for name, is_t in flat:
        cur.append(name)
        if is_t:
            segs.append(cur)
            cur = []
            if len(segs) == len(targets):
                break
    return segs, [fi[i]['num_chs'] for i in indices]


@torch.no_grad()
def check_timm_segments(model, segs, indices, x):
    """Raise if running the segments does not reproduce timm's own intermediate features."""
    if not hasattr(model, 'forward_intermediates'):
        return
    was = model.training
    model.eval()
    h, outs = x, []
    for sg in segs:
        for n in sg:
            h = model.get_submodule(n)(h)
        outs.append(h)
    ref = model.forward_intermediates(x, indices=list(indices), intermediates_only=True)
    model.train(was)
    for a, b in zip(outs, ref):
        if a.shape != b.shape or not torch.allclose(a, b, atol=1e-3, rtol=1e-3):
            raise ValueError('this timm model is not sequential between stages; stage-wise execution is not supported')


class _TimmStagewise:
    """Mixin: run ``self.net`` segment by segment (self.segs from timm_stage_segments)."""

    def _run_segment(self, i, x):
        for n in self.segs[i]:
            x = self.net.get_submodule(n)(x)
        return x


class TimmAudioBackbone(_TimmStagewise, Backbone):
    """Any sequential timm CNN on a 1-channel log-mel image (ImageNet weights, first conv adapted by
    timm), run stage by stage. Examples: ``efficientnet_b0``, ``mobilenetv3_large_100``,
    ``mobilenetv4_conv_small``, ``efficientvit_b1``, ``repvit_m0_9``. Maps are (B, C, T, F)."""

    stagewise = True
    map_layout = 'tf'

    def __init__(self, model_name='efficientnet_b0', pretrained=True, out_indices=(1, 2, 3, 4),
                 frontend: Optional[dict] = None, **kw):
        super().__init__(**kw)
        import timm
        fe = {'n_mels': 128, **(frontend or {})}
        fe.setdefault('normalize', 'instance' if self.freeze else 'bn')
        self.frontend = LogMel(**fe)
        self.net = timm.create_model(model_name, pretrained=pretrained, in_chans=1, num_classes=0)
        self.segs, self.stage_dims = timm_stage_segments(self.net, out_indices)
        check_timm_segments(self.net, self.segs, out_indices, torch.randn(1, 1, 128, 128))
        self._apply_freeze(self.net)

    def prepare(self, wav):
        return self.frontend(wav)                                              # (B, 1, T, F)

    def run_stage(self, i, h):
        return self._run_segment(i, h)

    def tokens(self, i, h):
        return (h.mean(-1) + h.amax(-1)).transpose(1, 2)

    def forward_stages(self, wav):
        h, out = self.prepare(wav), []
        for i in range(len(self.segs)):
            h = self.run_stage(i, h)
            out.append(self.tokens(i, h))
        return out


class SliceVideoBackbone(_TimmStagewise, Backbone):
    """Lightweight video encoder: a 3-D conv stem reduces time, each resulting slice goes through a
    pretrained lightweight 2-D image encoder (timm, run stage by stage), and after every stage a
    small temporal block connects the slices.

    * stem: Conv3d(3, 3, (k_t, 1, 1), stride (t_stride, 1, 1)), initialised as a temporal
      average, so the pretrained image encoder initially sees averaged neighbouring frames;
    * temporal block per stage: depth-wise temporal conv (3, 1, 1) -> GELU -> hypercomplex
      1x1x1 conv, residual, zero-initialised (starts as the plain image encoder);
    * maps are (B, C, T', H, W), so the cross-modal mixers / connectors plug in at every stage.

    Good encoders: ``efficientvit_b0`` (0.68 M, 0.09 GMACs/frame at 224), ``mobilenetv4_conv_small``
    (1.3 M, 0.18), ``edgenext_xx_small``, ``starnet_s1``, ``efficientvit_b1``, ``fastvit_t8``, ``repvit_m0_9``.
    """

    stagewise = True
    map_layout = 'thw'

    def __init__(self, model_name='mobilenetv4_conv_small', pretrained=True, out_indices=None, t_stride=2,
                 t_kernel=3, temporal_block=True, n_divs=4, grid=2, size=None, **kw):
        super().__init__(**kw)
        import timm
        self.net = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        n_fi = len(self.net.feature_info)
        out_indices = tuple(out_indices) if out_indices is not None else tuple(range(n_fi - 4, n_fi))
        self.segs, self.stage_dims = timm_stage_segments(self.net, out_indices)
        check_timm_segments(self.net, self.segs, out_indices, torch.randn(1, 3, 128, 128))
        cfg = getattr(self.net, 'pretrained_cfg', {}) or {}
        self.norm = VideoNormalize(cfg.get('mean', IMAGENET_MEAN), cfg.get('std', IMAGENET_STD),
                                   size=tuple(size) if size else None)
        self.stem = nn.Conv3d(3, 3, (t_kernel, 1, 1), (t_stride, 1, 1), (t_kernel // 2, 0, 0), bias=False)
        with torch.no_grad():
            self.stem.weight.zero_()
            for c in range(3):
                self.stem.weight[c, c, :, 0, 0] = 1.0 / t_kernel
        self.temporal = nn.ModuleList([
            nn.Sequential(nn.Conv3d(c, c, (3, 1, 1), padding=(1, 0, 0), groups=c, bias=False), nn.GELU(),
                          hconv(c, c, 1, 3, n_divs)) if temporal_block else nn.Identity()
            for c in self.stage_dims])
        if temporal_block:
            for t in self.temporal:
                nn.init.zeros_(t[-1].weight)
                nn.init.zeros_(t[-1].bias)
        self.grid = grid
        self._apply_freeze(self.net)

    def prepare(self, video):
        return self.stem(self.norm(video))                                     # (B, 3, T', H, W)

    def run_stage(self, i, h):
        B, C, T, H, W = h.shape
        x = self._run_segment(i, h.transpose(1, 2).reshape(B * T, C, H, W))
        x = x.view(B, T, *x.shape[1:]).transpose(1, 2)                         # (B, C', T, H', W')
        if not isinstance(self.temporal[i], nn.Identity):
            x = x + self.temporal[i](x)
        return x

    def tokens(self, i, h):
        return _grid_pool_tokens(h, self.grid)

    def forward_stages(self, video):
        h, out = self.prepare(video), []
        for i in range(len(self.segs)):
            h = self.run_stage(i, h)
            out.append(self.tokens(i, h))
        return out


class _PannsConvBlock5(nn.Module):
    """PANNs ConvBlock5x5 (CNN6): one 5x5 conv + BN + ReLU, then pooling."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 5, 1, 2, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)

    def forward(self, x, pool=(2, 2)):
        return F.avg_pool2d(F.relu_(self.bn1(self.conv1(x))), pool)


class _PannsConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

    def forward(self, x, pool=(2, 2)):
        x = F.relu_(self.bn2(self.conv2(F.relu_(self.bn1(self.conv1(x))))))
        return F.avg_pool2d(x, pool)


class PannsBackbone(Backbone):
    """PANNs CNN10 / CNN14 (Kong et al., TASLP 2020). AudioSet-pretrained CNN10 is the strongest
    audio model on AV-FFIA in the U-FFIA benchmark (Pre-CNN10: 0.859 accuracy) and is the
    U-FFIA audio teacher.

    The layer names follow the official ``audioset_tagging_cnn`` code, so the released
    checkpoints (``Cnn10_mAP=0.380.pth``, ``Cnn14_mAP=0.431.pth`` from Zenodo 3987831) load
    directly through ``checkpoint=``. Their own STFT and mel extractors are skipped: our
    ``LogMel`` front-end must use 64 mel bins (``bn0`` is 64-wide). Stage tokens are the
    outputs of the last four conv blocks.
    """

    _WIDTHS = {'cnn6': (64, 128, 256, 512), 'cnn10': (64, 128, 256, 512), 'cnn14': (64, 128, 256, 512, 1024, 2048)}

    def __init__(self, model_name='cnn10', checkpoint: Optional[str] = None, frontend: Optional[dict] = None,
                 dropout=0.2, pretrained: bool = True, **kw):  # pretrained weights come from `checkpoint`
        super().__init__(**kw)
        fe = {'sample_rate': 64000, 'n_fft': 2048, 'hop': 512, 'n_mels': 64, 'fmin': 50.0, **(frontend or {})}
        fe['normalize'] = None  # PANNs normalises with its own bn0
        assert fe['n_mels'] == 64, 'PANNs bn0 expects 64 mel bins'
        self.frontend = LogMel(**fe)
        self.bn0 = nn.BatchNorm2d(64)
        widths = self._WIDTHS[model_name]
        cin = 1
        for i, w in enumerate(widths):
            blk = _PannsConvBlock5 if model_name == 'cnn6' else _PannsConvBlock
            setattr(self, f'conv_block{i + 1}', blk(cin, w))
            cin = w
        self.n_blocks, self.dropout = len(widths), dropout
        self.stage_dims = list(widths[-4:])
        if checkpoint:
            sd = torch.load(checkpoint, map_location='cpu')
            sd = sd.get('model', sd)
            own = self.state_dict()
            sd = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
            missing = [k for k in own if k not in sd and not k.startswith('frontend.')]
            self.load_state_dict(sd, strict=False)
            if missing:
                print(f'PannsBackbone: {len(missing)} tensors not in checkpoint, e.g. {missing[:3]}')
        self._apply_freeze(self)

    def forward_stages(self, wav):
        x = self.frontend(wav)  # (B, 1, T, 64)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        out = []
        for i in range(self.n_blocks):
            last = i == self.n_blocks - 1
            x = getattr(self, f'conv_block{i + 1}')(x, (1, 1) if (last and self.n_blocks == 6) else (2, 2))
            x = F.dropout(x, self.dropout, self.training)
            if i >= self.n_blocks - 4:
                out.append((x.mean(-1) + x.amax(-1)).transpose(1, 2))
        return out


def load_weights(src: str):
    """State dict from a local path or an http(s) URL (cached in ``~/.cache/torch/hub``)."""
    if src.startswith(('http://', 'https://')):
        sd = torch.hub.load_state_dict_from_url(src, map_location='cpu')
    else:
        sd = torch.load(src, map_location='cpu', weights_only=True)
    return sd.get('model', sd) if isinstance(sd, dict) else sd


EFFICIENTAT_URL = 'https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/'
EFFICIENTAT_CKPT = {'mn04_as': 'mn04_as_mAP_432.pt', 'mn05_as': 'mn05_as_mAP_443.pt',
                    'mn10_as': 'mn10_as_mAP_471.pt', 'mn20_as': 'mn20_as_mAP_478.pt',
                    'mn30_as': 'mn30_as_mAP_482.pt', 'mn40_as': 'mn40_as_mAP_484.pt'}


class EfficientATBackbone(Backbone):
    """EfficientAT MobileNetV3 (Schmid, Koutini, Widmer, ICASSP 2023): AudioSet CNNs distilled from
    a transformer ensemble (mn10_as: 4.88M params, 47.1 mAP). It is the audio teacher of HMKD
    (Information Processing in Agriculture 2026), 97.47% on AV-FFIA.

    Uses EfficientAT's own pre-processing: 32 kHz, 128 mel bins, 25 ms window, 10 ms hop, and its
    fixed normalisation. Input is resampled from ``in_sample_rate``. Stage tokens come from the
    ends of the four resolution stages (C1-C3 and the final 1x1 conv), pooled over frequency.
    ``checkpoint``: a path, a URL, or None (default: the official release URL for ``model_name``).
    """

    # indices in net.features: 0 = stem, 1..15 = blocks, 16 = last conv. Stage ends: after
    # blocks 2 (C1), 5 (C2), 11 (C3) and the last conv (C4 + 1x1).
    _STAGE_ENDS = (3, 6, 12, 16)
    stagewise = True
    map_layout = 'ft'  # maps are (B, C, F, T)

    def __init__(self, model_name='mn10_as', checkpoint: Optional[str] = None, pretrained: bool = True,
                 in_sample_rate=64000, freqm=24, timem=40, bilateral: Optional[dict] = None, **kw):
        super().__init__(**kw)
        import torchaudio
        from .third_party.efficientat.model import get_model
        from .third_party.efficientat.preprocess import AugmentMelSTFT
        width = int(model_name[2:4]) / 10
        self.resample = torchaudio.transforms.Resample(in_sample_rate, 32000) if in_sample_rate != 32000 else nn.Identity()
        self.mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320, n_fft=1024,
                                  freqm=freqm, timem=timem, fmin=0.0, fmax=None,
                                  fmin_aug_range=10, fmax_aug_range=2000)
        self.net = get_model(num_classes=527, pretrained_name=None, width_mult=width, head_type='mlp',
                             se_dims='c', input_dim_f=128, input_dim_t=200)
        if pretrained:
            src = checkpoint or EFFICIENTAT_URL + EFFICIENTAT_CKPT[model_name]
            missing, unexpected = self.net.load_state_dict(load_weights(src), strict=False)
            if missing:
                print(f'EfficientATBackbone: {len(missing)} missing keys, e.g. {missing[:3]}')
        self.net.classifier = nn.Identity()
        self.bilateral = bilateral  # HMKD-style log-mel denoising on EfficientAT's normalised log-mel (sigma_r ~ 0.3)
        with torch.no_grad():
            self.net.eval()
            self.stage_dims = [f.shape[1] for f in self._run(torch.zeros(1, 1, 128, 200))]
        self.net.train()
        self._apply_freeze(self.net)

    def _run(self, x):
        out = []
        for i, layer in enumerate(self.net.features):
            x = layer(x)
            if i in self._STAGE_ENDS:
                out.append(x)
        return out

    def forward_stages(self, wav):
        return [self.tokens(i, f) for i, f in enumerate(self._run(self.prepare(wav)))]

    # -- stage-wise interface (used by HyperAVNet feedback and AV-MixNet) -------------
    def prepare(self, wav):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            m = self.mel(self.resample(wav.float()))
            if self.bilateral:
                from .frontends import bilateral_filter
                m = bilateral_filter(m, **self.bilateral)
            return m.unsqueeze(1)  # (B, 1, 128, T)

    def run_stage(self, i, h):
        start = 0 if i == 0 else self._STAGE_ENDS[i - 1] + 1
        for layer in self.net.features[start:self._STAGE_ENDS[i] + 1]:
            h = layer(h)
        return h

    def tokens(self, i, h):  # (B, C, F, T) -> (B, T, C), pooled over frequency
        return (h.mean(2) + h.amax(2)).transpose(1, 2)


class MoViNetBackbone(Backbone):
    """MoViNet (Kondratyuk et al., CVPR 2021), the non-causal "Base" model with Kinetics-600
    weights from the MoViNet-pytorch port. A0 is the video teacher of HMKD (97.47% on AV-FFIA):
    3.1M params at 172x172 in the original paper. Input is [0, 1] RGB (no mean/std), resized to
    ``size`` (default 172). Stage tokens come from the last four block groups.
    ``checkpoint``: a path, a URL, or None (default: the port's ``model{A0..}_statedict_v3`` on raw GitHub).
    """

    def __init__(self, model_name='A0', checkpoint: Optional[str] = None, pretrained: bool = True, grid=2,
                 size=(172, 172), **kw):
        super().__init__(**kw)
        from .third_party.movinets.config import _C
        from .third_party.movinets.models import MoViNet
        cfg = getattr(_C.MODEL, f'MoViNet{model_name}')
        # the architecture used by the pretrained weights: 3D convs, TF-like padding, 600 classes
        self.net = MoViNet(cfg, causal=False, pretrained=False, num_classes=600, conv_type='3d', tf_like=True)
        if pretrained:
            url = f'https://raw.githubusercontent.com/Atze00/MoViNet-pytorch/main/weights/model{model_name}_statedict_v3'
            self.net.load_state_dict(load_weights(checkpoint or url))
        self.net.classifier = nn.Identity()
        self.net.conv7 = nn.Identity()  # not used by the stage taps (would get no gradients)
        self.norm = VideoNormalize((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), size=tuple(size) if size else None)
        self.grid = grid
        names = [n for n, _ in self.net.blocks.named_children()]
        groups = sorted({n.split('_')[0] for n in names}, key=lambda g: int(g[1:]))
        self.group_ends = [max((n for n in names if n.startswith(g + '_')), key=lambda n: int(n.split('_l')[1]))
                           for g in groups[-4:]]
        with torch.no_grad():
            self.net.eval()
            self.stage_dims = [f.shape[1] for f in self._run(torch.zeros(1, 3, 8, 64, 64))]
        self.net.train()
        self._apply_freeze(self.net)

    def _run(self, x):
        x = self.net.conv1(x)
        out = []
        for name, blk in self.net.blocks.named_children():
            x = blk(x)
            if name in self.group_ends:
                out.append(x)
        return out

    def forward_stages(self, video):
        return [_grid_pool_tokens(f, self.grid) for f in self._run(self.norm(video))]


class ASTBackbone(Backbone):
    """Audio Spectrogram Transformer (Hugging Face ``transformers``), AudioSet-pretrained.

    Caution: in the U-FFIA benchmark, a fine-tuned AST reached only 0.736 on AV-FFIA (vs 0.859
    for PANNs CNN10), so AST is not recommended as the main audio teacher on this dataset.

    Position embeddings are interpolated to the AV-FFIA clip length (2 s gives 200 fbank
    frames) rather than padding every clip to 10 s, which cuts the cost about 5x.
    """

    def __init__(self, model_name='MIT/ast-finetuned-audioset-10-10-0.4593', layers=(3, 6, 9, 12),
                 in_sample_rate=64000, clip_seconds=2.0, pretrained=True, **kw):
        super().__init__(**kw)
        from transformers import ASTConfig, ASTModel
        self.frontend = KaldiFbank(in_sample_rate=in_sample_rate)
        self.net = ASTModel.from_pretrained(model_name) if pretrained else ASTModel(ASTConfig())
        n_frames = int(round(clip_seconds * 100))
        self._resize_pos_embed(n_frames)
        self.layers = list(layers)
        self.stage_dims = [self.net.config.hidden_size] * len(self.layers)
        self._apply_freeze(self.net)

    @torch.no_grad()
    def _resize_pos_embed(self, n_frames):
        cfg, emb = self.net.config, self.net.embeddings
        f_old, t_old = emb.get_shape(cfg)
        cfg.max_length = n_frames
        f_new, t_new = emb.get_shape(cfg)
        pos = emb.position_embeddings  # (1, 2 + f*t, D)
        cls, grid = pos[:, :2], pos[:, 2:]
        D = grid.shape[-1]
        grid = grid.reshape(1, f_old, t_old, D).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(f_new, t_new), mode='bilinear', align_corners=False)
        grid = grid.permute(0, 2, 3, 1).reshape(1, f_new * t_new, D)
        emb.position_embeddings = nn.Parameter(torch.cat([cls, grid], 1))
        self.n_frames = n_frames

    def forward_stages(self, wav):
        x = self.frontend(wav)
        T = x.shape[1]
        x = F.pad(x, (0, 0, 0, self.n_frames - T)) if T < self.n_frames else x[:, :self.n_frames]
        hs = self.net(input_values=x, output_hidden_states=True).hidden_states
        return [hs[i][:, 2:] for i in self.layers]  # drop CLS/distillation tokens


# ======================================================================================
# Pretrained video backbones
# ======================================================================================
class TimmFrameBackbone(Backbone):
    """An ImageNet 2D timm backbone applied per frame, plus a trainable *hypercomplex
    temporal adapter* per stage (depth-wise temporal conv and a hypercomplex 1x1x1 conv).

    Good efficient choices: ``mobilenetv4_conv_medium``, ``efficientvit_b1``,
    ``convnext_tiny``, ``efficientnet_b0``.
    """

    def __init__(self, model_name='mobilenetv4_conv_medium', pretrained=True, out_indices=(1, 2, 3, 4),
                 grid=2, size=None, n_divs=4, temporal_adapter=True, **kw):
        super().__init__(**kw)
        import timm
        self.net = timm.create_model(model_name, pretrained=pretrained, features_only=True,
                                     out_indices=tuple(out_indices))
        cfg = self.net.pretrained_cfg if hasattr(self.net, 'pretrained_cfg') else {}
        self.norm = VideoNormalize(cfg.get('mean', IMAGENET_MEAN), cfg.get('std', IMAGENET_STD),
                                   size=tuple(size) if size else None)
        self.stage_dims = list(self.net.feature_info.channels())
        self.grid = grid
        self.adapters = nn.ModuleList([
            nn.Sequential(nn.Conv3d(c, c, (3, 1, 1), padding=(1, 0, 0), groups=c, bias=False),
                          nn.GELU(), hconv(c, c, 1, 3, n_divs)) if temporal_adapter else nn.Identity()
            for c in self.stage_dims])
        for a in self.adapters:
            if temporal_adapter:
                nn.init.zeros_(a[-1].weight)
                nn.init.zeros_(a[-1].bias)
        self._apply_freeze(self.net)

    def forward(self, x):  # the adapters stay trainable even when the 2D net is frozen
        return self.forward_stages(x)

    def forward_stages(self, video):
        video = self.norm(video)
        B, C, T, H, W = video.shape
        frames = video.transpose(1, 2).reshape(B * T, C, H, W)
        if self.fully_frozen:
            with torch.no_grad():
                feats = self.net(frames)
        else:
            feats = self.net(frames)
        out = []
        for f, ad in zip(feats, self.adapters):
            g = self.grid or f.shape[-1]
            f = F.adaptive_avg_pool2d(f, (min(g, f.shape[-2]), min(g, f.shape[-1])))
            f = f.view(B, T, *f.shape[1:]).transpose(1, 2)  # (B, C, T, g, g)
            f = f + ad(f)
            out.append(f.flatten(2).transpose(1, 2))
        return out


class TorchvisionVideoBackbone(Backbone):
    """Kinetics-400 pretrained 3D CNNs from torchvision: ``r2plus1d_18``, ``r3d_18``, ``mc3_18``, ``s3d``.

    Pretrained S3D is the best video model (0.898) and the video distillation teacher in U-FFIA.
    """

    # stage taps: residual layers for the ResNet-style models, indices into ``features`` for S3D
    _STAGES = {
        'r2plus1d_18': ['layer1', 'layer2', 'layer3', 'layer4'],
        'r3d_18': ['layer1', 'layer2', 'layer3', 'layer4'],
        'mc3_18': ['layer1', 'layer2', 'layer3', 'layer4'],
        's3d': [3, 6, 12, 15],
    }

    def __init__(self, model_name='r2plus1d_18', pretrained=True, grid=2, size=None, **kw):
        super().__init__(**kw)
        import torchvision.models.video as tvv
        self.net = getattr(tvv, model_name)(weights='DEFAULT' if pretrained else None)
        self.norm = VideoNormalize(KINETICS_MEAN, KINETICS_STD, size=tuple(size) if size else None)
        self.stage_names = self._STAGES[model_name]
        self.grid = grid
        # Stage outputs are collected explicitly in _run (no forward hooks): hooks are closures
        # over the original module, so a deepcopy (e.g. the EMA model) would read stale features.
        with torch.no_grad():
            self.net.eval()
            self.stage_dims = [f.shape[1] for f in self._run(torch.zeros(1, 3, 16, 112, 112))]
        self.net.train()
        self._apply_freeze(self.net)

    def _run(self, x):
        """Run the trunk only (no pooling or classifier) and return the four stage outputs."""
        n, out = self.net, []
        if hasattr(n, 'layer4'):
            x = n.stem(x)
            for name in self.stage_names:
                x = getattr(n, name)(x)
                out.append(x)
        else:
            taps = set(self.stage_names)
            for i, layer in enumerate(n.features):
                x = layer(x)
                if i in taps:
                    out.append(x)
                if i >= max(taps):
                    break
        return out

    def forward_stages(self, video):
        return [_grid_pool_tokens(f, self.grid) for f in self._run(self.norm(video))]


class PyTorchVideoBackbone(Backbone):
    """Kinetics-400 single-pathway models from ``pytorchvideo`` (``pip install pytorchvideo``):
    ``x3d_xs``, ``x3d_s``, ``x3d_m``, ``x3d_l``, ``slow_r50``, ``r2plus1d_r50``, ``csn_r101``.

    X3D is the strongest of the classic 3D CNNs on animal-behaviour video (Animal Kingdom:
    X3D 25.25 mAP vs SlowFast 20.46 vs I3D 16.48) at a fraction of S3D's cost, which makes it a
    natural teacher-ablation candidate. Stage tokens come from the four residual stages
    (``blocks[1..4]``).
    """

    def __init__(self, model_name='x3d_m', pretrained=True, grid=2, size=None, **kw):
        super().__init__(**kw)
        import pytorchvideo.models.hub as pvh
        self.net = getattr(pvh, model_name)(pretrained=pretrained)
        self.net.blocks = self.net.blocks[:-1]  # drop the classification head
        self.norm = VideoNormalize((0.45, 0.45, 0.45), (0.225, 0.225, 0.225), size=tuple(size) if size else None)
        self.grid = grid
        with torch.no_grad():
            self.net.eval()
            t = self._run(torch.zeros(1, 3, 16, 112, 112))
            self.stage_dims = [x.shape[1] for x in t]
        self.net.train()
        self._apply_freeze(self.net)

    def _run(self, x):
        x = self.net.blocks[0](x)
        out = []
        for b in self.net.blocks[1:5]:
            x = b(x)
            out.append(x)
        return out

    def forward_stages(self, video):
        return [_grid_pool_tokens(f, self.grid) for f in self._run(self.norm(video))]

    # -- stage-wise interface ------------------------------------------------------------
    stagewise = True
    map_layout = 'thw'  # maps are (B, C, T, H, W)

    def prepare(self, video):
        return self.net.blocks[0](self.norm(video))

    def run_stage(self, i, h):
        return self.net.blocks[1 + i](h)

    def tokens(self, i, h):
        return _grid_pool_tokens(h, self.grid)


class VideoMAEBackbone(Backbone):
    """VideoMAE (Hugging Face), Kinetics-pretrained. Tokens are spatially pooled to ``grid x grid``
    per tubelet time step to keep fusion cheap."""

    def __init__(self, model_name='MCG-NJU/videomae-base-finetuned-kinetics', layers=(3, 6, 9, 12), grid=7,
                 size=(224, 224), pretrained=True, **kw):
        super().__init__(**kw)
        from transformers import VideoMAEConfig, VideoMAEModel
        self.net = VideoMAEModel.from_pretrained(model_name) if pretrained else VideoMAEModel(VideoMAEConfig())
        self.norm = VideoNormalize(IMAGENET_MEAN, IMAGENET_STD, size=tuple(size))
        cfg = self.net.config
        self.t_patches = cfg.num_frames // cfg.tubelet_size
        self.s_patches = cfg.image_size // cfg.patch_size
        self.layers, self.grid = list(layers), grid
        self.stage_dims = [cfg.hidden_size] * len(self.layers)
        self._apply_freeze(self.net)

    def forward_stages(self, video):
        x = self.norm(video).transpose(1, 2)  # (B, T, C, H, W)
        hs = self.net(pixel_values=x, output_hidden_states=True).hidden_states
        out = []
        for i in self.layers:
            h = hs[i]
            B, N, D = h.shape
            h = h.view(B, self.t_patches, self.s_patches, self.s_patches, D).permute(0, 4, 1, 2, 3)
            out.append(_grid_pool_tokens(h, self.grid))
        return out


BACKBONES = {
    'hyper_audio': HyperAudioNet,
    'timm_audio': TimmAudioBackbone,
    'panns': PannsBackbone,
    'efficientat': EfficientATBackbone,
    'slice_video': SliceVideoBackbone,
    'ast': ASTBackbone,
    'hyper_video': HyperVideoNet,
    'timm_frames': TimmFrameBackbone,
    'tv_video': TorchvisionVideoBackbone,
    'pv_video': PyTorchVideoBackbone,
    'movinet': MoViNetBackbone,
    'videomae': VideoMAEBackbone,
}


def build_backbone(cfg: dict) -> Backbone:
    cfg = dict(cfg)
    return BACKBONES[cfg.pop('type')](**cfg)
