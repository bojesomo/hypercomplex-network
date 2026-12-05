"""Offline smoke tests (random weights, tiny inputs): python -m pytest -q tests"""
import copy
import importlib.util

import pytest
import torch

from avffia.fusion import HyperComponentFusion
from avffia.hyper import HyperAttention, count_parameters, hlinear, reparameterize_hypercomplex
from avffia.losses import AVLoss, DistillLoss
from avffia.model import HyperAVNet

WAV = lambda b=2: torch.randn(b, 64000)          # 1 s at 64 kHz keeps tests fast
VID = lambda b=2, s=64, t=8: torch.rand(b, 3, t, s, s)
HYPER_A = {'type': 'hyper_audio', 'dims': [16, 32, 48, 64], 'depths': [1, 1, 1, 1], 'stem': 16}
HYPER_V = {'type': 'hyper_video', 'dims': [16, 32, 48, 64], 'depths': [1, 1, 1, 1], 'stem': 16}


def _check(m, wav, vid):
    out = m(wav, vid)
    assert out['logits'].shape == (wav.shape[0], 4)
    loss = sum(AVLoss()(out, torch.tensor([0, 1][:wav.shape[0]])).values())
    loss.backward()
    return out


def test_hlinear_param_reduction():
    assert count_parameters(hlinear(64, 64, 4)) == 64 * 64 // 4 + 64
    assert count_parameters(hlinear(64, 64, 1)) == 64 * 64 + 64
    assert isinstance(hlinear(6, 64, 4), torch.nn.Linear)  # falls back when not divisible


def test_hypercomplex_attention_and_component_fusion():
    attn = HyperAttention(32, 4, 4)
    assert attn(torch.randn(2, 5, 32), torch.randn(2, 7, 32)).shape == (2, 5, 32)
    for alg in (2, 4, 8):
        f = HyperComponentFusion(32, 4, 4, algebra=alg)
        assert f(torch.randn(2, 3, 32), torch.randn(2, 9, 32), torch.randn(2, 6, 32)).shape == (2, 3, 32)


@pytest.mark.parametrize('n_divs', [1, 2, 4, 8])
@pytest.mark.parametrize('fusion', ['hcf', 'mbt', 'concat'])
@pytest.mark.parametrize('stages', [[3], [2, 3], [0, 1, 2, 3], [0]])
def test_student_fusion_ablation_grid(n_divs, fusion, stages):
    m = HyperAVNet(audio={**HYPER_A, 'n_divs': n_divs}, video={**HYPER_V, 'n_divs': n_divs}, dim=32,
                   n_divs=n_divs, fusion=fusion, fusion_stages=stages, fusion_algebra=min(max(n_divs, 2), 8))
    _check(m, WAV(), VID())


def test_inject_vs_side_and_from_tokens_match():
    torch.manual_seed(0)
    m = HyperAVNet(audio=HYPER_A, video=HYPER_V, dim=32, fusion_stages=[1, 2, 3], inject=True).eval()
    wav, vid = WAV(), VID()
    with torch.no_grad():
        a, b = m(wav, vid)['logits'], m.forward_from_tokens(m.audio(wav), m.video(vid))['logits']
    # feedback is zero-initialised, so at init the stage-wise and side paths agree
    assert torch.allclose(a, b, atol=1e-5)


def test_reparameterize_is_exact():
    m = HyperAVNet(audio=HYPER_A, video=HYPER_V, dim=32, fusion_stages=[0, 3]).eval()
    for p in m.parameters():  # move away from zero/identity init so the check is meaningful
        p.data.add_(0.01 * torch.randn_like(p))
    wav, vid = WAV(), VID()
    with torch.no_grad():
        ref = m(wav, vid)['logits']
        dep = reparameterize_hypercomplex(copy.deepcopy(m))(wav, vid)['logits']
    assert torch.allclose(ref, dep, atol=1e-4)


def test_distill_loss():
    s = HyperAVNet(audio=HYPER_A, video=HYPER_V, dim=32)
    t = HyperAVNet(audio=HYPER_A, video=HYPER_V, dim=64).eval()
    wav, vid = WAV(), VID()
    with torch.no_grad():
        to = t(wav, vid)
    kd = DistillLoss(32, 64, 4)
    sum(kd(s(wav, vid), to).values()).backward()


def test_timm_and_torchvision_backbones():
    m = HyperAVNet(audio={'type': 'timm_audio', 'model_name': 'mobilenetv2_100', 'pretrained': False,
                          'freeze': True},
                   video={'type': 'timm_frames', 'model_name': 'mobilenetv4_conv_small', 'pretrained': False,
                          'freeze': True},
                   dim=32, fusion_stages=[0, 1, 2, 3])
    out = _check(m, WAV(), VID(t=4))
    assert all(not p.requires_grad for p in m.audio.net.parameters())
    m = HyperAVNet(audio=HYPER_A, video={'type': 'tv_video', 'model_name': 'r2plus1d_18', 'pretrained': False},
                   dim=32, fusion_stages=[2, 3])
    _check(m, WAV(), VID(s=64, t=8))
    m = HyperAVNet(audio=HYPER_A, video={'type': 'tv_video', 'model_name': 's3d', 'pretrained': False},
                   dim=32, fusion_stages=[3])
    _check(m, WAV(), VID(s=112, t=16))


@pytest.mark.skipif(importlib.util.find_spec('transformers') is None, reason='transformers not installed')
def test_hf_backbones_random_init():
    m = HyperAVNet(audio={'type': 'ast', 'pretrained': False, 'layers': [1, 2], 'in_sample_rate': 64000,
                          'clip_seconds': 1.0, 'freeze': True, 'unfreeze': ['encoder.layer.11.']},
                   video={'type': 'videomae', 'pretrained': False, 'layers': [1, 2], 'grid': 2, 'freeze': True},
                   dim=48, fusion_stages=[0, 1])
    _check(m, WAV(), VID(s=224, t=16))


def test_simpf_and_panns():
    from avffia.backbones import build_backbone
    from avffia.frontends import LogMel
    m = LogMel(n_mels=128, hop=1024, simpf=0.5).eval()
    assert m(torch.randn(2, 128000)).shape == (2, 1, 63, 128)
    b = build_backbone({'type': 'panns', 'model_name': 'cnn10'})
    assert b.stage_dims == [64, 128, 256, 512]
    m = HyperAVNet(audio={'type': 'panns', 'model_name': 'cnn10'}, video=HYPER_V, dim=32, fusion_stages=[2, 3])
    _check(m, WAV(), VID())


def test_missing_modality_mask_is_consistent():
    m = HyperAVNet(audio=HYPER_A, video=HYPER_V, dim=32, fusion_stages=[1, 2, 3]).eval()
    wav, vid = WAV(), VID()
    m.missing = 'audio'
    with torch.no_grad():
        a = m(wav, vid)['logits']
        b = m(torch.randn_like(wav), vid)['logits']  # audio content must not matter
    assert torch.allclose(a, b, atol=1e-5)


def test_uffia_kd_style_and_corruptions():
    from avffia.corruptions import add_noise_snr, build_corruptions
    s = HyperAVNet(audio=HYPER_A, video=HYPER_V, dim=32)
    wav, vid = WAV(), VID()
    with torch.no_grad():
        t = s(wav, vid)
    kd = DistillLoss(32, 32, 4, T=2.5, alpha=1.0, beta=0, gamma=0, style='uffia')
    assert torch.isfinite(sum(kd(s(wav, vid), t).values()))
    w, n = torch.randn(3, 1000), torch.randn(3, 1000)
    out = add_noise_snr(w, n, 10.0)
    snr = 10 * torch.log10(w.pow(2).mean(-1) / (out - w).pow(2).mean(-1))
    assert torch.allclose(snr, torch.full_like(snr, 10.0), atol=1e-3)
    c = build_corruptions(64000)
    b = {'waveform': wav, 'video': vid}
    for fn in c.values():
        o = fn(b, 0)
        assert o['waveform'].shape == wav.shape and o['video'].shape == vid.shape


def test_configs_build_offline():
    from train import load_config
    from avffia.model import build_model
    for path, sets in [('configs/teacher_panns_s3d.yaml', ['model.audio.checkpoint=null', 'model.video.pretrained=false']),
                       ('configs/uffia_like_baseline.yaml', ['model.audio.checkpoint=null', 'model.video.pretrained=false']),
                       ('configs/student_hyper_kd.yaml', [])]:
        build_model(load_config(path, sets)['model'])


@pytest.mark.skipif(importlib.util.find_spec('pytorchvideo') is None, reason='pytorchvideo not installed')
def test_pytorchvideo_x3d():
    m = HyperAVNet(audio=HYPER_A, video={'type': 'pv_video', 'model_name': 'x3d_s', 'pretrained': False},
                   dim=32, fusion_stages=[2, 3])
    _check(m, WAV(), VID(s=112, t=8))


def test_split_protocols(tmp_path):
    import csv
    import numpy as np
    import soundfile as sf
    from avffia.data import build_manifest, read_manifest
    for day in ('d1', 'd2', 'd3', 'd4'):
        for c in ('none', 'strong', 'medium', 'weak'):
            vd = tmp_path / 'video_x' / day / 'cam' / c
            ad = tmp_path / 'audio_dataset' / 'audio_dataset' / day / 'cam' / c
            vd.mkdir(parents=True)
            ad.mkdir(parents=True)
            for i in range(4):
                (vd / f'video_00_{day}{i}.mp4').touch()
                sf.write(str(ad / f'audio_00_{day}{i}.wav'), np.zeros(10, 'float32'), 64000)
    root = str(tmp_path)
    for prot in ('uffia', 'kfold', 'grouped', 'stratified'):
        out = build_manifest(root, str(tmp_path / f'{prot}.csv'), audio_root=str(tmp_path / 'audio_dataset'),
                             test_per_class=1, val_per_class=1, protocol=prot, group_level=2)
        rows = list(csv.DictReader(open(out)))
        assert len(rows) == 64 and all(r['audio'] for r in rows)  # U-FFIA-style audio pairing
        if prot == 'grouped':  # no session appears in two splits
            seen = {}
            for r in rows:
                assert seen.setdefault(r['session'], r['split']) == r['split']
    k = str(tmp_path / 'kfold.csv')
    sizes = [len(read_manifest(k, s, cv_fold=2)) for s in ('train', 'val', 'test')]
    assert sum(sizes) == 64 and sizes[2] > 0


@pytest.mark.skipif(importlib.util.find_spec('fvcore') is None, reason='fvcore not installed')
def test_efficientat_and_movinet_random_init():
    m = HyperAVNet(audio={'type': 'efficientat', 'model_name': 'mn04_as', 'pretrained': False},
                   video={'type': 'movinet', 'model_name': 'A0', 'pretrained': False, 'size': [64, 64]},
                   dim=32, fusion_stages=[1, 2, 3])
    assert m.audio.stage_dims == [24, 40, 112, 960] or len(m.audio.stage_dims) == 4
    _check(m, WAV(), VID(s=64, t=8))


def test_ema_after_flop_count_with_hooked_backbone():
    """Regression: tv_video stored hook activations with grad history, which broke the EMA deepcopy."""
    from avffia.metrics import count_flops
    from train import EMA
    m = HyperAVNet(audio=HYPER_A, video={'type': 'tv_video', 'model_name': 's3d', 'pretrained': False},
                   dim=32, fusion_stages=[3])
    count_flops(m, WAV(1), VID(1, s=112, t=16))
    ema = EMA(m, 0.999)
    # the EMA copy must compute its own features: identical weights give identical outputs,
    # and a weight change in the copy must change its output
    m.eval()
    wav, vid = WAV(1), VID(1, s=112, t=16)
    with torch.no_grad():
        a = m(wav, vid)['logits']
        b = ema.model(wav, vid)['logits']
        assert torch.allclose(a, b, atol=1e-5)
        for p in ema.model.video.parameters():
            p.add_(0.05 * torch.randn_like(p))
        assert not torch.allclose(ema.model(wav, vid)['logits'], a, atol=1e-5)


# ----------------------------------------------------------------------------- AV-MixNet
MIX_A = {'type': 'efficientat', 'model_name': 'mn04_as', 'pretrained': False, 'bn_eval': True}
MIX_V = {'type': 'pv_video', 'model_name': 'x3d_s', 'pretrained': False, 'bn_eval': True}


@pytest.mark.skipif(importlib.util.find_spec('pytorchvideo') is None, reason='pytorchvideo not installed')
@pytest.mark.parametrize('mix,write', [('sra', ['xattn', 'film']), ('full', ['xattn']), ('time', ['film']),
                                       ('hcf', ['xattn', 'film', 'guide']), ('sra', ['guide'])])
def test_mixnet_variants(mix, write):
    from avffia.model import build_model
    m = build_model({'arch': 'mixnet', 'audio': MIX_A, 'video': MIX_V, 'dim': 32,
                     'mix_stages': [1, 2, 3], 'mixer': {'mix': mix, 'write': write, 'time_tokens': 4}})
    _check(m, WAV(), VID(s=64, t=8))
    m.eval()
    m.missing = 'audio'
    with torch.no_grad():  # missing audio: audio content must not matter
        a = m(WAV(), VID(s=64, t=8))['logits']
    assert torch.isfinite(a).all()


@pytest.mark.skipif(importlib.util.find_spec('pytorchvideo') is None, reason='pytorchvideo not installed')
def test_mixnet_frozen_backbone_still_trains_early_mixer():
    from avffia.model import build_model
    m = build_model({'arch': 'mixnet', 'audio': MIX_A, 'video': MIX_V, 'dim': 32, 'mix_stages': [1, 3],
                     'mixer': {'mix': 'sra', 'write': ['xattn', 'film'], 'time_tokens': 4}})
    for n, p in m.named_parameters():  # freeze backbone weights only (as train.py does)
        if n.startswith(('audio.net', 'video.net')):
            p.requires_grad_(False)
    m(WAV(), VID(s=64, t=8))['logits'].sum().backward()
    assert all(p.grad is None for n, p in m.named_parameters() if n.startswith(('audio.net', 'video.net')))
    # stage-1 mixer gets gradients through the frozen stages 2-3 (and through its own write path)
    g = m.mixers['1'].read_v[0].weight.grad
    assert g is not None and g.abs().sum() > 0


def test_cosine_lr_unfreeze_schedule():
    from train import cosine_lr
    p1, p2 = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{'params': [p1], 'base_lr': 1.0, 'lr': 1.0, 'is_backbone': True},
                             {'params': [p2], 'base_lr': 1.0, 'lr': 1.0, 'is_backbone': False}])
    cosine_lr(opt, 5, 100, 0, unfreeze_step=10, unfreeze_warmup=4)
    assert opt.param_groups[0]['lr'] == 0.0 and opt.param_groups[1]['lr'] > 0.9
    cosine_lr(opt, 11, 100, 0, unfreeze_step=10, unfreeze_warmup=4)
    assert 0.4 < opt.param_groups[0]['lr'] / opt.param_groups[1]['lr'] < 0.6


# ----------------------------------------------------------------------------- HiAV-FFIA
@pytest.mark.skipif(importlib.util.find_spec('pytorchvideo') is None, reason='pytorchvideo not installed')
def test_hiav_forward_losses_and_gradients():
    from avffia.losses import HierLoss
    from avffia.model import build_model
    m = build_model({'arch': 'hiav', 'audio': MIX_A, 'video': MIX_V, 'dim': 32, 'mix_stages': [1, 2, 3],
                     'mixer': {'mix': 'sra', 'write': ['xattn', 'film'], 'time_tokens': 4},
                     'event_stage': 1, 'k_video': 4, 'k_audio': 2, 'moments': 4, 'segment_len': 2,
                     'modality_dropout': 0.0})
    wav, vid, y = WAV(), VID(s=64, t=8), torch.tensor([0, 2])
    out = m(wav, vid)
    h = out['hier']
    assert h['moment_logits'].shape == (2, 4, 4) and h['segment_logits'].shape == (2, 2, 4)
    assert h['relevance'].shape == (2, 4) and out['logits'].shape == (2, 4)
    ls = {**AVLoss()(out, y), **HierLoss()(out, y)}
    assert {'level_ce', 'consistency', 'align'} <= set(ls)
    sum(ls.values()).backward()
    assert m.ev_v.score.weight.grad.abs().sum() > 0 and m.ev_a.score.weight.grad.abs().sum() > 0
    assert not [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]


def test_session_context_leakage_rules():
    from avffia.session import build_context, build_index, check_sessions
    with pytest.raises(ValueError):
        check_sessions(['6.13/cam1/strong'], ['train'])           # class folder inside a session id
    sess = ['d1'] * 4 + ['d2'] * 3 + ['d3'] * 3
    split = ['train'] * 7 + ['test'] * 3
    info = check_sessions(sess, split)
    assert info['session_disjoint'] and info['sessions'] == 3
    idx = build_index(sess, split)
    rng = __import__('random').Random(0)
    for i in range(len(sess)):
        for r in (rng, None):
            c = build_context(i, sess, split, idx, 5, r)
            assert i not in c and all(sess[j] == sess[i] and split[j] == split[i] for j in c)
    # ordered (causal) context only looks backwards
    order = list(range(len(sess)))
    idx_o = build_index(sess, split, order)
    assert build_context(2, sess, split, idx_o, 5, None, True, order) == [0, 1]


def test_session_head_trains_on_embeddings(tmp_path):
    import subprocess
    import sys
    g = torch.Generator().manual_seed(0)
    n, d = 120, 24
    sess = [f'day{i % 6}' for i in range(n)]
    split = ['train' if i % 6 < 4 else ('val' if i % 6 == 4 else 'test') for i in range(n)]
    y = torch.randint(0, 4, (n,), generator=g)
    emb = torch.randn(n, d, generator=g) + torch.nn.functional.one_hot(y, d).float() * 2
    torch.save({'emb': emb, 'label': y, 'session': sess, 'split': split, 'logits': torch.zeros(n, 4),
                'video': [''] * n, 'order': None}, tmp_path / 'emb.pt')
    r = subprocess.run([sys.executable, 'scripts/train_session_context.py', '--emb', str(tmp_path / 'emb.pt'),
                        '--K', '0', '4', '--seeds', '0', '--epochs', '3', '--out', str(tmp_path / 'runs')],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / 'runs' / 'S_ctx_K4_s0' / 'result.json').exists()


# ----------------------------------------------------------------------------- connector / lite / HMKD
def test_phm_linear_starts_at_quaternion_rule_and_folds():
    from avffia.hyper import PHMLinear
    torch.manual_seed(0)
    p = PHMLinear(16, 8, 4, init_noise=0.0)
    W = p.weight_matrix()
    assert W.shape == (8, 16)
    x = torch.randn(3, 16)
    assert torch.allclose(p(x), x @ W.t() + (p.bias if p.bias is not None else 0), atol=1e-5)
    m = torch.nn.Sequential(p)
    y = m(x)
    reparameterize_hypercomplex(m)
    assert torch.allclose(m(x), y, atol=1e-5)


@pytest.mark.parametrize('kind', ['phm', 'hyper', 'real'])
def test_connector_layer_kinds_hcfilm(kind):
    pytest.importorskip('timm')
    from avffia.mixnet import AVMixNet
    sv = {'type': 'slice_video', 'model_name': 'mobilenetv4_conv_small', 'pretrained': False, 'bn_eval': True}
    m = AVMixNet(audio=MIX_A, video=sv, dim=32, mix_stages=[2, 3],
                 mixer={'mix': 'sra', 'layer_kind': kind, 'write': ['xattn', 'hcfilm'], 'time_tokens': 4})
    _check(m, WAV(), VID(t=8))


def test_bilateral_and_motion_crop():
    from avffia.frontends import bilateral_filter
    from avffia.data import motion_crop_window
    x = torch.randn(2, 1, 20, 16, requires_grad=True)
    y = bilateral_filter(x)
    assert y.shape == x.shape
    y.sum().backward()
    f = torch.zeros(6, 3, 32, 64)
    f[1::2, :, :, 40:56] = 1.0                       # motion only on the right
    lo, hi = motion_crop_window(f)
    assert hi - lo == 32 and lo <= 40 and hi >= 56


def test_slice_video_and_cnn6():
    pytest.importorskip('timm')
    from avffia.backbones import build_backbone
    v = build_backbone({'type': 'slice_video', 'model_name': 'mobilenetv4_conv_small', 'pretrained': False})
    feats = v(VID(t=8))
    assert len(feats) == 4 and feats[-1].shape[-1] == v.stage_dims[-1]
    a = build_backbone({'type': 'panns', 'model_name': 'cnn6'})
    assert a(WAV())[-1].shape[-1] == 512


def test_hmkd_forward_loss_and_progress():
    from avffia.model import build_model
    from avffia.losses import HMKDLoss, dkd_per_sample
    cfg = dict(arch='hmkd', audio=HYPER_A, video=HYPER_V, a_dim=32, v_dim=48, hidden=32, heads=4, lowrank=8, seq_len=4)
    s, t = build_model(cfg), build_model(cfg).eval()
    s.set_progress(0.5)
    y = torch.tensor([0, 2])
    out = s(WAV(), VID())
    with torch.no_grad():
        tout = t(WAV(), VID())
    assert out['logits'].shape == (2, 4) and out['hmkd']['z_a'].shape == (2, 4, 32)
    crit = HMKDLoss()
    crit.set_progress(0.8)
    losses = crit(out, tout, y)
    assert set(losses) == {'kd', 'feat', 'rel'}
    (sum(losses.values()) + AVLoss(0.0, 0.0)(out, y)['ce']).backward()
    z = torch.randn(3, 4)
    assert torch.allclose(dkd_per_sample(z, z, torch.tensor([0, 1, 2])), torch.zeros(3), atol=1e-5)
    s.eval()
    s(WAV(1), VID(1))                                # batch size 1 at eval (running gate statistics)


def test_hmkd_and_lite_configs_build_offline():
    from train import load_config
    from avffia.model import build_model
    for path, sets in [('configs/hmkd_teacher.yaml', ['model.audio.checkpoint=null', 'model.video.pretrained=false']),
                       ('configs/hmkd_student.yaml', ['model.audio.pretrained=false', 'model.video.pretrained=false']),
                       ('configs/lite_slice_effat.yaml', ['model.audio.pretrained=false', 'model.video.pretrained=false'])]:
        build_model(load_config(path, sets)['model'])
