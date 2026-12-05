"""Cache clip embeddings of a trained model (for the HiAV-FFIA session-context head, step 5).

    python scripts/extract_clip_embeddings.py -c configs/hiav_effat_x3d.yaml \
        --ckpt runs/hiav_effat_x3d/best.pt --out runs/hiav_effat_x3d/embeddings.pt

Stores, for every clip of the train/val/test splits of the config's manifest: the embedding
[feat; feat_a; feat_v], the model's own clip logits, label, session id, split and video path
(and `order` if the manifest has an `order` column).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from avffia.data import AVFFIADataset, make_loader  # noqa: E402
from avffia.model import build_model  # noqa: E402
from train import load_config  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--batch', type=int, default=32)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    d = cfg['data']
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(cfg['model']).to(dev).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    store = {k: [] for k in ('emb', 'logits', 'label', 'session', 'split', 'video', 'order')}
    for split in ('train', 'val', 'test'):
        ds = AVFFIADataset(d['manifest'], split, d['sample_rate'], d['seconds'], d['num_frames'], d['size'], d['crop'],
                           train=False, cache_dir=d.get('cache_dir'), cv_fold=d.get('cv_fold'), motion_crop=d.get('motion_crop', False))
        for b in make_loader(ds, a.batch, False, d.get('num_workers', 8)):
            out = model(b['waveform'].to(dev), b['video'].to(dev))
            store['emb'].append(torch.cat([out['feat'], out['feat_a'], out['feat_v']], -1).float().cpu())
            store['logits'].append(out['logits'].float().cpu())
        for it in ds.items:
            store['label'].append(int(it['label']))
            store['session'].append(it.get('session', ''))
            store['split'].append(split)
            store['video'].append(it['video'])
            store['order'].append(float(it['order']) if it.get('order') not in (None, '') else None)
        print(split, len(ds.items), 'clips')
    store['emb'] = torch.cat(store['emb'])
    store['logits'] = torch.cat(store['logits'])
    store['label'] = torch.tensor(store['label'])
    if all(o is None for o in store['order']):
        store['order'] = None
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(store, a.out)
    print('saved', a.out, tuple(store['emb'].shape))


if __name__ == '__main__':
    main()
