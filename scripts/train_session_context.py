"""Train the HiAV-FFIA session-context head (step 5) on cached clip embeddings, with a matched
no-context baseline, and write run folders that make_paper_assets.py understands.

    python scripts/train_session_context.py --emb runs/hiav_effat_x3d/embeddings.pt --K 0 8 16 --out runs_session

Each K gives runs_session/S_ctx_K<K>_s<seed>/result.json. Use embeddings from a session-disjoint
manifest (train.py --build-manifest --protocol grouped); a warning is printed otherwise.
"""
import argparse
import json
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from avffia.hyper import count_parameters  # noqa: E402
from avffia.metrics import classification_metrics  # noqa: E402
from avffia.session import SessionContextHead, build_context, build_index, check_sessions  # noqa: E402


def batches(ids, bs, shuffle, rng):
    ids = list(ids)
    if shuffle:
        rng.shuffle(ids)
    for i in range(0, len(ids), bs):
        yield ids[i:i + bs]


def run(data, K, seed, args):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    emb, y = data['emb'], data['label']
    sess, split, order = data['session'], data['split'], data.get('order')
    index = build_index(sess, split, order)
    ids = {s: [i for i, sp in enumerate(split) if sp == s] for s in ('train', 'val', 'test')}
    head = SessionContextHead(emb.shape[1], args.dim, n_divs=args.n_divs, num_classes=int(y.max()) + 1)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.05)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    def ctx_for(b, train):
        if K == 0:
            return None
        cs = [build_context(i, sess, split, index, K, rng if train else None, args.ordered, order) for i in b]
        m = max(1, max(len(c) for c in cs))
        out = torch.zeros(len(b), m, emb.shape[1])
        for r, c in enumerate(cs):
            if c:
                out[r, :len(c)] = emb[c]
                if len(c) < m:  # pad by repeating (deterministic) context
                    out[r, len(c):] = emb[c[:1]].expand(m - len(c), -1)
            else:
                out[r] = emb[b[r]]  # no other clip in the session: fall back to self
        return out

    @torch.no_grad()
    def evaluate(s):
        head.eval()
        logits = torch.cat([head(emb[b], ctx_for(b, False)) for b in batches(ids[s], 512, False, rng)])
        head.train()
        return classification_metrics(logits, y[ids[s]], logits.shape[1])

    best, best_state = -1, None
    for ep in range(args.epochs):
        for b in batches(ids['train'], args.batch, True, rng):
            loss = ce(head(emb[b], ctx_for(b, True)), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = evaluate('val')
        if v['acc'] > best:
            best, best_state = v['acc'], {k: t.clone() for k, t in head.state_dict().items()}
    head.load_state_dict(best_state)
    test = evaluate('test')
    name = f'S_ctx_K{K}_s{seed}'
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    res = {'name': name, 'params_total': count_parameters(head), 'params_trainable': count_parameters(head),
           'gflops': 'n/a', 'best_val_acc': best, 'test': test, 'gate': float(torch.tanh(head.gate))}
    json.dump({'result': res, 'log': []}, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
    print(f'K={K:<3} seed={seed} val {best:.4f} test {test["acc"]:.4f} f1 {test["macro_f1"]:.4f} '
          f'gate {res["gate"]:+.3f}')
    return test['acc']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True)
    ap.add_argument('--K', type=int, nargs='+', default=[0, 8, 16])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--out', default='runs_session')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--n_divs', type=int, default=4)
    ap.add_argument('--ordered', action='store_true', help='causal context (needs an `order` column)')
    args = ap.parse_args()
    data = torch.load(args.emb)
    info = check_sessions(data['session'], data['split'])
    print(f"{info['sessions']} sessions; session-disjoint split: {info['session_disjoint']}")
    if not info['session_disjoint']:
        print('WARNING: sessions appear in several splits. Session context then sees training-set neighbours '
              'of test clips (near-duplicate 2 s segments). Use a session-disjoint manifest (--protocol grouped).')
    if args.ordered and data.get('order') is None:
        raise SystemExit('--ordered needs an `order` column in the manifest')
    for K in args.K:
        for s in args.seeds:
            run(data, K, s, args)


if __name__ == '__main__':
    main()
