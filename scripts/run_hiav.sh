#!/usr/bin/env bash
# HiAV-FFIA experiments. Steps 1-4 are ablated by switching each component off on the clip model;
# step 5 (session context) runs on cached embeddings of the full model, on a session-disjoint
# manifest. Runs are named H_<variant>_s<seed> (and S_ctx_K<K>_s<seed>) for make_paper_assets.py.
#
# Usage: MANIFEST=data/avffia_grouped.csv SEEDS="0 1 2" bash scripts/run_hiav.sh [extra overrides...]
#   Build the session-disjoint manifest first, with sessions = the folders ABOVE the class folder:
#   python train.py --build-manifest --video-root ... --audio-root ... --protocol grouped \
#       --group-level 2 --manifest data/avffia_grouped.csv
set -euo pipefail
source "$(dirname "$0")/_show.sh"   # prints each command before running it
CFG=configs/hiav_effat_x3d.yaml
MANIFEST=${MANIFEST:-data/avffia_grouped.csv}
OUT=${OUT:-runs_hiav}
EXTRA=("$@")
SETS=(--set data.manifest="$MANIFEST" --set output_dir="$OUT" "${EXTRA[@]/#/--set=}")
run() { local name=$1; shift; for sd in ${SEEDS:-0}; do
  show python train.py ${TRAIN_ARGS:-} -c "$CFG" --set name="H_${name}_s${sd}" --set seed="$sd" "$@" "${SETS[@]}"; done; }

run full                                                   # steps 1-4
run no_events      --set model.use_events=false             # w/o step 1 (no event tokens)
run no_relevance   --set model.use_relevance=false          # w/o step 2 (uniform pooling)
run no_align       --set train.hier.align=0                 # w/o step 3 (no AV alignment)
run no_consistency --set train.hier.consistency=0           # w/o step 4 (no cross-scale consistency)
run no_levels      --set train.hier.level_ce=0 --set train.hier.consistency=0   # clip supervision only
run mixnet_only    --set model.arch=mixnet                  # encoder alone (no hierarchy)

# step 5: session context on the full model's embeddings (seed 0 model)
show python scripts/extract_clip_embeddings.py -c "$CFG" --ckpt "$OUT/H_full_s0/best.pt" \
    --out "$OUT/H_full_s0/embeddings.pt" --set data.manifest="$MANIFEST"
show python scripts/train_session_context.py --emb "$OUT/H_full_s0/embeddings.pt" --K 0 4 8 16 \
    --seeds ${SEEDS:-0} --out runs_session
show python scripts/make_paper_assets.py
