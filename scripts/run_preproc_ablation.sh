#!/usr/bin/env bash
# HMKD preprocessing / augmentation applied to our models, one component at a time.
#   base        : our default pipeline
#   aug         : + small rotation (+-5 deg, p=0.3) and mild Gaussian blur (p=0.2), training only
#   mcrop       : + motion-energy square crop (train AND eval; separate decoded-clip cache, tag _mc)
#   bilat       : + bilateral filter on the log-mel (EfficientAT: sigma_r 0.3 on its normalised mel)
#   all         : all three
# Runs: $OUT/PP_<model>_<variant>_s<seed>.
# Usage: MANIFEST=data/avffia_grouped.csv MODELS="hiav mixnet lite" SEEDS="0" bash scripts/run_preproc_ablation.sh
set -euo pipefail
source "$(dirname "$0")/_show.sh"
MANIFEST=${MANIFEST:-data/avffia_grouped.csv}
OUT=${OUT:-runs_preproc}
EXTRA=("$@")
SETS=(--set data.manifest="$MANIFEST" --set output_dir="$OUT" "${EXTRA[@]/#/--set=}")
declare -A CFG=([hiav]=configs/hiav_effat_x3d.yaml [mixnet]=configs/mixnet_effat_x3d.yaml
                [lite]=configs/lite_slice_effat.yaml [student]=configs/student_pretrained_compact.yaml)
BIL='model.audio.bilateral={k: 5, sigma_s: 1.0, sigma_r: 0.3}'   # all four models use EfficientAT audio
for m in ${MODELS:-hiav mixnet lite}; do for sd in ${SEEDS:-0}; do
  r() { local v=$1; shift; show python train.py -c "${CFG[$m]}" --set name="PP_${m}_${v}_s$sd" --set seed="$sd" "$@" "${SETS[@]}"; }
  r base
  r aug   --set data.extra_aug=true
  r mcrop --set data.motion_crop=true
  r bilat --set "$BIL"
  r all   --set data.extra_aug=true --set data.motion_crop=true --set "$BIL"
done; done
