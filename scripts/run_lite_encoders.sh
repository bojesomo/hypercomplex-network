#!/usr/bin/env bash
# AV-Lite image-encoder sweep: the same connector (SRA transformer + PHM + hcFiLM) with each
# lightweight timm encoder run per slice. Runs: runs_lite/E_<encoder>_s<seed>.
# Usage: MANIFEST=data/avffia_grouped.csv SEEDS="0" bash scripts/run_lite_encoders.sh [overrides...]
set -euo pipefail
source "$(dirname "$0")/_show.sh"
MANIFEST=${MANIFEST:-data/avffia_grouped.csv}
OUT=${OUT:-runs_lite}
EXTRA=("$@")
SETS=(--set data.manifest="$MANIFEST" --set output_dir="$OUT" "${EXTRA[@]/#/--set=}")
ENCODERS=${ENCODERS:-"efficientvit_b0 mobilenetv4_conv_small edgenext_xx_small ghostnetv3_100 starnet_s1 efficientvit_b1 fastvit_t8 convnextv2_atto repvit_m0_9 mobileone_s0"}
for enc in $ENCODERS; do for sd in ${SEEDS:-0}; do
  show python train.py -c configs/lite_slice_effat.yaml --set name="E_${enc}_s$sd" --set seed="$sd" \
      --set model.video.model_name="$enc" "${SETS[@]}"
done; done
