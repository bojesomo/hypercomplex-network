#!/usr/bin/env bash
# HMKD reproduction (teacher S3D+CNN6, then the distilled MoViNet-A0+EfficientAT student), and the
# AV-Lite models, under one or more split protocols so the numbers can be compared like for like.
#
# Usage: MANIFESTS="data/avffia_strat.csv data/avffia_grouped.csv" SEEDS="0 1 2" bash scripts/run_hmkd.sh
#   data/avffia_strat.csv   : python train.py --build-manifest --protocol stratified --video-root ... \
#                                 --audio-root ... --manifest data/avffia_strat.csv      (HMKD's 8:1:1)
#   data/avffia_grouped.csv : --protocol grouped --group-level 2                         (session-disjoint)
# Runs: runs_hmkd/<tag>/{T_hmkd,S_hmkd,S_hmkd_ce,L_lite_phm,...}_s<seed>; tag = manifest file stem.
# EPOCHS=<n> shortens every run (the paper uses 200).
set -euo pipefail
source "$(dirname "$0")/_show.sh"
OUT=${OUT:-runs_hmkd}
EXTRA=("$@")
EP=(); [[ -n "${EPOCHS:-}" ]] && EP=(--set train.epochs="$EPOCHS")
for MANIFEST in ${MANIFESTS:-data/avffia_strat.csv}; do
  TAG=$(basename "$MANIFEST" .csv)
  SETS=(--set data.manifest="$MANIFEST" --set output_dir="$OUT/$TAG" "${EP[@]}" "${EXTRA[@]/#/--set=}")
  for sd in ${SEEDS:-0}; do
    # 1) teacher, 2) distilled student, 3) student without KD (CE only: the paper's 94.34% row)
    show python train.py -c configs/hmkd_teacher.yaml --set name="T_hmkd_s$sd" --set seed="$sd" "${SETS[@]}"
    show python train.py -c configs/hmkd_student.yaml --set name="S_hmkd_s$sd" --set seed="$sd" \
        --set distill.teacher_ckpt="$OUT/$TAG/T_hmkd_s$sd/best.pt" "${SETS[@]}"
    show python train.py -c configs/hmkd_student.yaml --set name="S_hmkd_ce_s$sd" --set seed="$sd" \
        --set distill=null "${SETS[@]}"
    # 4) AV-Lite (ours): connector layer kind ablation
    for kind in phm hyper real; do
      show python train.py -c configs/lite_slice_effat.yaml --set name="L_lite_${kind}_s$sd" --set seed="$sd" \
          --set model.mixer.layer_kind="$kind" "${SETS[@]}"
    done
  done
done
