#!/bin/bash
# OGBench 공식 visual 데이터 6개 (학습 + -val) 를 받고, LPWM 학습 형식 (episode 별 PNG) 으로 바꾼다.
# Usage: bash scripts/01_prepare_data.sh            (LPWM 을 다시 학습하지 않으면 2단계는 필요 없다)
set -eu
source "$(dirname "$0")/config.sh"
mkdir -p $DATA/ogbench_official
$PY_FQL - <<PY
import ogbench
names = ['visual-%s-play-v0' % t for t in "$TASKS".split()]
ogbench.download_datasets(names, dataset_dir='$DATA/ogbench_official')
PY
# LPWM 학습 형식 (약 116GB)
cd $LPWM_REPO
$PY_DLP datasets/ogbench_preparation.py --raw-dir $DATA/ogbench_official --out-dir $DATA/ogbench_lpwm_official
