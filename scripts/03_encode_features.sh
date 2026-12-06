#!/bin/bash
# 학습한 LPWM 으로 OGBench 이미지를 프레임마다 particle 특징으로 바꾼다 (FQL 입력).
# 프레임마다 64개 particle x 10속성 + 배경 2 = 642차원. LPWM 은 고정 (학습하지 않음).
# 출력: $DATA/feats/full64/visual-<task>-play-v0{,-val}.npz
# Usage: bash scripts/03_encode_features.sh [task ...]   (기본: 6개 전부)
set -eu
source "$(dirname "$0")/config.sh"
OUT=$DATA/feats/full64; mkdir -p $OUT
cd $LPWM_REPO
for t in ${@:-$TASKS}; do for s in "" "-val"; do
  N=visual-$t-play-v0$s
  [ -e $OUT/$N.npz ] && { echo "skip $N (exists)"; continue; }
  $PY_FQL fql_bridge/encode_dataset.py --ckpt $LPWM_CKPT --config $LPWM_CONFIG \
    --src $DATA/ogbench_official/$N.npz --dst $OUT/$N.partial.npz --save-variance --batch-windows ${BW:-64}
  mv $OUT/$N.partial.npz $OUT/$N.npz
done; done
