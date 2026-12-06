#!/bin/bash
# Top-K 비교 실험용: 64개 particle 특징에서 obj_on 상위 K개만 남긴 특징을 만든다 (LPWM 을 다시 돌리지 않음).
# 출력: $DATA/feats/k<K>/   (논문 ablation 은 cube-double 에서 K=16, cube-triple Top-5 는 앞 1000 episode 특징에서 K=5)
# Usage: bash scripts/05_derive_topk.sh <K> <task> [src_dir]
set -eu
source "$(dirname "$0")/config.sh"
K=$1; TASK=$2; SRC=${3:-$DATA/feats/full64}
TMP=$(mktemp -d)
ln -s $SRC/visual-$TASK-play-v0.npz $SRC/visual-$TASK-play-v0-val.npz $TMP/
$PY_FQL $LPWM_REPO/fql_bridge/derive_topk.py --src-dir $TMP --out-root $DATA/feats --ks $K
rm -rf $TMP
