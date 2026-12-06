#!/bin/bash
# FQL offline RL 학습 + 평가. 논문 실험과 같은 옵션이다 (서버 전용 GPU 감시 wrapper 만 뺐다).
# 500k step, 100k 마다 checkpoint 저장과 50 episode 평가. 논문 보고값 = 300k, 400k, 500k 성공률의 평균 (seed 0-3).
#
# Usage: bash scripts/run_fql.sh <method> <task> <seed> [K]
#   method:
#     lpwm         제안 방법: 64개 particle 전부 + 꺼진 particle 마스크 (learned_constant) + particle attention encoder
#     cnn          FQL 기본 CNN baseline (impala_small, random shift p=0.5)
#     full64_attn  ablation: 64개 전부 + attention, 마스크 없음
#     topk_attn    ablation: obj_on 상위 K개 + attention, 마스크 없음
#     topk_mlp     ablation: obj_on 상위 K개를 이어 붙여 FQL 기본 MLP 에 입력 (encoder 없음), 마스크 없음
#   task: scene puzzle-3x3 puzzle-4x4 cube-double cube-triple cube-quadruple
# 데이터 경로는 환경변수로 바꿀 수 있다:
#   FEATS     (기본 $DATA/feats/full64, topk_* 는 $DATA/feats/k<K>)   cube-triple/quadruple 은 앞 1000 episode 특징 폴더를 준다
#   IMG_DIR   (기본 $DATA/ogbench_official)                          cnn 의 cube-triple/quadruple 은 앞 1000 episode 폴더를 준다
#   OUT       (기본 $DATA/runs)
set -eu
source "$(dirname "$0")/config.sh"
METHOD=$1; TASK=$2; SEED=$3; K=${4:-16}
case $TASK in puzzle-*) ALPHA=300 ;; *) ALPHA=100 ;; esac   # FQL 논문의 visual 설정 (cube-triple/quadruple 은 논문에 없어 100)
OUT=${OUT:-$DATA/runs}; mkdir -p $OUT
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES:-0} \
  XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled PYTHONUNBUFFERED=1 LPWM_REPO
COMMON="--env_name=visual-$TASK-play-singletask-task1-v0 --seed=$SEED --frame_stack=3 --agent.alpha=$ALPHA --agent.q_agg=mean
  --offline_steps=500000 --online_steps=0 --log_interval=5000 --save_interval=100000 --eval_interval=100000
  --eval_episodes=50 --video_episodes=0 --eval_seed=20261019 --eval_seed_per_checkpoint=True --eval_at_start=False
  --save_dir=$OUT --run_group=${METHOD}_${TASK}"
LPWM_ARGS="--lpwm_ckpt=$LPWM_CKPT --lpwm_config=$LPWM_CONFIG --lpwm_select_by=obj_on --lpwm_align=False
  --agent.critic_bc_features=False --diagnostic_seed=20261019"
case $METHOD in
  lpwm)        EXTRA="$LPWM_ARGS --lpwm_feats=${FEATS:-$DATA/feats/full64} --lpwm_mask=learned_constant --agent.encoder=particle_attn" ;;
  cnn)         EXTRA="--agent.encoder=impala_small --p_aug=0.5 --dataset_dir=${IMG_DIR:-$DATA/ogbench_official}" ;;
  full64_attn) EXTRA="$LPWM_ARGS --lpwm_feats=${FEATS:-$DATA/feats/full64} --lpwm_mask=none --agent.encoder=particle_attn" ;;
  topk_attn)   EXTRA="$LPWM_ARGS --lpwm_feats=${FEATS:-$DATA/feats/k$K} --lpwm_top_k=$K --lpwm_mask=none --agent.encoder=particle_attn" ;;
  topk_mlp)    EXTRA="$LPWM_ARGS --lpwm_feats=${FEATS:-$DATA/feats/k$K} --lpwm_top_k=$K --lpwm_mask=none" ;;
  *) echo "unknown method $METHOD"; exit 2 ;;
esac
cd $FQL_DIR
exec $PY_FQL -u main.py $COMMON $EXTRA
