#!/bin/bash
# LPWM 을 논문과 같은 방식으로 학습한다 (보상 없이, 6개 환경 이미지와 행동으로). 2단계:
#   1단계: configs/ogbench_6task_k16_official.json      (2 epoch)
#   2단계: configs/ogbench_6task_k16_official_cont.json (1단계 epoch1 에서 이어 5 epoch, 논문은 epoch4 사용)
# 실행 전에 configs 의 "root" 를 $DATA/ogbench_lpwm_official 로, 2단계 config 의 "pretrained_path" 를
# 1단계 결과의 saves/..._epoch1.pth 로 바꾸고, accel_conf.yml 의 gpu_ids/num_processes 를 자기 GPU 에 맞춘다 (논문: GPU 2장).
# Usage: bash scripts/02_train_lpwm.sh <1|2>
set -eu
source "$(dirname "$0")/config.sh"
case ${1:-} in
  1) NAME=ogbench_6task_k16_official ;;
  2) NAME=ogbench_6task_k16_official_cont ;;
  *) echo "Usage: $0 <1|2>"; exit 2 ;;
esac
cd $LPWM_REPO
if grep -q '/disk3/intern2\|/home/intern2' configs/$NAME.json; then
  echo "configs/$NAME.json 의 \"root\" (2단계는 \"pretrained_path\" 도) 가 아직 원래 서버 경로입니다. 먼저 바꿔 주세요."; exit 1
fi
$ACCELERATE launch --config_file ./accel_conf.yml train_lpwm_accelerate.py --dataset $NAME
echo "학습 결과는 $LPWM_REPO 아래 <날짜>_ogbench_gddlp${NAME#ogbench}/ 폴더에 생긴다. 2단계 epoch4 를 LPWM_CKPT 로 지정한다."
