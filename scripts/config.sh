# 모든 스크립트가 source 하는 경로 설정. 자기 환경에 맞게 바꾸거나, 실행 전에 같은 이름의 환경변수를 export 한다.
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export LPWM_REPO=${LPWM_REPO:-$REPO_ROOT/lpwm}           # LPWM 코드 (FQL 이 이 경로의 fql_bridge 를 import 한다)
export FQL_DIR=${FQL_DIR:-$REPO_ROOT/fql}                 # 수정한 FQL 코드
export DATA=${DATA:-$HOME/lpwm_fql_data}                  # 큰 데이터 (OGBench 이미지 약 22GB, particle 특징 등)
export PY_FQL=${PY_FQL:-python}                           # environment/env_fql.yml 환경의 python
export PY_DLP=${PY_DLP:-python}                           # environment/env_dlp.yml 환경의 python (LPWM 학습)
export ACCELERATE=${ACCELERATE:-accelerate}               # env_dlp 환경의 accelerate 명령
# 학습한 LPWM checkpoint (02_train_lpwm.sh 2단계 결과의 epoch4) 와 그 설정
export LPWM_CKPT=${LPWM_CKPT:-$DATA/lpwm_checkpoint/ogbench_gddlp_6task_k16_official_cont_epoch4.pth}
export LPWM_CONFIG=${LPWM_CONFIG:-$LPWM_REPO/checkpoint_config/hparams_official_cont.json}
TASKS="scene puzzle-3x3 puzzle-4x4 cube-double cube-triple cube-quadruple"
