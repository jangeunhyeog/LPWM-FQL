# LPWM-FQL: Object-Centric Embeddings for Image-Based Offline RL

학부 졸업논문 *Object-Centric Embeddings for Image-Based Offline RL* (이미지 기반 오프라인 강화학습을 위한 객체 중심 임베딩) 의 코드입니다.

사전학습한 object-centric world model 인 **LPWM** (Latent Particle World Model) 의 latent particle 을, 이미지 기반 offline RL 알고리즘 **FQL** (Flow Q-Learning) 의 상태 표현으로 씁니다.
OGBench visual manipulation task 6개에서 FQL 의 기본 CNN encoder 와 비교했습니다.

```
이미지 (64x64) ──► LPWM encoder (고정) ──► 프레임마다 particle 64개 + background
                                              │  최근 3 프레임
                                              ▼
                     particle attention encoder (학습) ──► FQL (critic, BC flow policy, one-step policy)
```

- **LPWM:** reward 없이, 6개 환경의 이미지와 robot action 으로 영상 복원과 예측을 학습합니다. 학습이 끝나면 고정하고, FQL 학습 중에는 바꾸지 않습니다.
- **FQL:** 기록된 transition 만으로 학습합니다. world model 이 만든 imagined rollout 은 쓰지 않습니다.
- **Particle attention encoder:** 이 연구에서 FQL 에 추가한 부분입니다. 아래 [수정한 FQL](#수정한-fql) 에 설명이 있습니다.

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `lpwm/` | LPWM 코드. [taldatech/lpwm](https://github.com/taldatech/lpwm) commit `4cf53c4` 에 우리 수정을 더했습니다. |
| `lpwm/configs/` | 논문에서 쓴 LPWM 학습 config 2개 (1단계 `ogbench_6task_k16_official`, 2단계 `ogbench_6task_k16_official_cont`) |
| `lpwm/checkpoint_config/hparams_official_cont.json` | 논문에서 쓴 LPWM checkpoint 의 실제 설정 (특징 추출과 FQL 평가에서 `--lpwm_config` 로 씀) |
| `lpwm/fql_bridge/` | LPWM checkpoint 로 OGBench 이미지를 particle 특징으로 바꾸는 코드 (`encode_dataset.py`, `lpwm_encoder.py`, Top-K 용 `derive_topk.py`) |
| `fql/` | 수정한 FQL. [seohongpark/fql](https://github.com/seohongpark/fql) commit `e8cd16e` 기반이며, 논문의 모든 FQL 실험 (LPWM 입력, CNN 입력, ablation) 이 이 코드 하나로 돌았습니다. |
| `scripts/` | 데이터 준비, LPWM 학습, 특징 추출, FQL 학습 명령 |
| `environment/` | conda 환경 2개 (`env_fql.yml`: FQL 학습과 평가, `env_dlp.yml`: LPWM 학습) |
| `docs/` | upstream 대비 수정 내역 patch 2개 |

학습한 checkpoint 와 데이터는 들어 있지 않습니다. LPWM 은 아래 순서대로 같은 방식으로 학습하면 됩니다.

## 환경

```bash
conda env create -f environment/env_fql.yml   # python 3.10, jax 0.6.2, flax 0.10.7, mujoco 3.13.0, ogbench 1.1.0, torch 2.6.0
conda env create -f environment/env_dlp.yml   # python 3.10, torch 2.6.0, accelerate 1.5.1, ogbench 1.2.1 (LPWM 학습용)
```

- 두 환경의 ogbench 와 gymnasium 버전이 다릅니다 (fql: ogbench 1.1.0, dlp: ogbench 1.2.1). 논문 결과는 이 조합에서 나왔습니다.
- FQL 환경의 torch 는 평가 중에 LPWM encoder 를 돌리기 위한 것입니다.
- 실험은 CUDA 12 GPU 에서 돌렸습니다 (LPWM 학습: GPU 2장, FQL: run 하나에 GPU 1장, 약 7GB).

경로는 `scripts/config.sh` 에서 정하거나 같은 이름의 환경변수로 줍니다: `DATA` (큰 데이터 위치), `PY_FQL`, `PY_DLP` (각 환경의 python), `LPWM_CKPT` (학습한 LPWM checkpoint).

## 실행 순서

### 1. 데이터

```bash
bash scripts/01_prepare_data.sh
```

OGBench 공식 visual 데이터 6개 (`visual-<task>-play-v0`, 학습과 `-val`) 를 받고, LPWM 학습 형식 (episode 별 PNG, 약 116GB) 으로 바꿉니다.

### 2. LPWM 학습 (reward 없이)

```bash
bash scripts/02_train_lpwm.sh 1   # 1단계: 2 epoch
bash scripts/02_train_lpwm.sh 2   # 2단계: 1단계 epoch1 에서 이어 5 epoch. 논문은 이 단계의 epoch4 를 사용
```

- 실행 전에 `lpwm/configs/*.json` 의 `"root"` 를 LPWM 학습 데이터 경로로 바꿉니다.
- 2단계 config 의 `"pretrained_path"` 는 1단계 결과의 `saves/..._epoch1.pth` 로 바꿉니다.
- `lpwm/accel_conf.yml` 의 `gpu_ids`, `num_processes` 는 자기 GPU 에 맞춥니다.
- 주요 설정: 6개 task 이미지와 action 으로 함께 학습, 64x64 이미지, `timestep_horizon` 20, 관측 1 프레임, β_obj 0.25, β_KL 0.02, β_dyn 0.02.
- encoder 는 프레임마다 particle 64개를 내고, decoder 는 그중 16개 (`n_kp_enc`) 를 그립니다.
- 학습이 끝나면 2단계 epoch4 checkpoint 를 `LPWM_CKPT` 로 지정합니다.

### 3. Particle 특징 추출 (LPWM 고정)

```bash
bash scripts/03_encode_features.sh
```

데이터의 모든 프레임을 LPWM encoder 에 통과시켜 저장합니다 (`$DATA/feats/full64/`).

- 프레임마다 642차원입니다: particle 64개 × 속성 10개 + background 2.
- 속성 10개는 위치 2, 크기 2, 깊이 1, `obj_on` (켜짐 정도) 1, 외형 4 입니다.
- 특징은 프레임마다 따로 계산하며, FQL 이 최근 3 프레임을 쌓습니다.

### 4. 앞 1000 episode 데이터

논문의 주 비교는 모든 task 에서 FQL 을 앞 1000 episode (1,001,000 프레임) 로 학습했습니다.

- OGBench 의 cube-triple 은 3000 episode, cube-quadruple 은 5000 episode 라서 이 둘만 잘라야 합니다.
- 나머지 4개 task 는 원래 1000 episode 입니다.

```bash
for t in cube-triple cube-quadruple; do
  $PY_FQL scripts/04_slice_first1000.py --src-dir $DATA/ogbench_official --dst-dir $DATA/ogbench_first1000 --name visual-$t-play-v0   # CNN 용
  $PY_FQL scripts/04_slice_first1000.py --src-dir $DATA/feats/full64    --dst-dir $DATA/feats/full64_first1000 --name visual-$t-play-v0  # LPWM 용
done
```

### 5. FQL 학습과 평가

```bash
# 제안 방법 (LPWM particle 입력)
CUDA_VISIBLE_DEVICES=0 bash scripts/run_fql.sh lpwm cube-double 0
CUDA_VISIBLE_DEVICES=0 FEATS=$DATA/feats/full64_first1000 bash scripts/run_fql.sh lpwm cube-triple 0

# CNN baseline
CUDA_VISIBLE_DEVICES=0 bash scripts/run_fql.sh cnn cube-double 0
CUDA_VISIBLE_DEVICES=0 IMG_DIR=$DATA/ogbench_first1000 bash scripts/run_fql.sh cnn cube-triple 0
```

- 각 task 에 대해 seed 0, 1, 2, 3 을 돌립니다.
- FQL 학습 설정:
  - 500k gradient step, batch 256, frame stack 3
  - α 는 puzzle-3x3 와 puzzle-4x4 에서 300, 나머지 task 에서 100 (`run_fql.sh` 가 task 로 정함)
  - 그 밖의 FQL hyperparameter 는 upstream 기본값
- 평가:
  - 100k step 마다 checkpoint 를 저장하고 50 episode 를 평가합니다.
  - 평가 초기 상태는 `--eval_seed=20261019` 로 고정해, 방법과 seed 사이에 같은 episode 를 씁니다.
- 보고값:
  - seed 마다 300k, 400k, 500k 성공률을 평균합니다.
  - 표에는 그 값의 seed 4개 평균과 표본 표준편차를 적습니다.
- 결과는 `$DATA/runs/` 아래 run 폴더의 `eval.csv` 에 남습니다. `flags.json` 에 실행 옵션이 기록됩니다.

## 수정한 FQL

upstream 대비 전체 수정 내역은 `docs/fql_changes_vs_upstream_e8cd16e.patch` 에 있습니다. upstream `e8cd16e` 에 `git apply` 하면 `fql/` 과 같아집니다.

| 파일 | 내용 |
|---|---|
| `utils/encoders.py` | `ParticleAttnEncoder` (`--agent.encoder=particle_attn`) 를 추가했습니다. |
| `utils/particle_masking.py` | `obj_on ≤ 0.2` 인 particle 의 위치, 크기, 외형을 LPWM 이 학습한 상수로 바꿉니다 (`--lpwm_mask=learned_constant`). 학습 데이터와 평가 관측에 같은 함수를 씁니다. |
| `envs/lpwm_utils.py` | particle 특징 데이터셋을 읽고, 평가 때는 환경 이미지를 LPWM 으로 바로 인코딩합니다. `LPWM_REPO` 환경변수로 `lpwm/` 위치를 찾습니다. |
| `main.py` | `--lpwm_*` 옵션, 평가 초기 상태 고정 (`--eval_seed`, `--eval_seed_per_checkpoint`), critic 진단 (`--diagnostic_seed`) 을 추가했습니다. |
| `agents/fql.py` | critic 이 BC flow policy 의 encoder 출력을 쓰는 옵션 (`critic_bc_features`) 과 gradient clipping 옵션 (`grad_clip`) 을 추가했습니다. 논문은 둘 다 끈 상태로, upstream 처럼 critic, BC flow policy, one-step policy 가 각자 encoder 를 갖습니다. |
| `utils/critic_diagnostics.py` | 고정한 검증 batch 에서 critic 의 Q 분포와 action sensitivity (\|dQ/da\|) 를 기록합니다. 학습에는 영향을 주지 않습니다. |
| `utils/evaluation.py`, `utils/datasets.py`, `utils/log_utils.py`, `envs/env_utils.py` | 고정 seed 평가가 학습용 난수를 건드리지 않게 하는 처리, 특징 데이터 처리, `dataset_dir` 지정 |

### Particle attention encoder (`ParticleAttnEncoder`)

1. **Token:**
   - 최근 3 프레임의 particle 64개씩과 프레임마다 background token 1개, 합계 195개 token 을 만듭니다.
   - 각 token 에 프레임 번호 (one-hot) 를 붙여 128차원으로 projection 합니다.
2. **Self-attention:** 프레임을 가로지르는 self-attention 을 2층 거칩니다 (128차원, head 4개).
3. **On-ness bias:**
   - 모든 attention logit 에 `β · log(obj_on)` 을 더합니다.
   - β 는 학습되는 scalar 하나입니다.
   - `obj_on` 이 정확히 0 인 token 은 참조되지 않게 막습니다.
   - 그래서 Top-K 처럼 K 를 고르지 않고 64개를 모두 넣어도, 꺼진 particle 의 영향이 줄어듭니다.
4. **Pooling:** 학습되는 query 4개가 cross-attention 으로 token 을 요약합니다 (attention pooling). 4 × 128 = 512차원을 MLP 에 넣습니다.

특정 particle 번호를 쓰지 않으므로, 프레임 안의 particle 순서에 영향을 받지 않습니다.

### Ablation 실행

`run_fql.sh` 의 다른 method 로 입력 구조 비교를 다시 돌릴 수 있습니다. 논문의 ablation 은 모두 cube-double 에서 같은 LPWM checkpoint 로 돌렸습니다.

```bash
bash scripts/05_derive_topk.sh 16 cube-double                 # obj_on 상위 16개 특징
bash scripts/run_fql.sh topk_mlp    cube-double 0 16          # Top-16 + MLP (FQL 기본 MLP, encoder 없음)
bash scripts/run_fql.sh topk_attn   cube-double 0 16          # Top-16 + attention
bash scripts/run_fql.sh full64_attn cube-double 0             # 64개 전부 + attention, mask 없음
```

## 결과 (논문 Table)

OGBench visual `singletask-task1`, 앞 1000 episode 로 학습, 성공률 (%), seed 4개의 평균 ± 표본 표준편차.

| Task | CNN (FQL 기본) | LPWM particle (제안) |
|---|---|---|
| scene | 99.2 ± 0.6 | 94.7 ± 4.0 |
| puzzle-3x3 | 94.0 ± 3.7 | 97.5 ± 2.4 |
| puzzle-4x4 | 30.3 ± 7.8 | 21.7 ± 3.7 |
| cube-double | 10.7 ± 13.8 | 40.7 ± 27.9 |
| cube-triple | 3.0 ± 1.6 | 11.8 ± 13.2 |
| cube-quadruple | 0.0 ± 0.0 | 0.0 ± 0.0 |
| 6개 평균 | 39.5 | 44.4 |

LPWM 쪽은 FQL 학습 전에 reward 없는 LPWM 사전학습을 따로 거칩니다.

cube-double 입력 구조 비교 (같은 LPWM checkpoint, seed 4개):

| 입력 | 성공률 (%) |
|---|---|
| Top-16 + MLP | 10.8 ± 7.6 |
| Top-16 + attention | 33.5 ± 21.8 |
| 64개 전부 + attention, mask 없음 | 25.8 ± 25.6 |
| 64개 전부 + attention + mask (제안) | 40.7 ± 27.9 |

같은 GPU 종류에서도 평가를 다시 하면 50 episode 중 몇 개 정도 차이가 날 수 있습니다 (평가가 bit 단위로 결정적이지 않습니다).

## 참고

- LPWM: Tal Daniel et al., *Latent Particle World Models*, ICLR 2026. https://github.com/taldatech/lpwm
- FQL: Seohong Park, Qiyang Li, Sergey Levine, *Flow Q-Learning*, ICML 2025. https://github.com/seohongpark/fql
- OGBench: Seohong Park et al., *OGBench: Benchmarking Offline Goal-Conditioned RL*, ICLR 2025. https://github.com/seohongpark/ogbench

`lpwm/` 과 `fql/` 은 각각 원 저작자의 MIT license 를 따릅니다 (`lpwm/LICENSE`, `fql/LICENSE`).
