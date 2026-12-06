"""LPWM 특징을 FQL 관측으로 쓰기 위한 환경/데이터셋 구성.

impala_small CNN 이 이미지에서 표현을 배우는 자리를, 미리 학습해 얼려둔 LPWM
인코더로 대체한다. 정책/가치망 입장에서는 그냥 벡터 관측이 된다.

  오프라인 데이터 : fql_bridge/encode_dataset.py 가 미리 뽑아둔 특징 npz 를 읽는다.
  평가 시점       : LPWMObservation 래퍼가 환경이 주는 이미지를 매 스텝 인코딩한다.

주의:
  * ogbench.make_env_and_datasets 는 env_name 에 'visual' 이 있으면 관측 dtype 을
    uint8 로 강제한다. 우리 특징은 float32 라 그 경로를 쓰면 값이 깨진다.
    그래서 load_dataset 을 dtype 지정해 직접 부른다.
  * p_aug(random shift)는 이미지 전용이라 벡터 관측에는 적용되지 않는다
    (utils/datasets.py 의 `len(arr.shape) == 4` 가드에서 조용히 통과됨).
    None 으로 두어야 한다.
"""
import os
import sys

import gymnasium
import numpy as np
from gymnasium.spaces import Box
from ogbench.relabel_utils import relabel_dataset
from ogbench.utils import load_dataset

from utils.datasets import Dataset

LPWM_REPO = os.environ.get('LPWM_REPO', '/home/intern2/lpwm')

N_SLOTS, ATTR, BG = 64, 10, 2
FULL_DIM = N_SLOTS * ATTR + BG   # 642


def aligned_topk(obs, k, n_stack):
    """[..., n_stack*642] 프레임 스택 -> [..., n_stack*(k*10+2)].

    마지막(현재) 프레임의 obj_on 상위 k개 슬롯을 한 번만 고르고, 스택의 모든 프레임에서
    같은 슬롯을 가져온다. 슬롯은 8x8 패치에 고정돼 있으므로 벡터의 같은 자리가 시간축으로
    같은 공간 영역을 가리키게 된다 (CNN 의 픽셀 정렬 채널 스택과 같은 구조).
    """
    x = obs.reshape(*obs.shape[:-1], n_stack, FULL_DIM)
    P = x[..., :N_SLOTS * ATTR].reshape(*x.shape[:-1], N_SLOTS, ATTR)
    bg = x[..., N_SLOTS * ATTR:]
    idx = np.sort(np.argsort(-P[..., -1, :, 5], axis=-1)[..., :k], axis=-1)
    sel = np.take_along_axis(P, idx[..., None, :, None], axis=-2)
    out = np.concatenate([sel.reshape(*sel.shape[:-2], k * ATTR), bg], axis=-1)
    return out.reshape(*obs.shape[:-1], n_stack * (k * ATTR + BG)).astype(np.float32)


class AlignedTopKWrapper(gymnasium.ObservationWrapper):
    """FrameStackWrapper 바깥에 씌워서 스택된 full-64 관측에 aligned_topk 를 적용한다."""

    def __init__(self, env, k, n_stack):
        super().__init__(env)
        self.k, self.n_stack = k, n_stack
        d = n_stack * (k * ATTR + BG)
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(d,), dtype=np.float32)

    def observation(self, obs):
        return aligned_topk(obs, self.k, self.n_stack)


def transform_particle_stack(obs, n_stack, align_k=None, attribute_mask=None):
    """The same transform is installed on Dataset and live frame stacks."""
    if align_k is not None:
        obs = aligned_topk(obs, align_k, n_stack)
    if attribute_mask is not None:
        obs = attribute_mask(obs, n_stack=n_stack)
    return obs


class ParticleTransformWrapper(gymnasium.ObservationWrapper):
    def __init__(self, env, transform, width):
        super().__init__(env)
        self.transform = transform
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(width,), dtype=np.float32)

    def observation(self, obs):
        return self.transform(obs)


def motion_norm_stats(dataset, attrs, n_stack, n=100000, seed=0, active_thresh=0.5):
    """gated_norm 용 속성별 std. obs_transform(aligned_topk) 이 걸린 학습 데이터셋에서 계산한다.

    gate g = obj_on_{f-1} * obj_on_f 가 active_thresh 보다 큰 (두 프레임 모두 켜진) 슬롯 쌍의
    gated 차분으로 std 를 구한다 — 전체 슬롯으로 구하면 대부분이 g≈0 이라 std 가 과소 추정된다.
    """
    import jax.numpy as jnp
    from utils.encoders import motion_features, split_particle_stack

    idxs = np.random.default_rng(seed).integers(0, dataset.size, n)
    obs = dataset.sample(n, idxs=idxs)['observations']
    P, _ = split_particle_stack(obs, n_stack, ATTR, BG)
    d, _ = motion_features(jnp.asarray(P), attrs, gate=True)
    d = np.asarray(d)
    on = np.clip(P[..., 5], 0, 1)
    g = on[:, 1:] * on[:, :-1]
    sel = d[g > active_thresh]                                  # [n_pairs, len(attrs)]
    return sel.std(0), sel.mean(0), int(len(sel))


class LPWMObservation(gymnasium.ObservationWrapper):
    """환경이 주는 (64,64,3) uint8 이미지를 LPWM 특징 벡터로 바꾼다."""

    def __init__(self, env, encoder):
        super().__init__(env)
        self.encoder = encoder
        d = encoder.feat_dim
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(d,), dtype=np.float32)

    def observation(self, obs):
        return self.encoder.encode_single(obs)


def _load_encoder(ckpt, config=None, device='cuda', top_k=None, select_by='obj_on'):
    if LPWM_REPO not in sys.path:
        sys.path.insert(0, os.path.join(LPWM_REPO, 'fql_bridge'))
    from lpwm_encoder import LPWMEncoder

    # feat_dim 은 LPWMEncoder 가 top_k 에 맞춰 직접 계산한다.
    # select_by 는 오프라인 데이터셋(encode_dataset.py/derive_topk_v2.py로 미리 뽑은 npz)과
    # 반드시 같은 값으로 맞춰야 한다 -- 안 그러면 학습/평가 관측 분포가 어긋난다.
    return LPWMEncoder(ckpt, config, device=device, top_k=top_k, select_by=select_by)


def _env_and_dataset_names(env_name):
    """ogbench.make_env_and_datasets 와 동일한 규칙으로 env id / dataset 이름을 만든다."""
    splits = env_name.split('-')
    assert 'singletask' in splits, f'single-task 이름이어야 한다: {env_name}'
    pos = splits.index('singletask')
    env_id = '-'.join(splits[: pos - 1] + splits[pos:])     # 데이터셋 타입 제거
    ds_name = '-'.join(splits[:pos] + splits[-1:])          # 'singletask', 'task\d' 제거
    return env_id, ds_name


def make_lpwm_env_and_datasets(env_name, feat_dir, ckpt, config=None, frame_stack=None, top_k=None,
                               select_by='obj_on', action_clip_eps=1e-5, device='cuda', align=False,
                               attribute_mask=None):
    # align=True: feat_dir 는 full-64(642차원) 특징이어야 하고, top-K 선택은 프레임을 쌓은 뒤
    # aligned_topk 로 한다 (데이터셋 쪽은 main.py 가 Dataset.obs_transform 으로 같은 함수를 건다).
    env_id, ds_name = _env_and_dataset_names(env_name)
    if align:
        assert frame_stack is not None and top_k is not None and select_by == 'obj_on'
    encoder = _load_encoder(ckpt, config, device=device, top_k=None if align else top_k, select_by=select_by)

    from envs.env_utils import EpisodeMonitor, FrameStackWrapper

    env = gymnasium.make(env_id)
    eval_env = gymnasium.make(env_id)
    env = EpisodeMonitor(LPWMObservation(env, encoder), filter_regexes=['.*privileged.*', '.*proprio.*'])
    eval_env = EpisodeMonitor(LPWMObservation(eval_env, encoder), filter_regexes=['.*privileged.*', '.*proprio.*'])

    # 보상 라벨링용 환경 (single-task 모드여야 하고, 이미지 관측이 필요 없다)
    reward_env = gymnasium.make(env_id)
    datasets = []
    for name in [f'{ds_name}.npz', f'{ds_name}-val.npz']:
        path = os.path.join(feat_dir, name)
        d = load_dataset(path, ob_dtype=np.float32, action_dtype=np.float32, add_info=True)
        if align:
            assert d['observations'].shape[1] == FULL_DIM, f'align 에는 full-64 특징이 필요: {d["observations"].shape}'
        relabel_dataset(env_id, reward_env, d)      # qpos 로 reward/mask 계산
        for k in ['qpos', 'qvel', 'button_states']:
            d.pop(k, None)
        datasets.append(Dataset.create(**d))
    reward_env.close()
    train_dataset, val_dataset = datasets

    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
        eval_env = FrameStackWrapper(eval_env, frame_stack)
    if align or attribute_mask is not None:
        from functools import partial
        n_stack = frame_stack or 1
        transform = partial(transform_particle_stack, n_stack=n_stack,
                            align_k=top_k if align else None, attribute_mask=attribute_mask)
        width = n_stack * ((top_k if top_k is not None else N_SLOTS) * ATTR + BG)
        env = ParticleTransformWrapper(env, transform, width)
        eval_env = ParticleTransformWrapper(eval_env, transform, width)
    env.reset()
    eval_env.reset()

    if action_clip_eps is not None:
        train_dataset = train_dataset.copy(
            add_or_replace=dict(actions=np.clip(train_dataset['actions'], -1 + action_clip_eps, 1 - action_clip_eps)))
        val_dataset = val_dataset.copy(
            add_or_replace=dict(actions=np.clip(val_dataset['actions'], -1 + action_clip_eps, 1 - action_clip_eps)))

    return env, eval_env, train_dataset, val_dataset
