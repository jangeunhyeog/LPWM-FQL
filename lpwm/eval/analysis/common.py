"""분석 스크립트 공용 헬퍼 — config 로드, 모델 빌드, 검증 배치 준비.

이전 세션의 scratchpad 스크립트들은 이 preamble을 `exec(open(...))`으로
공유했는데, 경로가 하드코딩이라 scratchpad가 사라지면 같이 깨진다.
여기로 옮겨서 정식 import로 쓴다.

config는 다음 순서로 결정한다:
  1. `--config <path>` 인자 (parse_cli이 argv에서 제거)
  2. 환경변수 LPWM_CFG
  3. configs/ogbench_6task_100ep.json (기존 스크립트들의 기본값)

체크포인트를 만든 런의 hparams.json을 넘기는 것이 가장 안전하다:
    python eval/analysis/trace.py --config <run>/hparams.json ep5=<...>.pth
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import torch
from torch.utils.data import DataLoader

from models import DLP
from utils.util_func import get_config

# get_video_dataset 은 skimage/einops 등 데이터셋 전용 의존성을 끌고 온다.
# 모델만 필요한 곳(FQL 브리지 등)에서 쓸 수 있도록 get_batch 안에서 지연 import 한다.

DEFAULT_CFG = os.path.join(REPO, 'configs', 'ogbench_6task_100ep.json')
ALL_TASKS = ['scene', 'puzzle-3x3', 'puzzle-4x4', 'cube-double', 'cube-triple', 'cube-quadruple']


def parse_cli(argv=None):
    """`--config <path>`를 argv에서 빼내고, 남은 `label=ckpt` 목록과 함께 돌려준다."""
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg_path = os.environ.get('LPWM_CFG', DEFAULT_CFG)
    rest = []
    i = 0
    while i < len(argv):
        if argv[i] == '--config':
            cfg_path = argv[i + 1]
            i += 2
        elif argv[i].startswith('--config='):
            cfg_path = argv[i].split('=', 1)[1]
            i += 1
        else:
            rest.append(argv[i])
            i += 1
    return load_cfg(cfg_path), rest


def load_cfg(path=None):
    c = get_config(path or os.environ.get('LPWM_CFG', DEFAULT_CFG))
    torch.set_num_threads(8)
    return c


def parse_ckpts(args):
    """`label=path` 형태 인자들을 (label, path) 목록으로."""
    return [a.split('=', 1) for a in args]


def build(c):
    th = c['timestep_horizon']
    return DLP(
        cdim=c['ch'], image_size=c['image_size'], normalize_rgb=c['normalize_rgb'], n_views=c.get('n_views', 1),
        n_kp_per_patch=c['n_kp_per_patch'], patch_size=c['patch_size'], anchor_s=c['anchor_s'],
        n_kp_enc=c['n_kp_enc'], n_kp_prior=c['n_kp_prior'], pad_mode=c['pad_mode'], dropout=c['dropout'],
        features_dist=c.get('features_dist', 'gauss'), learned_feature_dim=c['learned_feature_dim'],
        learned_bg_feature_dim=c.get('learned_bg_feature_dim', c['learned_feature_dim']),
        n_fg_categories=c.get('n_fg_categories', 8), n_fg_classes=c.get('n_fg_classes', 4),
        n_bg_categories=c.get('n_bg_categories', 4), n_bg_classes=c.get('n_bg_classes', 4),
        scale_std=c['scale_std'], offset_std=c['offset_std'], obj_on_alpha=c['obj_on_alpha'],
        obj_on_beta=c['obj_on_beta'], obj_res_from_fc=c['obj_res_from_fc'],
        obj_ch_mult_prior=c.get('obj_ch_mult_prior', c['obj_ch_mult']), obj_ch_mult=c['obj_ch_mult'],
        obj_base_ch=c['obj_base_ch'], obj_final_cnn_ch=c['obj_final_cnn_ch'], bg_res_from_fc=c['bg_res_from_fc'],
        bg_ch_mult=c['bg_ch_mult'], bg_base_ch=c['bg_base_ch'], bg_final_cnn_ch=c['bg_final_cnn_ch'],
        use_resblock=c['use_resblock'], num_res_blocks=c['num_res_blocks'],
        cnn_mid_blocks=c.get('cnn_mid_blocks', False), mlp_hidden_dim=c.get('mlp_hidden_dim', 256),
        pint_enc_layers=c['pint_enc_layers'], pint_enc_heads=c['pint_enc_heads'], timestep_horizon=th,
        n_static_frames=c['num_static_frames'], predict_delta=c['predict_delta'], context_dim=c['context_dim'],
        ctx_dist=c.get('context_dist', 'gauss'), n_ctx_categories=c.get('n_ctx_categories', 8),
        n_ctx_classes=c.get('n_ctx_classes', 4), ctx_pool_mode=c.get('ctx_pool_mode', 'none'),
        pint_dyn_layers=c['pint_dyn_layers'], pint_dyn_heads=c['pint_dyn_heads'], pint_dim=c['pint_dim'],
        pint_ctx_layers=c['pint_ctx_layers'], pint_ctx_heads=c['pint_ctx_heads'],
        action_condition=c.get('action_condition', False), action_dim=c.get('action_dim', 0),
        null_action_embed=c.get('null_action_embed', False),
        random_action_condition=c.get('random_action_condition', False),
        random_action_dim=c.get('random_action_dim', 0), language_condition=c.get('language_condition', False),
        language_embed_dim=c.get('language_embed_dim', 0), language_max_len=c.get('language_max_len', 32),
        img_goal_condition=c.get('image_goal_condition', False),
        obj_reg_power=c.get('obj_reg_power', 2.0))


def load_into(model, ckpt, device='cpu'):
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    model.eval()
    return model


def get_batch(c, task, batch_size=10, mode='valid'):
    """한 태스크의 검증 배치 (x, actions)를 돌려준다. 모든 체크포인트에 동일 배치를 쓴다."""
    from datasets.get_dataset import get_video_dataset

    th = c['timestep_horizon']
    ds = get_video_dataset('ogbench', c['root'], seq_len=th + 1, mode=mode,
                           image_size=c['image_size'], tasks=[task])
    b = next(iter(DataLoader(ds, shuffle=False, batch_size=batch_size, num_workers=0)))
    return b[0][:, :th + 1], b[1][:, :th + 1]


def get_batches(c, tasks, batch_size=10, mode='valid'):
    return {t: get_batch(c, t, batch_size=batch_size, mode=mode) for t in tasks}
