"""LPWM 인코더를 FQL 관측 추출기로 감싼 것.

precompute(오프라인 데이터 인코딩)와 eval-time 환경 래퍼가 이 클래스를 공유한다.

특징 구성 (한 프레임):
    particles  64 x (xy 2 + scale 2 + depth 1 + obj_on 1 + features 4) = 640
    bg                                                                 =   2
                                                                        ---
    stage-1 관측                                                          642
    context (stage-2 용, 선택)  65 x 7                                    455

측정으로 확인된 사실 (fql_bridge/README 참고):
  * particle/bg 는 action 과 무관하고 (diff 0.000e+00) 프레임 단위로 독립이다.
    -> 아무 프레임이나 W개씩 묶어 인코딩해도 결과가 동일하다.
  * context 는 action[t] 에 의존하므로 정책 관측으로 쓰려면 한 칸 밀어야 한다.
"""
import contextlib
import os
import sys
import types

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# LPWM 과 FQL 은 둘 다 최상위 `utils` 패키지를 갖고 있다. 게다가 LPWM 쪽은
# __init__.py 가 없는 namespace 패키지라, 파이썬이 sys.path 순서와 무관하게
# 일반 패키지인 FQL 쪽 utils 를 먼저 고른다. 경로 조작만으로는 못 피하므로
# import 하는 동안만 `utils` 를 LPWM 디렉터리로 직접 가리키게 만든다.
_CLASH = ('utils', 'models', 'modules', 'datasets', 'common')


@contextlib.contextmanager
def _lpwm_import_scope():
    saved_path = sys.path[:]
    saved_mods = {k: sys.modules.pop(k) for k in list(sys.modules)
                  if k.split('.')[0] in _CLASH}
    sys.path.insert(0, os.path.join(REPO, 'eval', 'analysis'))
    sys.path.insert(0, REPO)
    pkg = types.ModuleType('utils')
    pkg.__path__ = [os.path.join(REPO, 'utils')]
    sys.modules['utils'] = pkg
    try:
        yield
    finally:
        for k in [k for k in sys.modules if k.split('.')[0] in _CLASH]:
            del sys.modules[k]           # 이미 만들어진 객체는 참조로 살아있다
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path

N_PARTICLES = 64
ATTR_DIM = 10                         # xy 2 + scale 2 + depth 1 + obj_on 1 + features 4
PARTICLE_DIM = N_PARTICLES * ATTR_DIM  # 640
BG_DIM = 2
FEAT_DIM = PARTICLE_DIM + BG_DIM      # 642
CTX_DIM = 455


def feat_dim_for(top_k):
    """top_k 개 particle 만 남길 때의 관측 차원. top_k=None 이면 전체 64개."""
    k = N_PARTICLES if top_k is None else top_k
    return k * ATTR_DIM + BG_DIM


class LPWMEncoder:
    def __init__(self, ckpt, config=None, device='cuda', top_k=None, select_by='obj_on'):
        # top_k: 상위 k 개 particle 만 관측으로 내보낸다 (None 이면 64개 전부).
        #   측정 근거 — cube-double BC 오차: 64개 0.185 / 8개 0.084 / 4개 0.070 / 3개 0.065.
        #   활성 particle 이 프레임당 평균 3.09개뿐이라, 나머지 슬롯은 학습 신호가 닿지
        #   않은 값이 그대로 실려 MLP 에게 순수한 방해 입력이 된다.
        # select_by: 'obj_on'(상위 k개, 기존 방식) 또는 'variance'(z_base_var 합이 작은
        #   순 k개 — decoder가 reconstruction에 실제로 쓰는 것과 동일한 기준).
        assert select_by in ('obj_on', 'variance')
        self.top_k = top_k
        self.select_by = select_by
        config = config or os.path.join(os.path.dirname(os.path.dirname(ckpt)), 'hparams.json')
        with _lpwm_import_scope():
            from common import build, load_cfg
            self.cfg = load_cfg(config)
            model = build(self.cfg)
        self.W = self.cfg['timestep_horizon'] + 1
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=False))
        self.model.eval()
        self.ckpt = ckpt
        self.feat_dim = feat_dim_for(top_k)

    def _forward(self, win_u8, actions=None):
        """win_u8: [B, W, 64, 64, 3] uint8 -> (P [B,W,642 or k*10+2], C [B,W,455], VAR [B,W,64])

        VAR은 top_k 적용 '전' 64개 전부에 대한 z_base_var 합(선택 기준 그 자체)이다.
        top_k=None으로 인코딩해두면 이 VAR을 같이 저장해서, 나중에 obj_on/variance 중
        어느 기준으로 줄일지를 재인코딩 없이 고를 수 있다 (derive_topk 류와 동일한 목적).
        """
        x = torch.from_numpy(np.ascontiguousarray(win_u8)).to(self.device)
        x = x.float().div_(255).permute(0, 1, 4, 2, 3).contiguous()
        a = None if actions is None else torch.from_numpy(np.ascontiguousarray(actions)).to(self.device).float()
        with torch.no_grad():
            # encode_all 은 디코더를 건너뛴다. 필요한 7개 키의 값이 전체 forward 와
            # 비트 단위로 동일함을 확인했고 (maxdiff 0.000e+00), 1.9배 빠르다.
            o = self.model.encode_all(x, deterministic=True, actions=a)
        b = x.shape[0]
        p = torch.cat([o['mu_tot'], o['mu_scale'], o['mu_depth'], o['obj_on'], o['mu_features']], -1)
        p = p.reshape(b, self.W, N_PARTICLES, ATTR_DIM)
        var_full = o['z_base_var'].sum(-1).reshape(b, self.W, N_PARTICLES)
        if self.top_k is not None:
            # 슬롯은 8x8 패치에 앵커돼 있어 인덱스 자체가 거친 공간 좌표 역할을 하므로,
            # 고르고 나서 원래 슬롯 순서로 되돌려 배치한다 (프레임 간 배치 일관성).
            if self.select_by == 'obj_on':
                score = p[..., 5]
                idx = score.argsort(dim=-1, descending=True)[..., :self.top_k]  # 상위 obj_on
            else:
                idx = var_full.argsort(dim=-1, descending=False)[..., :self.top_k]  # 최소 variance
            idx, _ = idx.sort(dim=-1)
            p = p.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, ATTR_DIM))
        p = p.reshape(b, self.W, -1)
        p = torch.cat([p, o['mu_bg_features'].reshape(b, self.W, -1)], -1)
        c = o['mu_context'].reshape(b, self.W, -1)
        return p, c, var_full

    @torch.no_grad()
    def encode_frames(self, frames_u8, batch_windows=64, want_variance=False):
        """프레임들을 독립적으로 인코딩한다. [N, 64,64,3] uint8 -> [N, feat_dim] float32
        (want_variance=True면 [N, 64] variance 배열도 같이 반환, top_k=None일 때만 의미 있음).

        particle/bg 가 프레임 독립이므로 W개씩 임의로 묶어도 무방하다 (검증 완료).
        """
        n = len(frames_u8)
        pad = (-n) % self.W
        if pad:
            frames_u8 = np.concatenate([frames_u8, np.repeat(frames_u8[-1:], pad, 0)])
        win = frames_u8.reshape(-1, self.W, *frames_u8.shape[1:])
        out = np.empty((len(win) * self.W, self.feat_dim), np.float32)
        var_out = np.empty((len(win) * self.W, N_PARTICLES), np.float32) if want_variance else None
        for i in range(0, len(win), batch_windows):
            p, _, var_full = self._forward(win[i:i + batch_windows])
            lo, hi = i * self.W, (i + len(p)) * self.W
            out[lo:hi] = p.reshape(-1, self.feat_dim).cpu().numpy()
            if want_variance:
                var_out[lo:hi] = var_full.reshape(-1, N_PARTICLES).cpu().numpy()
        if want_variance:
            return out[:n], var_out[:n]
        return out[:n]

    @torch.no_grad()
    def encode_single(self, frame_u8):
        """eval 루프용. [64,64,3] uint8 -> [642] float32. 같은 프레임 W장을 넣는다."""
        win = np.repeat(frame_u8[None], self.W, 0)[None]
        p, _, _ = self._forward(win)
        return p[0, -1].cpu().numpy()
