"""OGBench 이미지 데이터셋을 LPWM 특징 데이터셋으로 변환한다 (FQL 1단계용).

observations 만 (N,64,64,3) uint8 -> (N,642) float32 로 바꾸고
actions / terminals / qpos / qvel 은 그대로 옮긴다.
(qpos 는 ogbench 의 relabel_dataset 이 보상을 계산할 때 쓰므로 반드시 필요하다.)

particle/bg 특징이 프레임 독립임을 확인했으므로 (fql_bridge/lpwm_encoder.py 주석 참고)
슬라이딩 윈도우 없이 W장씩 묶어 인코딩한다.

    python fql_bridge/encode_dataset.py --ckpt <ckpt> --src <in.npz> --dst <out.npz>
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lpwm_encoder import LPWMEncoder  # noqa: E402

CARRY = ['actions', 'terminals', 'qpos', 'qvel', 'button_states']

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--config', default=None)
p.add_argument('--src', required=True)
p.add_argument('--dst', required=True)
p.add_argument('--batch-windows', type=int, default=128)
p.add_argument('--chunk', type=int, default=32768, help='한 번에 메모리로 올릴 프레임 수')
p.add_argument('--max-frames', type=int, default=None,
               help='앞에서부터 N 프레임만 사용 (태스크 간 데이터 규모를 맞출 때)')
p.add_argument('--top-k', type=int, default=None,
               help='상위 K개 particle만 관측으로 사용 (미지정시 64개 전부)')
p.add_argument('--select-by', choices=['obj_on', 'variance'], default='obj_on',
               help="top-k 선택 기준: 'obj_on'(상위 obj_on) 또는 'variance'(최소 z_base_var, decoder와 동일 기준)")
p.add_argument('--save-variance', action='store_true',
               help="top_k=None일 때 64개 전부의 variance(z_base_var 합)도 'variance' 키로 같이 저장 "
                    "-> 나중에 derive_topk_v2.py로 재인코딩 없이 obj_on/variance 둘 다 뽑을 수 있다")
a = p.parse_args()

enc = LPWMEncoder(a.ckpt, a.config, top_k=a.top_k, select_by=a.select_by)
src = np.load(a.src, mmap_mode='r')
n = len(src['observations'])
if a.max_frames is not None:
    n = min(n, a.max_frames)
assert n % enc.W == 0 or True
feats = np.empty((n, enc.feat_dim), np.float32)
want_var = a.save_variance and a.top_k is None
var_arr = np.empty((n, 64), np.float32) if want_var else None

print(f'src={a.src}  frames={n}  W={enc.W}  top_k={a.top_k}  select_by={a.select_by}  '
      f'feat_dim={enc.feat_dim}  save_variance={want_var}  ckpt={os.path.basename(a.ckpt)}', flush=True)
t0 = time.time()
chunk = (a.chunk // enc.W) * enc.W                    # W의 배수로 맞춰 경계에서 패딩이 안 생기게
for i in range(0, n, chunk):
    j = min(i + chunk, n)
    obs_chunk = np.asarray(src['observations'][i:j])
    if want_var:
        feats[i:j], var_arr[i:j] = enc.encode_frames(obs_chunk, a.batch_windows, want_variance=True)
    else:
        feats[i:j] = enc.encode_frames(obs_chunk, a.batch_windows)
    el = time.time() - t0
    print(f'  {j:8d}/{n}  {j/el:7.0f} fps  경과 {el/60:6.1f}분  남은 {(n-j)/(j/el)/60:6.1f}분', flush=True)

out = {'observations': feats}
if want_var:
    out['variance'] = var_arr
for k in CARRY:
    if k in src.files:
        out[k] = np.asarray(src[k])[:n]
out['lpwm_ckpt'] = np.array(a.ckpt)
out['lpwm_top_k'] = np.array(-1 if a.top_k is None else a.top_k)
out['lpwm_select_by'] = np.array(a.select_by)
os.makedirs(os.path.dirname(a.dst), exist_ok=True)
np.savez(a.dst, **out)
sz = os.path.getsize(a.dst) / 2 ** 30
print(f'saved {a.dst}  {sz:.2f} GiB  keys={list(out)}  총 {(time.time()-t0)/60:.1f}분', flush=True)
