"""642차원 특징 npz 에서 top-K 변형을 만든다.

인코더를 다시 돌리지 않고 K 를 바꿀 수 있다. 선택 규칙은 LPWMEncoder._forward 의
top_k 경로와 동일하며 (obj_on 상위 K 개를 고른 뒤 원래 슬롯 순서로 정렬),
두 구현이 비트 단위로 일치함을 확인했다.

    python fql_bridge/derive_topk.py --src-dir <642차원 디렉터리> --out-root <출력 루트> --ks 1 2 3 4 8 16
"""
import argparse, os, shutil
import numpy as np

N_PARTICLES, ATTR = 64, 10
CARRY = ['actions', 'terminals', 'qpos', 'qvel', 'button_states', 'lpwm_ckpt']

p = argparse.ArgumentParser()
p.add_argument('--src-dir', required=True, help='top_k 없이 인코딩한 642차원 npz 디렉터리')
p.add_argument('--out-root', required=True, help='<out-root>/k<K>/ 에 결과를 쓴다')
p.add_argument('--ks', type=int, nargs='+', required=True)
a = p.parse_args()

srcs = sorted(f for f in os.listdir(a.src_dir) if f.endswith('.npz'))
assert srcs, f'npz 없음: {a.src_dir}'

for k in a.ks:
    out = os.path.join(a.out_root, f'k{k}')
    os.makedirs(out, exist_ok=True)
    for fn in srcs:
        d = np.load(os.path.join(a.src_dir, fn), mmap_mode='r')
        obs = np.asarray(d['observations'])
        n = len(obs)
        assert obs.shape[1] == N_PARTICLES * ATTR + 2, f'642차원이 아님: {obs.shape}'
        P = obs[:, :N_PARTICLES * ATTR].reshape(n, N_PARTICLES, ATTR)
        bg = obs[:, N_PARTICLES * ATTR:]
        on = P[:, :, 5]
        idx = np.sort(np.argsort(-on, axis=1)[:, :k], axis=1)          # obj_on 상위 k -> 슬롯 순
        sel = np.take_along_axis(P, idx[:, :, None], axis=1).reshape(n, -1)
        res = {'observations': np.concatenate([sel, bg], 1).astype(np.float32)}
        for key in CARRY:
            if key in d.files:
                res[key] = np.asarray(d[key])
        res['lpwm_top_k'] = np.array(k)
        np.savez(os.path.join(out, fn), **res)
        print(f'  k={k:>2}  {fn:44s} -> {res["observations"].shape}', flush=True)
print('완료')
