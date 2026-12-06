"""데이터의 앞 N episode 만 잘라 새 파일로 저장한다 (원본은 바꾸지 않는다). -val 파일은 그대로 복사한다.

논문의 주 비교는 모든 task 에서 앞 1000 episode (1,001,000 frame) 로 FQL 을 학습했다.
OGBench 의 cube-triple (3000 episode) 과 cube-quadruple (5000 episode) 만 잘라야 하고, 나머지 4개는 원래 1000 episode 다.
이미지 데이터 (CNN 용) 와 particle 특징 (LPWM 용) 모두 같은 방식으로 자른다.
(실험 때 쓴 slice_data.py 를 파일 경로를 인자로 받도록 일반화한 것이다.)

    python scripts/04_slice_first1000.py --src-dir $DATA/ogbench_official --dst-dir $DATA/ogbench_first1000 --name visual-cube-triple-play-v0
    python scripts/04_slice_first1000.py --src-dir $DATA/feats/full64    --dst-dir $DATA/feats/full64_first1000 --name visual-cube-triple-play-v0
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--src-dir', required=True)
p.add_argument('--dst-dir', required=True)
p.add_argument('--name', required=True, help='예: visual-cube-triple-play-v0')
p.add_argument('--episodes', type=int, default=1000)
a = p.parse_args()

src, dst = Path(a.src_dir), Path(a.dst_dir)
dst.mkdir(parents=True, exist_ok=True)
out_path = dst / f'{a.name}.npz'
assert not out_path.exists(), f'이미 있음 (덮어쓰지 않음): {out_path}'

z = np.load(src / f'{a.name}.npz')
term = z['terminals']
ends = np.nonzero(term)[0]
assert len(ends) >= a.episodes, (len(ends), a.episodes)
n = int(ends[a.episodes - 1]) + 1  # 앞 N episode 의 마지막 frame 까지
print(f'frames {len(term)} episodes {len(ends)} -> keep {n} frames', flush=True)
out = {}
for k in z.keys():
    v = z[k]  # 키마다 한 번만 읽는다 (이미지 원본은 수십 GB)
    out[k] = np.ascontiguousarray(v[:n]) if (v.ndim >= 1 and len(v) == len(term)) else v
    print(k, v.shape, '->', out[k].shape, flush=True)
    del v
assert int(out['terminals'].sum()) == a.episodes and out['terminals'][-1]
np.savez(out_path, **out)

z2 = np.load(out_path)  # 저장한 파일을 다시 읽어 확인
for k in out:
    assert np.array_equal(z2[k], out[k]), k
val = src / f'{a.name}-val.npz'
if val.exists():
    shutil.copy2(val, dst / val.name)
print('saved', out_path)
