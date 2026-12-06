"""
Converts raw OGBench npz datasets (flat 'observations'/'actions'/'terminals' arrays,
as downloaded via ogbench.download_datasets) into the per-episode PNG + per-frame
metadata format expected by datasets/ogbench_ds.py's OGBenchDataset:

    <OUT_DIR>/<task>/<train|valid>/<episode_idx>/<frame_idx>.png
    <OUT_DIR>/<task>/<train|valid>/<episode_idx>/metadata_<frame_idx>.pt

Processes one task/split at a time to keep peak memory bounded to a single npz
file's decompressed size (a 1M-frame 64x64 split is ~12.3GB).

Defaults reproduce the original behaviour (ogbench_raw -> ogbench_lpwm, all 6 tasks).
Paths/tasks are overridable so that a second corpus can be built side by side without
touching an existing one, e.g. the official 1M-frame downloads:

    python datasets/ogbench_preparation.py \
        --raw-dir /disk3/intern2/ogbench_official \
        --out-dir /disk3/intern2/ogbench_lpwm_official \
        --tasks scene cube-double

An already-populated <out>/<task>/<split> directory is skipped unless --overwrite is
passed, so a re-run never silently mixes two datasets in one folder.
"""
import argparse
import os
import os.path as osp
import shutil
import time
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

DEFAULT_RAW_DIR = '/disk3/intern2/ogbench_raw'
DEFAULT_OUT_DIR = '/disk3/intern2/ogbench_lpwm'
DEFAULT_WORKERS = 32

# LPWM task folder name -> OGBench dataset name
TASKS = {
    'scene': 'visual-scene-play-v0',
    'puzzle-3x3': 'visual-puzzle-3x3-play-v0',
    'puzzle-4x4': 'visual-puzzle-4x4-play-v0',
    'cube-double': 'visual-cube-double-play-v0',
    'cube-triple': 'visual-cube-triple-play-v0',
    'cube-quadruple': 'visual-cube-quadruple-play-v0',
}

# (npz filename suffix, LPWM split folder name)
SPLITS = [('', 'train'), ('-val', 'valid')]


def _write_episode(args):
    obs, act, term, out_dir = args
    os.makedirs(out_dir, exist_ok=True)
    for i in range(len(obs)):
        Image.fromarray(obs[i]).save(osp.join(out_dir, f'{i:04d}.png'))
        torch.save(
            {'actions': torch.from_numpy(act[i]).float(), 'terminals': bool(term[i] > 0.5)},
            osp.join(out_dir, f'metadata_{i:04d}.pt'),
        )


def episode_slices(terminals):
    """Split flat transition arrays into per-episode slices using the terminal flag."""
    slices = []
    ep_start = 0
    n = len(terminals)
    for i in range(n):
        if terminals[i] > 0.5:
            slices.append(slice(ep_start, i + 1))
            ep_start = i + 1
    if ep_start < n:
        slices.append(slice(ep_start, n))
    return slices


def convert_split(npz_path, out_split_dir, workers):
    print(f'[convert] loading {npz_path} ...', flush=True)
    t0 = time.time()
    data = np.load(npz_path)
    observations = data['observations']  # [N, H, W, C] uint8
    actions = data['actions'].astype(np.float32)  # [N, action_dim]
    terminals = data['terminals'].astype(np.float32)  # [N]

    slices = episode_slices(terminals)
    print(f'[convert] {len(terminals):,} frames -> {len(slices)} episodes '
          f'(load {time.time() - t0:.0f}s)', flush=True)

    jobs = [
        (observations[s], actions[s], terminals[s], osp.join(out_split_dir, f'{ep_idx:05d}'))
        for ep_idx, s in enumerate(slices)
    ]

    os.makedirs(out_split_dir, exist_ok=True)
    desc = f'{osp.basename(osp.dirname(out_split_dir))}/{osp.basename(out_split_dir)}'
    with Pool(workers) as pool:
        list(tqdm(pool.imap_unordered(_write_episode, jobs), total=len(jobs), desc=desc))

    del data, observations, actions, terminals, jobs
    return len(slices)


def main():
    p = argparse.ArgumentParser(description='OGBench npz -> LPWM per-episode PNG/metadata')
    p.add_argument('--raw-dir', default=DEFAULT_RAW_DIR, help='directory holding the source .npz files')
    p.add_argument('--out-dir', default=DEFAULT_OUT_DIR, help='destination root for the LPWM-format corpus')
    p.add_argument('--tasks', nargs='+', default=list(TASKS), choices=list(TASKS),
                   help='which task folders to build (default: all six)')
    p.add_argument('--splits', nargs='+', default=['train', 'valid'], choices=['train', 'valid'])
    p.add_argument('--workers', type=int, default=DEFAULT_WORKERS)
    p.add_argument('--overwrite', action='store_true',
                   help='delete and rebuild a split directory that already has content')
    args = p.parse_args()

    print(f'raw={args.raw_dir}\nout={args.out_dir}\ntasks={args.tasks}  splits={args.splits}  '
          f'workers={args.workers}  overwrite={args.overwrite}\n', flush=True)

    t_all = time.time()
    for task_folder in args.tasks:
        ogbench_name = TASKS[task_folder]
        for suffix, split_name in SPLITS:
            if split_name not in args.splits:
                continue
            npz_path = osp.join(args.raw_dir, f'{ogbench_name}{suffix}.npz')
            if not osp.exists(npz_path):
                print(f'[skip] missing {npz_path}', flush=True)
                continue
            out_split_dir = osp.join(args.out_dir, task_folder, split_name)
            if osp.isdir(out_split_dir) and len(os.listdir(out_split_dir)) > 0:
                if not args.overwrite:
                    print(f'[skip] already populated (pass --overwrite to rebuild): {out_split_dir}',
                          flush=True)
                    continue
                print(f'[overwrite] removing {out_split_dir}', flush=True)
                shutil.rmtree(out_split_dir)
            n_ep = convert_split(npz_path, out_split_dir, args.workers)
            n_written = len(os.listdir(out_split_dir))
            status = 'OK' if n_written == n_ep else f'MISMATCH (expected {n_ep})'
            print(f'[done] {out_split_dir}: {n_written} episodes  {status}', flush=True)

    print(f'\n총 {(time.time() - t_all) / 60:.1f}분', flush=True)


if __name__ == '__main__':
    main()
