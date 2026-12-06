import os
import platform

import json
import random
import time
from functools import partial

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import Dataset, ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('dataset_dir', None, 'Directory holding the dataset npz (otherwise OGBench downloads it).')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 0, 'Number of online steps.')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 1000000, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_integer('eval_seed', None, 'Fixed, paired environment/action seeds for evaluation.')
flags.DEFINE_bool('eval_at_start', False, 'Evaluate at step 1 (off for paper runs).')
flags.DEFINE_bool('eval_seed_per_checkpoint', True,
                  'If True, checkpoint at step i uses episode seeds eval_seed + (i // eval_interval) * 1000 + j: the same episodes '
                  'for every method/seed at a given step, different episodes across steps.')
flags.DEFINE_integer('diagnostic_seed', None, 'Fixed validation sample and action probes; None disables diagnostics.')

flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')
flags.DEFINE_integer('balanced_sampling', 0, 'Whether to use balanced sampling for online fine-tuning.')

# LPWM (Latent Particle World Model) 인코더를 시각 관측 표현으로 쓰는 경로.
# 두 플래그가 모두 주어지면 impala_small 대신 얼려둔 LPWM 특징을 관측으로 쓴다.
flags.DEFINE_string('lpwm_ckpt', None, 'LPWM checkpoint path (.pth).')
flags.DEFINE_string('lpwm_feats', None, 'Directory of precomputed LPWM feature datasets.')
flags.DEFINE_string('lpwm_config', None, 'LPWM hparams.json (default: <run>/hparams.json).')
flags.DEFINE_integer('lpwm_top_k', None, 'Keep only the top-K particles (default: all 64).')
flags.DEFINE_enum('lpwm_mask', 'none', ['none', 'learned_constant'],
                  'Apply the same learned particle attribute mask to raw offline and live observations.')
flags.DEFINE_bool('lpwm_align', False, 'Select top-K slots once per frame stack (by the current frame) '
                  'and gather the same slots from every stacked frame. --lpwm_feats must be full-64.')
flags.DEFINE_string('lpwm_select_by', 'obj_on', "top-K selection rule: 'obj_on' or 'variance' "
                    "(must match how --lpwm_feats was derived, e.g. via derive_topk_v2.py).")
flags.DEFINE_enum('lpwm_motion', 'raw', ['raw', 'gated', 'gated_norm'],
                  'particle_attn_motion only: slot-difference variant (gated = obj_on_{f-1}*obj_on_f gate, '
                  'gated_norm = gated / per-attribute std from the training set).')
flags.DEFINE_bool('lpwm_motion_appearance', False,
                  'particle_attn_motion only: also add appearance-feature differences (ablation). '
                  'Default uses x, y, scale, depth differences + delta obj_on.')

config_flags.DEFINE_config_file('agent', 'agents/fql.py', lock_config=False)


def main(_):
    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    setup_wandb(project='fql', group=FLAGS.run_group, name=exp_name)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Make environment and datasets.
    config = FLAGS.agent
    attribute_mask = None
    if FLAGS.lpwm_mask != 'none':
        assert FLAGS.lpwm_ckpt is not None, 'Particle masking requires an LPWM checkpoint.'
        from utils.particle_masking import ParticleAttributeMask
        attribute_mask = ParticleAttributeMask.from_checkpoint(FLAGS.lpwm_ckpt)
        with open(os.path.join(FLAGS.save_dir, 'particle_mask.json'), 'w') as f:
            from dataclasses import asdict
            json.dump(asdict(attribute_mask), f, indent=2)
    if FLAGS.lpwm_ckpt is not None:
        assert FLAGS.lpwm_feats is not None, '--lpwm_feats 도 함께 지정해야 한다.'
        assert FLAGS.p_aug is None, 'p_aug 는 이미지 전용이라 LPWM 벡터 관측에는 적용되지 않는다.'
        assert config['encoder'] in (None, 'particle_set', 'particle_attn', 'particle_attn_motion'), \
            'LPWM 을 쓸 때 agent.encoder 는 비워두거나 particle_set/particle_attn(_motion) 이어야 한다 (이미지 인코더는 쓸 수 없음).'
        # 슬롯 차분은 세 프레임이 같은 원래 슬롯을 가리킬 때만 의미가 있다.
        assert config['encoder'] != 'particle_attn_motion' or FLAGS.lpwm_align, \
            'particle_attn_motion 은 --lpwm_align (full-64 특징 + aligned_topk) 과 함께 써야 한다.'
        from envs.lpwm_utils import make_lpwm_env_and_datasets

        env, eval_env, train_dataset, val_dataset = make_lpwm_env_and_datasets(
            FLAGS.env_name, FLAGS.lpwm_feats, FLAGS.lpwm_ckpt,
            config=FLAGS.lpwm_config, frame_stack=FLAGS.frame_stack, top_k=FLAGS.lpwm_top_k,
            select_by=FLAGS.lpwm_select_by, align=FLAGS.lpwm_align, attribute_mask=attribute_mask)
    else:
        env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
            FLAGS.env_name, frame_stack=FLAGS.frame_stack, dataset_dir=FLAGS.dataset_dir)
    if FLAGS.video_episodes > 0:
        assert 'singletask' in FLAGS.env_name, 'Rendering is currently only supported for OGBench environments.'
    if FLAGS.online_steps > 0:
        assert 'visual' not in FLAGS.env_name, 'Online fine-tuning is currently not supported for visual environments.'

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up datasets.
    train_dataset = Dataset.create(**train_dataset)
    if FLAGS.balanced_sampling:
        # Create a separate replay buffer so that we can sample from both the training dataset and the replay buffer.
        example_transition = {k: v[0] for k, v in train_dataset.items()}
        replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
    else:
        # Use the training dataset as the replay buffer.
        train_dataset = ReplayBuffer.create_from_initial_dataset(
            dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
        )
        replay_buffer = train_dataset
    # Set p_aug and frame_stack.
    for dataset in [train_dataset, val_dataset, replay_buffer]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack
            if FLAGS.lpwm_align or attribute_mask is not None:
                from envs.lpwm_utils import transform_particle_stack
                dataset.obs_transform = partial(
                    transform_particle_stack, n_stack=FLAGS.frame_stack or 1,
                    align_k=FLAGS.lpwm_top_k if FLAGS.lpwm_align else None, attribute_mask=attribute_mask)
            if config['agent_name'] == 'rebrac':
                dataset.return_next_actions = True

    if config['encoder'] == 'particle_attn_motion':
        # motion 변형은 encoder 필드로 정해지므로, 같은 이름의 등록 항목을 플래그대로 채운 partial 로 바꾼다.
        from utils.encoders import APPEARANCE_ATTRS, EXPLICIT_ATTRS, ParticleAttnEncoder, encoder_modules

        attrs = EXPLICIT_ATTRS + (APPEARANCE_ATTRS if FLAGS.lpwm_motion_appearance else ())
        motion_std = None
        if FLAGS.lpwm_motion == 'gated_norm':
            from envs.lpwm_utils import motion_norm_stats

            std, mean, n_pairs = motion_norm_stats(train_dataset, attrs, FLAGS.frame_stack)
            motion_std = tuple(float(s) for s in std)
            with open(os.path.join(FLAGS.save_dir, 'motion_stats.json'), 'w') as f:
                json.dump(dict(attrs=list(attrs), std=list(motion_std), mean=[float(m) for m in mean],
                               n_pairs=n_pairs), f)
            print(f'motion gated_norm std {np.round(std, 5).tolist()} (n_pairs={n_pairs})')
        encoder_modules['particle_attn_motion'] = partial(
            ParticleAttnEncoder, use_motion=True, motion_attrs=attrs,
            motion_gate=FLAGS.lpwm_motion in ('gated', 'gated_norm'), motion_std=motion_std)

    # Create agent.
    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    diagnostic_logger = None
    diagnostic_batch = None
    if FLAGS.diagnostic_seed is not None:
        if config['agent_name'] != 'fql' or val_dataset is None:
            raise ValueError('Fixed critic diagnostics require FQL and a validation dataset.')
        from utils.critic_diagnostics import make_fixed_diagnostic_batch, critic_diagnostics
        diagnostic_batch = make_fixed_diagnostic_batch(val_dataset, batch_size=256, seed=FLAGS.diagnostic_seed)
        diagnostic_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'diagnostics.csv'))
    first_time = time.time()
    last_time = time.time()

    step = 0
    done = True
    expl_metrics = dict()
    online_rng = jax.random.PRNGKey(FLAGS.seed)
    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + FLAGS.online_steps + 1), smoothing=0.1, dynamic_ncols=True):
        if i <= FLAGS.offline_steps:
            # Offline RL.
            batch = train_dataset.sample(config['batch_size'])

            if config['agent_name'] == 'rebrac':
                agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0))
            else:
                agent, update_info = agent.update(batch)
        else:
            # Online fine-tuning.
            online_rng, key = jax.random.split(online_rng)

            if done:
                step = 0
                ob, _ = env.reset()

            action = agent.sample_actions(observations=ob, temperature=1, seed=key)
            action = np.array(action)

            next_ob, reward, terminated, truncated, info = env.step(action.copy())
            done = terminated or truncated

            if 'antmaze' in FLAGS.env_name and (
                'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
            ):
                # Adjust reward for D4RL antmaze.
                reward = reward - 1.0

            replay_buffer.add_transition(
                dict(
                    observations=ob,
                    actions=action,
                    rewards=reward,
                    terminals=float(done),
                    masks=1.0 - terminated,
                    next_observations=next_ob,
                )
            )
            ob = next_ob

            if done:
                expl_metrics = {f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()}

            step += 1

            # Update agent.
            if FLAGS.balanced_sampling:
                # Half-and-half sampling from the training dataset and the replay buffer.
                dataset_batch = train_dataset.sample(config['batch_size'] // 2)
                replay_batch = replay_buffer.sample(config['batch_size'] // 2)
                batch = {k: np.concatenate([dataset_batch[k], replay_batch[k]], axis=0) for k in dataset_batch}
            else:
                batch = replay_buffer.sample(config['batch_size'])

            if config['agent_name'] == 'rebrac':
                agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0))
            else:
                agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = val_dataset.sample(config['batch_size'])
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(expl_metrics)
            last_time = time.time()
            if FLAGS.diagnostic_seed is not None:
                invalid = [k for k, value in train_metrics.items() if not np.isfinite(np.asarray(value)).all()]
                if invalid:
                    raise FloatingPointError(f'Nonfinite training/validation metrics at step {i}: {invalid}')
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)
            if diagnostic_logger is not None:
                diagnostic_logger.log(critic_diagnostics(agent, diagnostic_batch, seed=FLAGS.diagnostic_seed), step=i)

        # Save agent before the (long) evaluation so a crash during evaluation never loses the checkpoint.
        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

        # Evaluate agent.
        if FLAGS.eval_interval != 0 and ((i == 1 and FLAGS.eval_at_start) or i % FLAGS.eval_interval == 0):
            step_eval_seed = FLAGS.eval_seed
            if FLAGS.eval_seed is not None and FLAGS.eval_seed_per_checkpoint:
                step_eval_seed = FLAGS.eval_seed + (i // FLAGS.eval_interval) * 1000
            renders = []
            eval_metrics = {}
            eval_info, trajs, cur_renders = evaluate(
                agent=agent,
                env=eval_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
                eval_seed=step_eval_seed,
            )
            renders.extend(cur_renders)
            for k, v in eval_info.items():
                eval_metrics[f'evaluation/{k}'] = v

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video
                # wandb 를 끄고 돌리는 경우가 많아 렌더 결과를 디스크에도 남긴다.
                try:
                    import imageio
                    for vi, r in enumerate(renders):
                        imageio.mimsave(os.path.join(FLAGS.save_dir, f'eval_{i}_ep{vi}.mp4'),
                                        list(r), fps=20)
                except Exception as e:
                    print(f'[video] 저장 실패: {type(e).__name__}: {e}', flush=True)

            eval_metrics['evaluation/episode_seed_base'] = -1 if step_eval_seed is None else step_eval_seed
            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

    train_logger.close()
    eval_logger.close()
    if diagnostic_logger is not None:
        diagnostic_logger.close()


if __name__ == '__main__':
    app.run(main)
