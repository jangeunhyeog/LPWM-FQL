"""Fixed held-out diagnostics; these functions never update the agent or training RNG.

Q statistics use the ensemble mean, as does FQL's actor objective. Low mean Q is
not evidence of a constant critic: inspect spread across states at a fixed zero
action, differences between actions at each state, and action gradients together.
"""

import jax
import jax.numpy as jnp
import numpy as np


MAX_DIAGNOSTIC_BATCH_SIZE = 256


def make_fixed_diagnostic_batch(dataset, batch_size=256, seed=0):
    """Take a reproducible uniform subset without consuming global NumPy RNG.

    Call once on the validation Dataset after configuring frame stacking and
    observation transforms. This applies Dataset.sample's episode-aware frame
    stacking and observation transform, without random image augmentation.
    Plain array dictionaries are also accepted. Sparse reward classes may be
    absent, which is why the returned diagnostic metrics include class counts.
    """
    if not 1 <= batch_size <= MAX_DIAGNOSTIC_BATCH_SIZE:
        raise ValueError(f'batch_size must be between 1 and {MAX_DIAGNOSTIC_BATCH_SIZE}')
    size = getattr(dataset, 'size', len(dataset['actions']))
    if size < 1:
        raise ValueError('The diagnostic dataset is empty')
    idxs = np.random.default_rng(seed).choice(size, size=min(batch_size, size), replace=False)
    sampled = {key: dataset[key][idxs] for key in ('observations', 'actions', 'rewards')}
    frame_stack = getattr(dataset, 'frame_stack', None)
    if frame_stack is not None:
        initial_locs = dataset.initial_locs
        initial_state_idxs = initial_locs[np.searchsorted(initial_locs, idxs, side='right') - 1]
        sampled['observations'] = np.concatenate(
            [dataset['observations'][np.maximum(idxs - i, initial_state_idxs)]
             for i in reversed(range(frame_stack))], axis=-1
        )
    obs_transform = getattr(dataset, 'obs_transform', None)
    if obs_transform is not None:
        sampled['observations'] = obs_transform(sampled['observations'])
    return {key: np.array(sampled[key], copy=True) for key in ('observations', 'actions', 'rewards')}


@jax.jit
def _diagnostic_arrays(agent, observations, actions, rewards, key):
    shuffle_key, random_key, policy_key = jax.random.split(key, 3)
    critic_observations = agent.critic_inputs(observations)

    def ensemble_mean_q(candidate_actions):
        qs = agent.network.select('critic')(critic_observations, actions=candidate_actions)
        return qs.mean(axis=0)

    def q_sum_with_values(candidate_actions):
        qs = ensemble_mean_q(candidate_actions)
        return qs.sum(), qs

    # FQL encoders and heads operate independently on each batch row. A gradient
    # of the sum therefore gives per-row d(ensemble-mean Q)/da, without a 1/B
    # scaling factor and without constructing a full batch Jacobian.
    (_, q_data), grad_data = jax.value_and_grad(q_sum_with_values, has_aux=True)(actions)
    shuffled_actions = jax.random.permutation(shuffle_key, actions, axis=0)
    random_actions = jax.random.uniform(random_key, actions.shape, minval=-1.0, maxval=1.0)
    policy_actions = jnp.clip(agent.sample_actions(observations, seed=policy_key), -1.0, 1.0)
    q_shuffled = ensemble_mean_q(shuffled_actions)
    q_random = ensemble_mean_q(random_actions)
    (_, q_policy), grad_policy = jax.value_and_grad(q_sum_with_values, has_aux=True)(policy_actions)
    q_zero_action = ensemble_mean_q(jnp.zeros_like(actions))
    action_values = jnp.stack((q_data, q_shuffled, q_random, q_policy), axis=0)
    q_quantiles = jnp.quantile(q_data, jnp.array([0.05, 0.5, 0.95]))
    metrics = {
        'batch_count': jnp.asarray(actions.shape[0], dtype=jnp.float32),
        'q_data_mean': q_data.mean(),
        'q_data_std': q_data.std(),
        'q_data_p05': q_quantiles[0],
        'q_data_p50': q_quantiles[1],
        'q_data_p95': q_quantiles[2],
        # A fixed action isolates dependence on state, unlike q_data_std.
        'q_zero_action_mean': q_zero_action.mean(),
        'q_zero_action_std': q_zero_action.std(),
        'within_state_action_q_std_mean': action_values.std(axis=0).mean(),
        'within_state_action_q_range_mean': jnp.ptp(action_values, axis=0).mean(),
        'action_grad_norm_data_mean': jnp.linalg.norm(grad_data, axis=-1).mean(),
        'action_grad_norm_policy_mean': jnp.linalg.norm(grad_policy, axis=-1).mean(),
    }
    for name, candidate_q in (('shuffled', q_shuffled), ('random', q_random), ('policy', q_policy)):
        delta = candidate_q - q_data
        metrics[f'q_{name}_mean'] = candidate_q.mean()
        metrics[f'q_{name}_minus_data_mean'] = delta.mean()
        metrics[f'q_{name}_minus_data_abs_mean'] = jnp.abs(delta).mean()
    for name, reward in (('minus2', -2), ('minus1', -1), ('zero', 0)):
        matches = rewards == reward
        count = matches.sum()
        metrics[f'reward_{name}_count'] = count.astype(jnp.float32)
        metrics[f'reward_{name}_q_mean'] = jnp.where(
            count > 0, jnp.where(matches, q_data, 0).sum() / jnp.maximum(count, 1), jnp.nan
        )
    return metrics


def critic_diagnostics(agent, batch, seed=0):
    """Return scalar floats for an unchanged FQLAgent and fixed validation batch.

    Supports the ordinary critic encoder and critic_bc_features=True through
    agent.critic_inputs. Both data and policy gradients are with respect to the
    critic's action input, not policy parameters. Random actions are uniform in
    FQL's [-1, 1] bounds; shuffling preserves the empirical action distribution.
    Policy noise and action alternatives repeat for a given seed and batch.
    Reward-class Q means are NaN when count=0, rather than reporting a fake zero.
    These metrics describe sensitivity, not Q accuracy or policy success.
    """
    observations = jnp.asarray(batch['observations'])
    actions = jnp.asarray(batch['actions'], dtype=jnp.float32)
    rewards = jnp.asarray(batch['rewards']).reshape(-1)
    if actions.ndim != 2 or not 1 <= actions.shape[0] <= MAX_DIAGNOSTIC_BATCH_SIZE:
        raise ValueError(f'actions must have shape (B, action_dim), with 1 <= B <= {MAX_DIAGNOSTIC_BATCH_SIZE}')
    if observations.shape[0] != actions.shape[0] or rewards.shape[0] != actions.shape[0]:
        raise ValueError('observations, actions and rewards must have the same batch size')
    metrics = _diagnostic_arrays(agent, observations, actions, rewards, jax.random.PRNGKey(seed))
    return {name: float(value) for name, value in jax.device_get(metrics).items()}
