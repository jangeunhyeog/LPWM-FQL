import functools
from typing import Optional, Sequence

import flax.linen as nn
import jax.numpy as jnp

from utils.networks import MLP


class ResnetStack(nn.Module):
    """ResNet stack module."""

    num_features: int
    num_blocks: int
    max_pooling: bool = True

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.xavier_uniform()
        conv_out = nn.Conv(
            features=self.num_features,
            kernel_size=(3, 3),
            strides=1,
            kernel_init=initializer,
            padding='SAME',
        )(x)

        if self.max_pooling:
            conv_out = nn.max_pool(
                conv_out,
                window_shape=(3, 3),
                padding='SAME',
                strides=(2, 2),
            )

        for _ in range(self.num_blocks):
            block_input = conv_out
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding='SAME',
                kernel_init=initializer,
            )(conv_out)

            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding='SAME',
                kernel_init=initializer,
            )(conv_out)
            conv_out += block_input

        return conv_out


class ImpalaEncoder(nn.Module):
    """IMPALA encoder."""

    width: int = 1
    stack_sizes: tuple = (16, 32, 32)
    num_blocks: int = 2
    dropout_rate: float = None
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = False

    def setup(self):
        stack_sizes = self.stack_sizes
        self.stack_blocks = [
            ResnetStack(
                num_features=stack_sizes[i] * self.width,
                num_blocks=self.num_blocks,
            )
            for i in range(len(stack_sizes))
        ]
        if self.dropout_rate is not None:
            self.dropout = nn.Dropout(rate=self.dropout_rate)

    @nn.compact
    def __call__(self, x, train=True, cond_var=None):
        x = x.astype(jnp.float32) / 255.0

        conv_out = x

        for idx in range(len(self.stack_blocks)):
            conv_out = self.stack_blocks[idx](conv_out)
            if self.dropout_rate is not None:
                conv_out = self.dropout(conv_out, deterministic=not train)

        conv_out = nn.relu(conv_out)
        if self.layer_norm:
            conv_out = nn.LayerNorm()(conv_out)
        out = conv_out.reshape((*x.shape[:-3], -1))

        out = MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(out)

        return out


class ParticleSetEncoder(nn.Module):
    """LPWM particle 관측용 집합(set) 인코더.

    입력: [..., n_stack * (K*attr_dim + bg_dim)] (프레임별 top-K particle + bg 를 이어붙인 것).
    (프레임, particle) 쌍마다 같은 MLP 를 통과시킨 뒤 프레임별로 obj_on 가중 평균을 내므로,
    프레임 안에서는 particle 순서와 무관하고 출력 크기도 K 와 무관하다.
    obj_on≈0 인 빈 슬롯은 가중 평균에 거의 기여하지 않는다.
    """

    n_stack: int = 3
    attr_dim: int = 10
    bg_dim: int = 2
    obj_on_idx: int = 5
    token_hidden_dims: Sequence[int] = (256, 256)
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x, train=True, cond_var=None):
        lead = x.shape[:-1]
        frame_dim = x.shape[-1] // self.n_stack
        assert frame_dim * self.n_stack == x.shape[-1]
        k = (frame_dim - self.bg_dim) // self.attr_dim
        assert k * self.attr_dim + self.bg_dim == frame_dim
        x = x.reshape(*lead, self.n_stack, frame_dim)
        particles = x[..., : k * self.attr_dim].reshape(*lead, self.n_stack, k, self.attr_dim)
        bg = x[..., k * self.attr_dim:]

        frame_id = jnp.broadcast_to(jnp.eye(self.n_stack)[:, None, :], (*lead, self.n_stack, k, self.n_stack))
        tokens = jnp.concatenate([particles, frame_id], axis=-1)
        h = MLP(self.token_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(tokens)

        w = jnp.clip(particles[..., self.obj_on_idx:self.obj_on_idx + 1], 0.0, 1.0)
        w_sum = w.sum(axis=-2)
        pooled = (w * h).sum(axis=-2) / (w_sum + 1e-6)
        frame_feat = jnp.concatenate([pooled, w_sum, bg], axis=-1)
        out = frame_feat.reshape(*lead, -1)
        return MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(out)


class _ObjOnAttention(nn.Module):
    """멀티헤드 attention. key 마다 bias(=beta*log obj_on)를 logit 에 더한다."""

    dim: int
    num_heads: int

    @nn.compact
    def __call__(self, xq, xkv, key_bias):
        h, dh = self.num_heads, self.dim // self.num_heads
        q = nn.Dense(self.dim)(xq).reshape(*xq.shape[:-1], h, dh)
        k = nn.Dense(self.dim)(xkv).reshape(*xkv.shape[:-1], h, dh)
        v = nn.Dense(self.dim)(xkv).reshape(*xkv.shape[:-1], h, dh)
        logits = jnp.einsum('...qhd,...khd->...hqk', q, k) / jnp.sqrt(dh)
        logits = logits + key_bias[..., None, None, :]
        w = nn.softmax(logits, axis=-1)
        out = jnp.einsum('...hqk,...khd->...qhd', w, v).reshape(*xq.shape[:-1], self.dim)
        return nn.Dense(self.dim)(out)


def split_particle_stack(x, n_stack, attr_dim, bg_dim):
    """[..., n_stack*(K*attr_dim+bg_dim)] -> particles [..., n_stack, K, attr_dim], bg [..., n_stack, bg_dim]."""
    lead = x.shape[:-1]
    frame_dim = x.shape[-1] // n_stack
    assert frame_dim * n_stack == x.shape[-1]
    k = (frame_dim - bg_dim) // attr_dim
    assert k * attr_dim + bg_dim == frame_dim
    x = x.reshape(*lead, n_stack, frame_dim)
    particles = x[..., : k * attr_dim].reshape(*lead, n_stack, k, attr_dim)
    return particles, x[..., k * attr_dim:]


def particle_motion(particles):
    """연속 프레임의 같은 슬롯끼리 뺀 차분 [..., n_stack-1, K, attr_dim].

    슬롯 i 가 모든 프레임에서 같은 원래 슬롯이어야 의미가 있으므로 aligned_topk(--lpwm_align)
    로 만든 관측에만 쓴다. 액션이나 LPWM context 는 쓰지 않고 관측 particle 만으로 계산한다.
    """
    return particles[..., 1:, :, :] - particles[..., :-1, :, :]


EXPLICIT_ATTRS = (0, 1, 2, 3, 4)       # x, y, scale x, scale y, depth
APPEARANCE_ATTRS = (6, 7, 8, 9)        # LPWM 시각 특징 4차원


def motion_features(particles, attrs=EXPLICIT_ATTRS, gate=False, std=None, obj_on_idx=5):
    """particle_attn_motion 이 토큰에 붙이는 motion 특징 (probe 도 이 함수를 그대로 쓴다).

    반환: (d [..., n_stack-1, K, len(attrs)], d_obj_on [..., n_stack-1, K, 1])
      d        : 고른 속성의 슬롯 차분. gate=True 면 g = obj_on_{f-1} * obj_on_f 를 곱해 두 프레임 모두
                 켜진 슬롯만 남긴다 (꺼진 슬롯의 학습 안 된 값이 on/off 전환 때 만드는 큰 차분 억제).
                 std 가 주어지면 속성별로 나눈다 (평균은 빼지 않아 '움직임 없음 = 0' 유지).
      d_obj_on : obj_on 차분 그대로 (gate·정규화 없음) — on/off 전환 자체를 따로 알려준다.
    """
    d_all = particle_motion(particles)
    d = d_all[..., list(attrs)]
    if gate:
        on = jnp.clip(particles[..., obj_on_idx], 0.0, 1.0)
        d = d * (on[..., 1:, :] * on[..., :-1, :])[..., None]
    if std is not None:
        d = d / jnp.asarray(std, dtype=d.dtype)
    return d, d_all[..., obj_on_idx:obj_on_idx + 1]


class ParticleAttnEncoder(nn.Module):
    """LPWM particle 관측용 attention 인코더.

    (프레임, particle) 토큰 + 프레임별 bg 토큰에 프레임 임베딩을 더하고, 프레임을 가로지르는
    self-attention 후 학습되는 질의 토큰들이 cross-attention 으로 요약한다.
    슬롯 번호를 쓰지 않아 프레임 내 particle 순서와 무관하고, attention logit 에
    beta*log(obj_on) 을 더해 obj_on=0 토큰은 어떤 질의에서도 참조되지 않는다.

    use_motion=True (`particle_attn_motion`): particle 토큰에 직전 프레임 대비 같은 슬롯의 motion_features
    (속성 차분 d, obj_on 차분)와 유효 플래그를 붙인다 — 첫 프레임은 [p0, 0, 0, 0], 이후는 [p_f, d, d_obj_on, 1].
    raw / gated / gated_norm 과 appearance 포함 여부는 motion_gate·motion_std·motion_attrs 로 정하며
    main.py 의 --lpwm_motion, --lpwm_motion_appearance 가 채운다.
    False 이면 파라미터 구조와 출력이 기존과 같다.
    """

    n_stack: int = 3
    attr_dim: int = 10
    bg_dim: int = 2
    obj_on_idx: int = 5
    dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    num_queries: int = 4
    mlp_hidden_dims: Sequence[int] = (512,)
    use_motion: bool = False
    motion_attrs: Sequence[int] = EXPLICIT_ATTRS
    motion_gate: bool = False
    motion_std: Optional[Sequence[float]] = None

    @nn.compact
    def __call__(self, x, train=True, cond_var=None):
        lead = x.shape[:-1]
        particles, bg = split_particle_stack(x, self.n_stack, self.attr_dim, self.bg_dim)
        k = particles.shape[-2]

        eye = jnp.eye(self.n_stack)
        p_feat = particles
        if self.use_motion:
            d, d_on = motion_features(particles, self.motion_attrs, self.motion_gate, self.motion_std,
                                      self.obj_on_idx)                         # [..., n_stack-1, K, *]
            m = jnp.concatenate([d, d_on], -1)
            m = jnp.concatenate([jnp.zeros_like(m[..., :1, :, :]), m], axis=-3)
            valid = jnp.broadcast_to((jnp.arange(self.n_stack) > 0)[:, None, None].astype(particles.dtype),
                                     (*lead, self.n_stack, k, 1))
            p_feat = jnp.concatenate([particles, m, valid], -1)              # attr + len(attrs) + 1 + 1
        p_in = jnp.concatenate([p_feat, jnp.broadcast_to(eye[:, None, :], (*lead, self.n_stack, k, self.n_stack))], -1)
        b_in = jnp.concatenate([bg, jnp.broadcast_to(eye, (*lead, self.n_stack, self.n_stack))], -1)
        p_tok = nn.Dense(self.dim)(p_in).reshape(*lead, self.n_stack * k, self.dim)
        b_tok = nn.Dense(self.dim)(b_in)
        tokens = jnp.concatenate([p_tok, b_tok], axis=-2)

        # obj_on 이 정확히 0 인 토큰은 -1e9 로 막아 query/key 크기와 무관하게 참조되지 않게 하고,
        # 나머지는 beta*log(obj_on) 만큼 감점 (beta 는 학습).
        log_beta = self.param('log_beta', nn.initializers.zeros, ())
        obj_on = jnp.clip(particles[..., self.obj_on_idx], 0.0, 1.0).reshape(*lead, self.n_stack * k)
        p_bias = jnp.where(obj_on > 0, jnp.exp(log_beta) * jnp.log(jnp.maximum(obj_on, 1e-30)), -1e9)
        key_bias = jnp.concatenate([p_bias, jnp.zeros((*lead, self.n_stack))], axis=-1)

        for _ in range(self.num_layers):
            hn = nn.LayerNorm()(tokens)
            tokens = tokens + _ObjOnAttention(self.dim, self.num_heads)(hn, hn, key_bias)
            hn = nn.LayerNorm()(tokens)
            tokens = tokens + MLP((2 * self.dim, self.dim))(hn)

        queries = self.param('queries', nn.initializers.normal(0.02), (self.num_queries, self.dim))
        queries = jnp.broadcast_to(queries, (*lead, self.num_queries, self.dim))
        pooled = _ObjOnAttention(self.dim, self.num_heads)(queries, nn.LayerNorm()(tokens), key_bias)
        out = nn.LayerNorm()(pooled).reshape(*lead, self.num_queries * self.dim)
        return MLP(self.mlp_hidden_dims, activate_final=True)(out)


encoder_modules = {
    'particle_set': ParticleSetEncoder,
    'particle_attn': ParticleAttnEncoder,
    'particle_attn_motion': functools.partial(ParticleAttnEncoder, use_motion=True),
    'impala': ImpalaEncoder,
    'impala_debug': functools.partial(ImpalaEncoder, num_blocks=1, stack_sizes=(4, 4)),
    'impala_small': functools.partial(ImpalaEncoder, num_blocks=1),
    'impala_large': functools.partial(ImpalaEncoder, stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,)),
}
