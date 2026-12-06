"""One attribute-masking transform shared by offline batches and live observations.

This reproduces the historical learned-constant intervention: replace xy, scale,
and appearance when obj_on <= 0.2. Depth, obj_on, background, and particle count
are unchanged. This is not an attention-key mask or a particle-selection rule.
"""
from dataclasses import dataclass

import numpy as np


MASK_PREFIX = 'encoder_module.particle_inter_enc.basic_particle_proj.'


@dataclass(frozen=True)
class ParticleAttributeMask:
    xy: tuple
    scale: tuple
    appearance: tuple
    threshold: float = 0.2

    @classmethod
    def from_state_dict(cls, state):
        def values(name, width):
            value = state[MASK_PREFIX + name]
            if hasattr(value, 'detach'):
                value = value.detach().cpu().numpy()
            value = np.asarray(value, dtype=np.float32)
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError(f'Invalid learned mask {name}: {value.shape}')
            return tuple(float(x) for x in value)
        return cls(values('xy_mask', 2), values('scale_mask', 2), values('features_mask', 4))

    @classmethod
    def from_checkpoint(cls, path):
        import torch
        state = torch.load(path, map_location='cpu', weights_only=True)
        return cls.from_state_dict(state)

    def __call__(self, observations, n_stack=3):
        x = np.asarray(observations)
        if not np.issubdtype(x.dtype, np.floating):
            raise ValueError('Particle observations must be floating point.')
        if n_stack < 1 or x.shape[-1] % n_stack:
            raise ValueError('Observation width must be divisible by n_stack.')
        width = x.shape[-1] // n_stack
        if width < 12 or (width - 2) % 10:
            raise ValueError(f'Expected K*10+2 features per frame, got {width}.')
        out = x.copy().reshape(*x.shape[:-1], n_stack, width)
        p = out[..., :-2].reshape(*out.shape[:-1], (width - 2) // 10, 10)
        inactive = p[..., 5:6] <= self.threshold
        p[..., :2] = np.where(inactive, np.asarray(self.xy, dtype=x.dtype), p[..., :2])
        p[..., 2:4] = np.where(inactive, np.asarray(self.scale, dtype=x.dtype), p[..., 2:4])
        p[..., 6:] = np.where(inactive, np.asarray(self.appearance, dtype=x.dtype), p[..., 6:])
        return out.reshape(x.shape)
