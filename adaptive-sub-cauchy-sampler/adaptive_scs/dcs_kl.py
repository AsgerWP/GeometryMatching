"""DCS KL objectives relative to the pushforward of uniform ball measure."""

import jax
import jax.numpy as jnp

from adaptive_scs.dcs_geometry import (
    log_reference_density,
)


def forward_kl_loss(parameters, positions):
    """Mean -log q(X) for supplied target draws, omitting target entropy."""
    return -jnp.mean(
        jax.vmap(log_reference_density, in_axes=(0, None))(positions, parameters)
    )
