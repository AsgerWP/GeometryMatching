"""Small host helpers shared by fitting and sampling."""

from functools import partial
from operator import index

import jax
import jax.numpy as jnp
from tqdm.auto import tqdm


def nonnegative_integer(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    value = index(value)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


@partial(jax.jit, static_argnames=("body", "length"))
def _scan(body, carry, start, *, length):
    return jax.lax.scan(body, carry, start + jnp.arange(length, dtype=jnp.int32))


def run_scan(body, carry, length, *, progress_bar, description, unit_scale=1):
    """Run a scan, optionally reporting synchronized chunks from the host.

    Global indices and the entire carry survive chunk boundaries. No callbacks
    enter the compiled computation. The bar closes even if compilation fails.
    """
    chunk = max(1, min(256, (length + 99) // 100)) if progress_bar else max(1, length)
    outputs = []
    with tqdm(
        total=length * unit_scale, desc=description, disable=not progress_bar
    ) as bar:
        for start in range(0, max(1, length), chunk):
            size = min(chunk, length - start)
            carry, output = _scan(body, carry, jnp.array(start, jnp.int32), length=size)
            if progress_bar:
                jax.block_until_ready((carry, output))
                bar.update(size * unit_scale)
            outputs.append(output)
    if len(outputs) == 1:
        return carry, outputs[0]
    return carry, jax.tree.map(lambda *xs: jnp.concatenate(xs), *outputs)
