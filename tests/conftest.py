"""Use the intended scientific precision for tests, without changing the library."""

import jax

jax.config.update("jax_enable_x64", True)
