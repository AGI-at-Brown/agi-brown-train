"""Root-mean-square normalization."""

import jax
import jax.numpy as jnp


def rmsnorm(x, gamma):
  # Statistics in fp32 even when activations are bf16; the result keeps the input dtype.
  x32 = x.astype(jnp.float32)
  rms = jax.lax.sqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + 1e-6)
  return (gamma * x32 / rms).astype(x.dtype)
