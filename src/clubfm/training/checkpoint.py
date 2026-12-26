"""Checkpoint save and restore integration.

`load_params` reads model weights for a configured model from either an exported weights file
(params only, any float dtype) or a full training checkpoint (`TrainState` with params and Adam
moments). The evaluation tools and `--init-weights` in the trainer share it.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_state_dict, msgpack_restore

from clubfm.training.trainer import _model_module


def load_params(weight_cfg, weights_path: str | Path):
  """Load params from an exported weights file or a full training checkpoint, as float32."""
  state = msgpack_restore(Path(weights_path).read_bytes())
  if isinstance(state, dict) and "params" in state and "opt" in state:
    state = state["params"]  # full training-state checkpoint
  template = jax.eval_shape(lambda: _model_module(weight_cfg).init_params(weight_cfg))
  params = from_state_dict(template, state)
  expected = jax.tree.map(lambda leaf: leaf.shape, template)
  actual = jax.tree.map(lambda leaf: np.shape(leaf), params)
  if expected != actual:
    raise ValueError(f"{weights_path} does not match the configured model shapes")
  return jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float32), params)
