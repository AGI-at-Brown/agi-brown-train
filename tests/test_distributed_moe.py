from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from clubfm.layers.distributed_moe import make_local_moe
from clubfm.layers.moe import init_topk_moe, topk_moe_block


@pytest.mark.parametrize("normalize", [True, False])
def test_local_moe_matches_global_routing(normalize):
  if jax.local_device_count() < 2:
    pytest.skip("Run with JAX_NUM_CPU_DEVICES=2 to test data parallelism on CPU")
  mesh = Mesh(np.array(jax.local_devices()[:2]), ("data",))
  cfg = SimpleNamespace(num_experts_per_tok=2, norm_topk_prob=normalize)
  params = init_topk_moe(jax.random.key(1), 8, 4, 8, 8)
  # Different routing distributions expose incorrect averaging of local losses.
  tokens = jax.random.normal(jax.random.key(2), (4, 257, 8)).at[:2].add(2)
  local = make_local_moe(mesh, cfg, return_aux=True)

  def evaluate(apply):
    def loss(p, x):
      y, aux = apply(p, x)
      return jnp.mean(y**2) + aux, (y, aux)

    return jax.jit(jax.value_and_grad(loss, (0, 1), has_aux=True))(params, tokens)

  expected = evaluate(lambda p, x: topk_moe_block(p, x, 2, normalize, return_aux=True))
  actual = evaluate(local)
  for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
  output = jax.jit(make_local_moe(mesh, cfg))(params, tokens)
  np.testing.assert_allclose(output, expected[0][1][0], atol=1e-5, rtol=1e-5)
