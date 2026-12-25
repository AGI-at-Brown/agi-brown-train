import jax
import jax.numpy as jnp
import numpy as np
import pytest

from clubfm.layers.moe import MoEConfig, MoEParams, init_topk_moe, moe_block, topk_moe_block
from clubfm.modules.mlp import swiglu_block


def test_chunked_moe_matches_reference_and_gradients():
  keys = jax.random.split(jax.random.PRNGKey(4), 4)
  moe = MoEParams(
    router=jax.random.normal(keys[0], (3, 2)),
    w1=jax.random.normal(keys[1], (2, 3, 5)),
    w2=jax.random.normal(keys[2], (2, 5, 3)),
  )
  # Includes a valid zero token and an incomplete final chunk.
  x = jax.random.normal(keys[3], (2, 3, 3)).at[0, 0].set(0)

  def reference(params, tokens):
    probabilities = jax.nn.softmax(jnp.einsum("btd,de->bte", tokens, params.router), axis=-1)
    ids = jnp.argmax(probabilities, axis=-1)
    gates = jnp.max(probabilities, axis=-1)
    hidden = jax.nn.gelu(jnp.einsum("btd,btdf->btf", tokens, params.w1[ids]))
    return jnp.einsum("btf,btfd->btd", hidden, params.w2[ids]) * gates[..., None]

  apply = jax.jit(lambda p, x: moe_block(p, x, MoEConfig(chunk_size=4)))
  np.testing.assert_allclose(apply(moe, x), reference(moe, x), atol=1e-5)
  actual_grad = jax.grad(lambda p: jnp.sum(apply(p, x)))(moe)
  expected_grad = jax.grad(lambda p: jnp.sum(reference(p, x)))(moe)
  for actual, expected in zip(jax.tree.leaves(actual_grad), jax.tree.leaves(expected_grad)):
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_expert_parallel_exchange_matches_single_device():
  if jax.local_device_count() < 2:
    import pytest

    pytest.skip("Requires two devices; use XLA_FLAGS=--xla_force_host_platform_device_count=2")
  keys = jax.random.split(jax.random.PRNGKey(7), 4)
  # All nonzero tokens route to expert 1, including those starting on device 0.
  router = jnp.array([[-1.0, 1.0], [-1.0, 1.0]])
  w1 = jax.random.normal(keys[0], (2, 2, 3))
  w2 = jax.random.normal(keys[1], (2, 3, 2))
  x = jnp.abs(jax.random.normal(keys[2], (2, 1, 5, 2))).at[0, 0, 0].set(0)
  distributed = MoEParams(jnp.stack([router, router]), w1[:, None], w2[:, None])
  cfg = MoEConfig(chunk_size=3, expert_parallel_size=2)
  apply = jax.pmap(
    lambda p, x: moe_block(p, x, cfg), axis_name="expert", devices=jax.local_devices()[:2]
  )
  actual = apply(distributed, x)
  expected = moe_block(MoEParams(router, w1, w2), x, MoEConfig(chunk_size=3))
  np.testing.assert_allclose(actual, expected, atol=1e-5)
  grads = jax.grad(lambda p: jnp.sum(apply(p, x)))(distributed)
  assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))


@pytest.mark.parametrize("num_experts,top_k", [(4, 2), (8, 3)])
def test_topk_swiglu_matches_dense_reference_and_gradients(num_experts, top_k):
  expert_key, token_key = jax.random.split(jax.random.key(9))
  params = init_topk_moe(expert_key, 3, num_experts, 5, 6)
  tokens = jax.random.normal(token_key, (2, 3, 3))

  def reference(params, tokens, normalize):
    probabilities = jax.nn.softmax(tokens @ params.router, axis=-1)
    ids = jnp.argsort(probabilities, axis=-1)[..., -top_k:]
    selected = jax.nn.one_hot(ids, num_experts).sum(axis=-2)
    weights = selected * probabilities
    if normalize:
      weights = weights / weights.sum(axis=-1, keepdims=True)
    experts = jax.vmap(swiglu_block, in_axes=(0, None))(params.experts, tokens)
    output = jnp.einsum("ebtd,bte->btd", experts, weights) + swiglu_block(params.shared, tokens)
    fractions = selected.mean(axis=(0, 1)) / top_k
    aux = num_experts * jnp.sum(fractions * probabilities.mean(axis=(0, 1)))
    return output, aux

  for normalize in (False, True):
    apply = jax.jit(lambda p, x: topk_moe_block(p, x, top_k, normalize, return_aux=True))
    actual, actual_aux = apply(params, tokens)
    expected, expected_aux = reference(params, tokens, normalize)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    np.testing.assert_allclose(actual_aux, expected_aux, atol=1e-6)

    def objective(fn, params):
      output, aux = fn(params, tokens)
      return jnp.sum(output**2) + aux

    actual_grad = jax.grad(lambda p: objective(apply, p))(params)
    expected_grad = jax.grad(lambda p: objective(lambda p, x: reference(p, x, normalize), p))(
      params
    )
    for actual, expected in zip(jax.tree.leaves(actual_grad), jax.tree.leaves(expected_grad)):
      # Grouped matmuls sum in a different order, so allow float32 rounding differences.
      np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("capacity_factor", [0.5, 1.0])
def test_topk_capacity_drops_latest_assignments_per_expert(capacity_factor):
  num_experts, top_k = 4, 2
  expert_key, token_key = jax.random.split(jax.random.key(3))
  params = init_topk_moe(expert_key, 3, num_experts, 5, 6)
  tokens = jax.random.normal(token_key, (2, 5, 3))
  num_tokens = 10
  capacity = int(np.ceil(capacity_factor * num_tokens * top_k / num_experts))

  def reference(params, tokens):
    flat = tokens.reshape(num_tokens, -1)
    logits = flat @ params.router
    selected_logits, ids = jax.lax.top_k(logits, top_k)
    weights = jax.nn.softmax(selected_logits, axis=-1)
    dense_weights = (jax.nn.one_hot(ids, num_experts) * weights[..., None]).sum(axis=1)
    selected = jax.nn.one_hot(ids, num_experts).sum(axis=1)
    # Each expert keeps its first `capacity` tokens in token order.
    keep = selected * (jnp.cumsum(selected, axis=0) <= capacity)
    experts = jax.vmap(swiglu_block, in_axes=(0, None))(params.experts, flat[None])[:, 0]
    routed = jnp.einsum("end,ne->nd", experts, dense_weights * keep)
    return routed.reshape(tokens.shape) + swiglu_block(params.shared, tokens)

  apply = jax.jit(lambda p, x: topk_moe_block(p, x, top_k, True, capacity_factor=capacity_factor))
  expected = reference(params, tokens)
  np.testing.assert_allclose(apply(params, tokens), expected, atol=1e-6)
  if capacity_factor < 1:
    lossless = topk_moe_block(params, tokens, top_k, True)
    assert not np.allclose(lossless, expected, atol=1e-6), "capacity should drop assignments"
  actual_grad = jax.grad(lambda p: jnp.sum(apply(p, tokens) ** 2))(params)
  expected_grad = jax.grad(lambda p: jnp.sum(reference(p, tokens) ** 2))(params)
  for actual, expected in zip(jax.tree.leaves(actual_grad), jax.tree.leaves(expected_grad)):
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_bfloat16_router_preserves_small_logit_differences():
  params = init_topk_moe(jax.random.key(0), 2, 2, 3, 3)
  params = jax.tree.map(lambda weight: weight.astype(jnp.bfloat16), params)
  params = params.replace(router=jnp.array([[1, 1], [0, 0.001]], dtype=jnp.bfloat16))
  tokens = jnp.ones((1, 1, 2), dtype=jnp.bfloat16)

  # A BF16 matmul rounds both logits to 1, but expert 1 has the larger FP32 logit.
  expert = jax.tree.map(lambda weight: weight[1], params.experts)
  expected = swiglu_block(expert, tokens) + swiglu_block(params.shared, tokens)
  actual = jax.jit(lambda p, x: topk_moe_block(p, x, 1, True))(params, tokens)
  # The batched expert matmul may round differently from swiglu_block by about one BF16 step
  # (2**-8 relative). Picking the wrong expert would move the output far more than that.
  np.testing.assert_allclose(
    np.asarray(actual, np.float32), np.asarray(expected, np.float32), rtol=2**-7, atol=2**-7
  )
  wrong_expert = jax.tree.map(lambda weight: weight[0], params.experts)
  wrong = swiglu_block(wrong_expert, tokens) + swiglu_block(params.shared, tokens)
  assert not np.allclose(
    np.asarray(actual, np.float32), np.asarray(wrong, np.float32), rtol=2**-7, atol=2**-7
  )



def test_blocked_experts_keep_overflow_and_empty_groups():
  from clubfm.layers.moe import _blocked_experts

  experts = init_topk_moe(jax.random.key(11), 3, 4, 5, 3).experts
  tokens = jax.random.normal(jax.random.key(12), (13, 3))
  ids = jnp.array([1] * 10 + [3] * 3)
  counts = jnp.array([0, 10, 0, 3])

  def reference(p, x):
    return jax.vmap(swiglu_block, in_axes=(0, None))(p, x[None])[ids, 0, jnp.arange(13)]

  def evaluate(apply):
    def loss(p, x):
      y = apply(p, x)
      return jnp.mean(y**2), y

    return jax.jit(jax.value_and_grad(loss, (0, 1), has_aux=True))(experts, tokens)

  expected = evaluate(reference)
  actual = evaluate(lambda p, x: _blocked_experts(p, x, ids, counts, block_size=4))
  for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
