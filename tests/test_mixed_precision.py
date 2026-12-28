import jax
import jax.numpy as jnp
import numpy as np

from clubfm.models.qwen_flash_next import Config, forward, init_params
from clubfm.modules.normalization import rmsnorm
from clubfm.ops.attention import grouped_query_attention
from clubfm.training.trainer import (
  TrainConfig,
  cast_floating,
  init_train_state,
  load_trainconfig,
  train_step,
)


def _tiny_config():
  return Config(
    B=1,
    L=4,
    D=16,
    F=32,
    N=2,
    K=1,
    H=8,
    V=12,
    T=8,
    rope_theta=10000.0,
    ngram_buckets_per_head=127,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    indexer_n_heads=2,
    indexer_head_dim=8,
    indexer_budget=4,
    rotary_dim=8,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=8,
    shared_expert_intermediate_size=8,
  )


def _train_cfg(cfg, compute_dtype):
  return TrainConfig(
    epochs=1, lr=0.001, vocab={}, num_train_steps=1, dataset_path="", batch_size=1,
    weight_cfg=cfg, compute_dtype=compute_dtype,
  )


def test_bf16_train_step_keeps_fp32_state_and_matches_fp32_loss():
  cfg = _tiny_config()
  batch = {
    "observed_ids": jnp.arange(8)[None, :],
    "target_ids": jnp.arange(1, 9)[None, :],
  }
  state = init_train_state(cfg)
  results = {}
  for dtype in ("float32", "bfloat16"):
    train_cfg = _train_cfg(cfg, dtype)
    results[dtype] = jax.jit(lambda s, c=train_cfg: train_step(c, s, batch))(state)

  updated, metrics = results["bfloat16"]
  assert all(bool(jnp.isfinite(value)) for value in metrics.values())
  # Master weights and optimizer state stay fp32; only the compute copy is bf16.
  for tree in (updated.params, updated.opt):
    for leaf in jax.tree.leaves(tree):
      if jnp.issubdtype(leaf.dtype, jnp.floating):
        assert leaf.dtype == jnp.float32
  np.testing.assert_allclose(
    metrics["cross_entropy"], results["float32"][1]["cross_entropy"], rtol=2e-2
  )


def test_bf16_forward_stays_bf16():
  # No fp32 leaks into the residual stream: they would silently undo the speedup.
  cfg = _tiny_config()
  params = cast_floating(init_params(cfg, jax.random.key(0)), jnp.bfloat16)
  tokens = jax.random.randint(jax.random.key(1), (2, cfg.T), 0, cfg.V)
  logits, router_loss = jax.jit(lambda p, t: forward(p, t, cfg, return_router_aux=True))(
    params, tokens
  )
  assert logits.dtype == jnp.bfloat16
  assert bool(jnp.isfinite(router_loss))


def test_rmsnorm_bf16_keeps_dtype_and_uses_fp32_statistics():
  x = jax.random.normal(jax.random.key(2), (4, 256)) * 300.0
  expected = rmsnorm(x, 1.0)
  actual = rmsnorm(x.astype(jnp.bfloat16), jnp.bfloat16(1.0))
  assert actual.dtype == jnp.bfloat16
  np.testing.assert_allclose(actual.astype(jnp.float32), expected, rtol=1e-2, atol=1e-2)


def test_reference_attention_bf16_keeps_dtype():
  q, k, v = (jax.random.normal(key, (1, 6, 2, 8)) for key in jax.random.split(jax.random.key(3), 3))
  expected = grouped_query_attention(q, k, v)
  actual = grouped_query_attention(*(x.astype(jnp.bfloat16) for x in (q, k, v)))
  assert actual.dtype == jnp.bfloat16
  np.testing.assert_allclose(actual.astype(jnp.float32), expected, rtol=3e-2, atol=3e-2)


def test_compute_dtype_loads_from_training_table(tmp_path):
  path = tmp_path / "experiment.toml"
  path.write_text(
    "[model]\nB = 2\nD = 16\nF = 32\nN = 2\nK = 1\nH = 8\nV = 3\nT = 4\nL = 1\nrope_theta = 10000.0\n"
    "[training]\nepochs = 1\nlr = 0.001\nnum_train_steps = 1\ndataset_path = \"\"\n"
    "compute_dtype = \"bfloat16\"\n"
    "[vocab]\na = 0\nb = 1\nc = 2\n"
  )
  assert load_trainconfig(path).compute_dtype == "bfloat16"
  default = path.read_text().replace('compute_dtype = "bfloat16"\n', "")
  path.write_text(default)
  assert load_trainconfig(path).compute_dtype == "float32"
