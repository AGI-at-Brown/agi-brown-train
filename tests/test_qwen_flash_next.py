import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from clubfm.layers.gated_delta import GatedDeltaParams, gated_delta_block
from clubfm.layers.moe import topk_moe_block
from clubfm.layers.sparse_attention import SparseAttentionParams, sparse_attention_block
from clubfm.models.qwen_flash_next import Config, forward, init_params
from clubfm.modules.embedding import embed_tokens, project_logits
from clubfm.modules.normalization import rmsnorm
from clubfm.training.trainer import (
  TrainConfig,
  init_train_state,
  model_apply,
  train_loop,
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


def test_chunked_gated_delta_matches_token_by_token_forward():
  # T=8 with chunk size 3 also covers the padding of a partial last chunk.
  cfg = _tiny_config()
  params = init_params(cfg, jax.random.key(5))
  tokens = jax.random.randint(jax.random.key(6), (2, cfg.T), 0, cfg.V)
  expected = jax.jit(lambda p, t: forward(p, t, cfg))(params, tokens)
  chunked_cfg = cfg.replace(gated_delta_chunk_size=3)
  actual = jax.jit(lambda p, t: forward(p, t, chunked_cfg))(params, tokens)
  np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_forward_uses_pre_norm_residual_layout():
  # Both mixers and feed-forwards read a normalized copy of the residual, which is only
  # normalized once more before the output projection. Renormalizing the residual after every
  # layer let the last MoE overwrite it with a constant, stalling training at unigram loss.
  cfg = _tiny_config().replace(ngram_buckets_per_head=0)
  params = init_params(cfg, jax.random.key(3))
  tokens = jax.random.randint(jax.random.key(4), (2, cfg.T), 0, cfg.V)

  x = embed_tokens(params.embed, tokens)
  for layer in params.layers:
    normalized = rmsnorm(x, 1.0)
    if isinstance(layer.attn, GatedDeltaParams):
      x = x + gated_delta_block(layer.attn, normalized)
    else:
      x = x + sparse_attention_block(
        layer.attn,
        normalized,
        cfg,
        rotary_dim=cfg.rotary_dim,
        block_size=cfg.indexer_compress_ratio,
        token_budget=cfg.indexer_budget,
      )
    x = x + topk_moe_block(
      layer.mlp, rmsnorm(x, 1.0), cfg.num_experts_per_tok, cfg.norm_topk_prob
    )
  expected = project_logits(params.embed, rmsnorm(x, 1.0))

  np.testing.assert_allclose(forward(params, tokens, cfg), expected, atol=1e-5, rtol=1e-5)


def test_hybrid_qwen_moe_updates_in_jitted_train_step():
  cfg = _tiny_config()
  train_cfg = TrainConfig(
    epochs=1, lr=0.001, vocab={}, num_train_steps=1, dataset_path="", batch_size=1, weight_cfg=cfg
  )
  batch = {
    "observed_ids": jnp.arange(8)[None, :],
    "target_ids": jnp.arange(1, 9)[None, :],
  }
  state = init_train_state(cfg)
  assert all(isinstance(layer.attn, GatedDeltaParams) for layer in state.params.layers[:3])
  assert isinstance(state.params.layers[3].attn, SparseAttentionParams)
  logits = model_apply(train_cfg, state.params, batch["observed_ids"])
  assert logits.shape == (cfg.B, cfg.T, cfg.V)

  updated, metrics = jax.jit(lambda state: train_step(train_cfg, state, batch))(state)
  assert int(updated.opt["step"]) == 1
  assert all(bool(jnp.isfinite(value)) for value in metrics.values())
  assert float(metrics["router_aux_loss"]) > 0.0
  np.testing.assert_allclose(
    metrics["train_loss"],
    metrics["cross_entropy"] + train_cfg.router_aux_loss_coef * metrics["router_aux_loss"],
  )
  for before, after in zip(state.params.layers, updated.params.layers, strict=True):
    for old, new in zip(jax.tree.leaves(before.mlp), jax.tree.leaves(after.mlp), strict=True):
      assert bool(jnp.all(jnp.isfinite(new)))
      assert not np.array_equal(old, new)


def test_distributed_qwen_train_loop_matches_single_device(monkeypatch):
  if jax.local_device_count() < 2:
    pytest.skip("Set JAX_NUM_CPU_DEVICES=2 to exercise distributed training")
  cfg = _tiny_config().replace(L=1, ngram_buckets_per_head=0)
  train_cfg = TrainConfig(
    epochs=1, lr=0.001, vocab={}, num_train_steps=1, dataset_path="", batch_size=2, weight_cfg=cfg
  )
  ids = np.arange(18, dtype=np.int32).reshape(2, 9) % cfg.V
  batch = {"observed_ids": ids[:, :-1], "target_ids": ids[:, 1:]}
  expected = train_loop(train_cfg, batches=[batch])

  def unexpected_global_routing(*args, **kwargs):
    pytest.fail("Multi-device training bypassed local MoE routing")

  monkeypatch.setattr("clubfm.models.qwen_flash_next.topk_moe_block", unexpected_global_routing)
  mesh = Mesh(np.array(jax.local_devices()[:2]), ("data",))
  actual = train_loop(train_cfg, mesh=mesh, batches=[batch])
  for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
