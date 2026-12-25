"""Data-parallel MoE with replicated experts and local token routing."""

import jax
from jax.sharding import PartitionSpec as P

from clubfm.layers.moe import topk_moe_block


def make_local_moe(mesh, cfg, *, return_aux=False):
  """Build a (params, tokens) function that sorts only the local batch."""
  def local_moe(params, tokens):
    return topk_moe_block(
      params, tokens, cfg.num_experts_per_tok, cfg.norm_topk_prob,
      return_aux=return_aux, data_axis="data",
    )

  return jax.shard_map(
    local_moe,
    mesh=mesh,
    in_specs=(P(), P("data")),
    out_specs=(P("data"), P()) if return_aux else P("data"),
  )
