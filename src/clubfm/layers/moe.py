"""Mixture-of-experts feed-forward layers."""

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct

from clubfm.modules.mlp import SwiGLUMLPParams, swiglu_block


@dataclass(frozen=True)
class MoEConfig:
  chunk_size: int = 128
  expert_parallel_size: int = 1
  axis_name: str = "expert"


@struct.dataclass
class MoEParams:
  router: jax.Array  # [D, global_experts]
  w1: jax.Array  # [num_local_experts, D, F]
  w2: jax.Array  # [num_local_experts, F, D]


# an efficient moe block
# sorts by router probability
def moe_block(moe, tokens, cfg):
  if cfg.chunk_size <= 0 or cfg.expert_parallel_size <= 0:
    raise ValueError("chunk_size and expert_parallel_size must be positive")
  if tokens.ndim < 2:
    raise ValueError("tokens must have shape [..., D]")
  if moe.router.ndim != 2 or moe.w1.ndim != 3 or moe.w2.ndim != 3:
    raise ValueError("Expected router [D, E], w1 [local_E, D, F], w2 [local_E, F, D]")
  devices = cfg.expert_parallel_size
  local_experts, width, hidden = moe.w1.shape
  if local_experts == 0 or tokens.shape[-1] != width:
    raise ValueError("Expected nonempty experts matching the token width")
  if moe.router.shape != (width, devices * local_experts):
    raise ValueError("Router must cover all expert devices' local experts")
  if moe.w2.shape != (local_experts, hidden, width):
    raise ValueError("Expert output projections must return the token width")

  x = tokens.reshape(-1, width)
  count = x.shape[0]
  if count == 0:
    return tokens
  # Router logits in fp32, as in topk_moe_block, so bf16 does not flip close expert choices.
  logits = jnp.einsum("nd,de->ne", x, moe.router, preferred_element_type=jnp.float32)
  probabilities = jax.nn.softmax(logits, axis=-1)
  assignments = jnp.argmax(probabilities, axis=-1)
  gates = jnp.take_along_axis(probabilities, assignments[:, None], axis=-1)[:, 0]

  # sort and then do bincount
  order = jnp.argsort(assignments, stable=True)
  destinations = assignments[order] // local_experts
  sizes = jnp.bincount(destinations, length=devices)
  starts = jnp.cumsum(sizes) - sizes
  slots = jnp.arange(count) - starts[destinations]
  chunks = (count + cfg.chunk_size - 1) // cfg.chunk_size
  capacity = chunks * cfg.chunk_size
  packed = jnp.zeros((devices, capacity, width), dtype=x.dtype)
  packed = packed.at[destinations, slots].set(x[order])
  expert_ids = jnp.zeros((devices, capacity), dtype=assignments.dtype)
  expert_ids = expert_ids.at[destinations, slots].set(assignments[order] % local_experts)

  # scan dimension [chunks, destinations, chunk_size, ...].
  packed = packed.reshape(devices, chunks, cfg.chunk_size, width).swapaxes(0, 1)
  expert_ids = expert_ids.reshape(devices, chunks, cfg.chunk_size).swapaxes(0, 1)

  def exchange(value):
    if devices == 1:
      return value
    return jax.lax.all_to_all(value, cfg.axis_name, split_axis=0, concat_axis=0)

  # w1 -> gelu -> w2
  def apply_chunk(_, inputs):
    chunk, ids = inputs
    chunk, ids = exchange(chunk), exchange(ids)
    hidden_states = jax.nn.gelu(jnp.einsum("pcd,pcdf->pcf", chunk, moe.w1[ids]))
    output = jnp.einsum("pcf,pcfd->pcd", hidden_states, moe.w2[ids])
    return None, exchange(output)

  _, outputs = jax.lax.scan(apply_chunk, None, (packed, expert_ids))
  outputs = outputs.swapaxes(0, 1).reshape(devices, capacity, width)
  sorted_outputs = outputs[destinations, slots]
  restored = jnp.zeros_like(sorted_outputs).at[order].set(sorted_outputs)
  return (restored * gates[:, None]).astype(tokens.dtype).reshape(tokens.shape)


@struct.dataclass
class TopKMoEParams:
  router: jax.Array  # [D, E]
  experts: SwiGLUMLPParams  # Each projection has a leading expert axis.
  shared: SwiGLUMLPParams


def init_topk_moe(key, width, num_experts, expert_width, shared_width):
  keys = jax.random.split(key, 7)
  init = jax.nn.initializers.lecun_normal()
  expert_init = jax.nn.initializers.lecun_normal(batch_axis=0)
  return TopKMoEParams(
    router=init(keys[0], (width, num_experts)),
    experts=SwiGLUMLPParams(
      w1=expert_init(keys[1], (num_experts, width, expert_width)),
      w2=expert_init(keys[2], (num_experts, width, expert_width)),
      w3=expert_init(keys[3], (num_experts, expert_width, width)),
    ),
    shared=SwiGLUMLPParams(
      w1=init(keys[4], (width, shared_width)),
      w2=init(keys[5], (width, shared_width)),
      w3=init(keys[6], (shared_width, width)),
    ),
  )


def _blocked_experts(experts, tokens, sorted_ids, counts, block_size):
  """Pack sorted assignments into fixed-size blocks, each owned by one expert."""
  n, width = tokens.shape
  num_experts = counts.size
  # Rounding each group up wastes at most block_size - 1 rows per expert.
  num_blocks = (n + num_experts * (block_size - 1)) // block_size
  blocks = (counts + block_size - 1) // block_size
  ends = jnp.cumsum(blocks)
  padding = blocks * block_size - counts
  slots = jnp.arange(n) + (jnp.cumsum(padding) - padding)[sorted_ids]
  owners = jnp.searchsorted(ends, jnp.arange(num_blocks), side="right")
  owners = jnp.minimum(owners, num_experts - 1)  # Unused trailing blocks.
  packed = jnp.zeros((num_blocks * block_size, width), tokens.dtype)
  packed = packed.at[slots].set(tokens, indices_are_sorted=True, unique_indices=True)
  packed = packed.reshape(num_blocks, block_size, width)
  hidden = jax.nn.silu(packed @ experts.w1[owners]) * (packed @ experts.w2[owners])
  outputs = hidden @ experts.w3[owners]
  return outputs.reshape(-1, width)[slots]


def topk_moe_block(
  params, tokens, top_k, normalize_weights, *, return_aux=False, capacity_factor=None, data_axis=None
):
  """Apply single-device top-k routing to tokens of shape [batch, time, width].

  By default all assignments are kept. With capacity_factor, each expert keeps
  its earliest assignments up to that multiple of an even split.
  """
  num_experts = params.router.shape[-1]
  if not 1 <= top_k <= num_experts:
    raise ValueError("top_k must be between 1 and the number of experts")
  if capacity_factor is not None and capacity_factor <= 0:
    raise ValueError("capacity_factor must be positive")

  flat = tokens.reshape(-1, tokens.shape[-1])
  logits = jnp.matmul(flat, params.router, preferred_element_type=jnp.float32)
  probabilities = jax.nn.softmax(logits, axis=-1)
  selected_logits, expert_ids = jax.lax.top_k(logits, top_k)
  if normalize_weights:
    weights = jax.nn.softmax(selected_logits, axis=-1)
  else:
    weights = jnp.take_along_axis(probabilities, expert_ids, axis=-1)

  assignments = expert_ids.reshape(-1)
  order = jnp.argsort(assignments, stable=True)
  sorted_experts = assignments[order]
  token_index = order // top_k
  group_sizes = jnp.bincount(assignments, length=num_experts)
  experts = params.experts
  sorted_tokens = flat[token_index]
  block_size = 1024
  if capacity_factor is None and assignments.size >= block_size and num_experts > 1:
    outputs = _blocked_experts(experts, sorted_tokens, sorted_experts, group_sizes, block_size)
  else:
    capacity = flat.shape[0]
    if capacity_factor is not None:
      even_split = assignments.size / num_experts
      capacity = min(capacity, max(1, math.ceil(capacity_factor * even_split)))
    starts = jnp.cumsum(group_sizes) - group_sizes
    slots = jnp.arange(assignments.size) - starts[sorted_experts]
    # Slots at or past the capacity are out of bounds: dropped on write, zero on read.
    dispatched = jnp.zeros((num_experts, capacity, flat.shape[-1]), flat.dtype)
    dispatched = dispatched.at[sorted_experts, slots].set(sorted_tokens, mode="drop")
    hidden = jax.nn.silu(dispatched @ experts.w1) * (dispatched @ experts.w2)
    expert_outputs = hidden @ experts.w3
    outputs = expert_outputs.at[sorted_experts, slots].get(mode="fill", fill_value=0)

  gated = outputs * weights.reshape(-1)[order][:, None]
  routed = jnp.zeros(flat.shape, gated.dtype).at[token_index].add(gated).astype(outputs.dtype)
  output = routed.reshape(tokens.shape) + swiglu_block(params.shared, tokens)
  if not return_aux:
    return output

  # A uniform router has a load-balancing loss of one for any top-k.
  fractions = group_sizes / max(expert_ids.size, 1)
  mean_probabilities = probabilities.sum(axis=0) / max(flat.shape[0], 1)
  if data_axis is not None:
    # Equal-sized shards. Average both statistics before their product.
    fractions, mean_probabilities = jax.lax.pmean((fractions, mean_probabilities), data_axis)
  aux_loss = num_experts * jnp.sum(fractions * mean_probabilities)
  return output, aux_loss
