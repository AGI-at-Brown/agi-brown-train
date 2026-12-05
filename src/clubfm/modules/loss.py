"""Next-token training losses."""

import jax
import jax.numpy as jnp


# Per-token cross-entropy, averaged over batch and time.
def cross_entropy(logits, target_ids):
  # logsumexp minus the target logit equals -log_softmax at the target, without building a
  # one-hot [batch, time, vocab] label tensor or keeping the full log-softmax.
  logits = logits.astype(jnp.float32)
  target_logits = jnp.take_along_axis(logits, target_ids[..., None], axis=-1)[..., 0]
  return (jax.nn.logsumexp(logits, axis=-1) - target_logits).mean()
