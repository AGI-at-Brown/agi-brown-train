import jax
import jax.numpy as jnp
import numpy as np

from clubfm.modules.embedding import embed_tokens
from clubfm.modules.loss import cross_entropy


def _one_hot_embed(embed, tokens):
  return jnp.einsum("vd,btv->btd", embed, jax.nn.one_hot(tokens, embed.shape[0]))


def _one_hot_cross_entropy(logits, target_ids):
  labels = jax.nn.one_hot(target_ids, logits.shape[-1])
  return -(labels * jax.nn.log_softmax(logits)).sum(-1).mean()


def test_embed_tokens_matches_one_hot_matmul_and_its_gradient():
  embed = jax.random.normal(jax.random.PRNGKey(0), (50, 8))
  tokens = jax.random.randint(jax.random.PRNGKey(1), (3, 7), 0, 50)
  np.testing.assert_allclose(embed_tokens(embed, tokens), _one_hot_embed(embed, tokens), rtol=1e-6)

  def grad_of(fn):
    return jax.grad(lambda e: (fn(e, tokens) ** 2).sum())(embed)

  np.testing.assert_allclose(grad_of(embed_tokens), grad_of(_one_hot_embed), rtol=1e-5, atol=1e-6)


def test_cross_entropy_matches_one_hot_version_and_its_gradient():
  logits = 5 * jax.random.normal(jax.random.PRNGKey(2), (3, 7, 50))
  targets = jax.random.randint(jax.random.PRNGKey(3), (3, 7), 0, 50)
  np.testing.assert_allclose(
    cross_entropy(logits, targets), _one_hot_cross_entropy(logits, targets), rtol=1e-6
  )
  np.testing.assert_allclose(
    jax.grad(cross_entropy)(logits, targets),
    jax.grad(_one_hot_cross_entropy)(logits, targets),
    rtol=1e-5, atol=1e-7,
  )


def test_cross_entropy_accepts_bf16_logits():
  logits = jax.random.normal(jax.random.PRNGKey(4), (2, 4, 16))
  targets = jnp.zeros((2, 4), jnp.int32)
  loss = cross_entropy(logits.astype(jnp.bfloat16), targets)
  assert loss.dtype == jnp.float32
  np.testing.assert_allclose(loss, cross_entropy(logits, targets), rtol=2e-2)
