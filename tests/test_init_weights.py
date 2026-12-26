"""Starting training from saved weights (`--init-weights`)."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.serialization import msgpack_restore, msgpack_serialize, to_state_dict

from clubfm.models.qwen_flash_next import Config, init_params
from clubfm.training.checkpoint import load_params
from clubfm.training.trainer import TrainConfig, init_train_state, train_loop, train_step

MODEL = dict(
  B=1, L=4, D=16, F=32, N=2, K=1, H=8, V=12, T=8, rope_theta=10000.0, eos_token_id=0,
  linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
  linear_value_head_dim=8, gated_delta_chunk_size=4, indexer_n_heads=2, indexer_head_dim=8,
  indexer_budget=4, rotary_dim=8, num_experts=4, num_experts_per_tok=2,
  moe_intermediate_size=8, shared_expert_intermediate_size=8,
)


def _batch(cfg):
  ids = (np.arange(cfg.T + 1, dtype=np.int32) * 5 % (cfg.V - 1) + 1)[None, :]
  return {"observed_ids": jnp.asarray(ids[:, :-1]), "target_ids": jnp.asarray(ids[:, 1:])}


def _saved_weights(tmp_path, cfg):
  params = init_params(cfg, jax.random.key(7))
  path = tmp_path / "weights.msgpack"
  path.write_bytes(msgpack_serialize(to_state_dict(params)))
  return params, path


def test_train_loop_starts_from_init_params_with_a_fresh_optimizer(tmp_path):
  cfg = Config(**MODEL)
  train_cfg = TrainConfig(
    epochs=1, lr=0.001, vocab={}, num_train_steps=1, dataset_path="", batch_size=1, weight_cfg=cfg
  )
  _, path = _saved_weights(tmp_path, cfg)
  batch = _batch(cfg)

  _, expected = train_step(train_cfg, init_train_state(cfg, load_params(cfg, path)), batch)
  _, random_start = train_step(train_cfg, init_train_state(cfg), batch)
  logged = []
  state, _ = train_loop(
    train_cfg, batches=[batch], on_log=lambda step, loss: logged.append(loss),
    init_params=load_params(cfg, path),
  )

  # The first step's loss is the saved model's loss, not the random initialization's.
  np.testing.assert_allclose(logged[0], expected["train_loss"], rtol=1e-5)
  assert abs(float(expected["train_loss"]) - float(random_start["train_loss"])) > 1e-3
  assert int(state.opt["step"]) == 1


CONFIG = """
[architecture]
name = "qwen_flash_next"

[model]
{model}

[training]
epochs = 1
lr = 0.001
num_train_steps = 1
dataset_path = ""

[vocab]
{vocab}
"""


def _toml_value(value):
  return repr(value).lower() if isinstance(value, bool) else repr(value)


@pytest.fixture
def launcher_files(tmp_path):
  cfg = Config(**MODEL)
  model = "\n".join(f"{key} = {_toml_value(value)}" for key, value in MODEL.items())
  vocab = "\n".join(f'{chr(ord("a") + i)} = {i + 1}' for i in range(cfg.V - 1))
  config = tmp_path / "model.toml"
  config.write_text(CONFIG.format(model=model, vocab=vocab))
  dataset = tmp_path / "train.txt"
  dataset.write_text("abcdefghi\nbcdefghij\n")
  return cfg, config, dataset


def _run_launcher(monkeypatch, *args):
  from experiments.pretraining import qwen_flash_next

  monkeypatch.setattr(sys, "argv", ["qwen_flash_next", *map(str, args)])
  qwen_flash_next.main()


def test_launcher_init_weights_trains_from_the_given_weights(monkeypatch, tmp_path, launcher_files):
  cfg, config, dataset = launcher_files
  params, weights = _saved_weights(tmp_path, cfg)
  output = tmp_path / "out" / "full.msgpack"

  _run_launcher(
    monkeypatch, "--config", config, "--dataset-path", dataset, "--output", output,
    "--steps", 1, "--init-weights", weights,
  )

  trained = load_params(cfg, output)
  assert int(msgpack_restore(output.read_bytes())["opt"]["step"]) == 1
  # One Adam step at lr 1e-3 moves each parameter by about 1e-3 at most; a random
  # initialization would differ from the saved weights by far more.
  for start, end in zip(jax.tree.leaves(params), jax.tree.leaves(trained), strict=True):
    assert float(jnp.max(jnp.abs(start - end))) < 2e-3


def test_launcher_rejects_a_missing_init_weights_file(monkeypatch, tmp_path, launcher_files):
  _, config, dataset = launcher_files
  with pytest.raises(SystemExit):
    _run_launcher(
      monkeypatch, "--config", config, "--dataset-path", dataset,
      "--output", tmp_path / "full.msgpack", "--init-weights", tmp_path / "missing.msgpack",
    )


def test_launcher_rejects_weights_of_a_different_shape(monkeypatch, tmp_path, launcher_files):
  cfg, config, dataset = launcher_files
  _, weights = _saved_weights(tmp_path, cfg.replace(D=32))
  with pytest.raises(ValueError, match="does not match"):
    _run_launcher(
      monkeypatch, "--config", config, "--dataset-path", dataset,
      "--output", tmp_path / "full.msgpack", "--init-weights", weights,
    )
