"""Profile Qwen 130M pretraining with --dataset-path or synthetic tokens.
Uses all visible local devices by default, with the configured batch size per device.
Local: bash <(ssh szeng26@ssh.cs.brown.edu "cat ~/agi-brown-train/view_qwen.sh")
"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import jax
import numpy as np
from jax.sharding import Mesh

from clubfm.training.trainer import load_trainconfig, train_loop


def synthetic_batches(cfg):
  rng = np.random.default_rng(0)
  for _ in range(cfg.num_train_steps):
    ids = rng.integers(cfg.weight_cfg.V, size=(cfg.batch_size, cfg.weight_cfg.T + 1), dtype=np.int32)
    yield {"observed_ids": ids[:, :-1], "target_ids": ids[:, 1:]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--dataset-path", help="Parquet shard, directory, or prepared text file")
  parser.add_argument("--num-devices", type=int, default=jax.local_device_count())
  args = parser.parse_args()
  devices = jax.local_devices()
  if not 1 <= args.num_devices <= len(devices):
    parser.error(f"--num-devices must be between 1 and {len(devices)}")
  devices = devices[:args.num_devices]
  mesh = Mesh(np.array(devices), ("data",)) if len(devices) > 1 else None
  path = Path(__file__).parent / "experiments/models_130m/qwen_flash_next_130m.toml"
  cfg = load_trainconfig(path).replace(num_train_steps=6)
  cfg = cfg.replace(batch_size=cfg.batch_size * len(devices))
  print(f"Devices: {devices}, global batch: {cfg.batch_size}, distributed MoE: {mesh is not None}")
  batches = None
  if args.dataset_path:
    cfg = cfg.replace(dataset_path=args.dataset_path)
  else:
    print("Using synthetic tokens for pretraining")
    batches = synthetic_batches(cfg)

  with ExitStack() as trace, ExitStack() as step_trace:
    def on_step(step, state):
      jax.block_until_ready(state)
      step_trace.close()
      if step == 1:
        # Exclude compilation and the first update.
        trace.enter_context(jax.profiler.trace("artifacts/profiles/qwen"))
      if step < cfg.num_train_steps:
        step_trace.enter_context(jax.profiler.StepTraceAnnotation("train", step_num=step + 1))

    train_loop(cfg, mesh=mesh, batches=batches, on_step=on_step)


if __name__ == "__main__":
  main()
