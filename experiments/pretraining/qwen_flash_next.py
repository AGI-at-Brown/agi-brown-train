"""Train Qwen Flash Next on local text or Parquet, or stream Common Crawl."""

import argparse
import logging
from contextlib import ExitStack, closing, nullcontext
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import jax
import numpy as np
from flax.serialization import to_bytes
from jax.sharding import Mesh

from clubfm.data.sources.common_crawl import (
  DEFAULT_CRAWL,
  DEFAULT_MAX_BYTES,
  pack_batches,
  stream_documents,
)
from clubfm.training.checkpoint import load_params
from clubfm.training.trainer import load_trainconfig, train_loop

logger = logging.getLogger(__name__)


def save_checkpoint(path, state):
  path.parent.mkdir(parents=True, exist_ok=True)
  with NamedTemporaryFile(dir=path.parent, delete=False) as checkpoint:
    temporary = Path(checkpoint.name)
    try:
      checkpoint.write(to_bytes(state))
      checkpoint.close()
      temporary.replace(path)
    finally:
      temporary.unlink(missing_ok=True)


def main():
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=Path("configs/cluster/qwen_flash_next.toml"))
  source = parser.add_mutually_exclusive_group()
  source.add_argument(
    "--dataset-path", type=Path, help="Local text file, Parquet shard, or Parquet directory"
  )
  source.add_argument("--common-crawl", action="store_true")
  parser.add_argument("--crawl", default=DEFAULT_CRAWL)
  parser.add_argument("--crawl-bytes", type=int, default=DEFAULT_MAX_BYTES)
  parser.add_argument("--output", type=Path, required=True, help="Final training-state checkpoint")
  parser.add_argument("--steps", type=int)
  parser.add_argument("--checkpoint-every", type=int, default=1000)
  parser.add_argument("--log-every", type=int, help="Steps between loss reports (default 50); each report is the mean since the last")
  parser.add_argument("--wandb", action="store_true", help="Log training loss to Weights & Biases")
  parser.add_argument(
    "--wandb-profile", action="store_true",
    help="Enable W&B and upload a JAX trace of up to five training steps after step 1",
  )
  parser.add_argument("--tiny", action="store_true")
  parser.add_argument("--num-devices", type=int, default=1)
  parser.add_argument("--batch-size-per-device", type=int, help="Override the model's B setting")
  parser.add_argument(
    "--init-weights", type=Path,
    help="Start from these weights (exported .msgpack or full checkpoint) with a fresh optimizer",
  )
  args = parser.parse_args()
  if args.steps is not None and args.steps <= 0:
    parser.error("--steps must be positive")
  if args.batch_size_per_device is not None and args.batch_size_per_device <= 0:
    parser.error("--batch-size-per-device must be positive")

  if args.checkpoint_every <= 0:
    parser.error("--checkpoint-every must be positive")
  if args.log_every is not None and args.log_every <= 0:
    parser.error("--log-every must be positive")
  if args.output.exists():
    parser.error(f"Checkpoint already exists: {args.output}")
  if args.init_weights is not None and not args.init_weights.is_file():
    parser.error(f"--init-weights file not found: {args.init_weights}")

  logger.info("Discovering JAX devices")
  devices = jax.local_devices()
  if not 1 <= args.num_devices <= len(devices):
    parser.error(f"--num-devices must be between 1 and {len(devices)}")
  mesh = None
  if args.num_devices > 1:
    mesh = Mesh(np.array(devices[:args.num_devices]), ("data",))

  logger.info("Using JAX devices %s", devices[:args.num_devices])
  logger.info("Loading training config and tokenizer from settings in %s", args.config)
  cfg = load_trainconfig(args.config, tiny=args.tiny)
  dataset_path = args.dataset_path or cfg.dataset_path
  local_shard_directory = bool(dataset_path) and Path(dataset_path).is_dir()
  if not args.common_crawl and not local_shard_directory and (
    not dataset_path or not Path(dataset_path).is_file()
  ):
    parser.error("provide --common-crawl or an existing dataset file or Parquet directory")
  cfg = cfg.replace(dataset_path=str(dataset_path))
  if args.steps is not None:
    cfg = cfg.replace(num_train_steps=args.steps)

  batch_size_per_device = args.batch_size_per_device or cfg.batch_size
  cfg = cfg.replace(batch_size=batch_size_per_device * args.num_devices)
  init_params = None
  if args.init_weights is not None:
    logger.info("Loading initial weights from %s", args.init_weights)
    init_params = load_params(cfg.weight_cfg, args.init_weights)

  latest = args.output.with_suffix(".latest" + args.output.suffix)
  log_every = args.log_every or 50
  logger.info("Global batch size %d, sequence length %d, loss interval %d steps",
              cfg.batch_size, cfg.weight_cfg.T, log_every)

  def checkpoint_periodically(step, state):
    if step % args.checkpoint_every == 0:
      logger.info("Saving checkpoint at step %d to %s", step, latest)
      save_checkpoint(latest, state)

  if args.common_crawl:
    eos = cfg.weight_cfg.eos_token_id
    if args.crawl_bytes <= 0:
      parser.error("--crawl-bytes must be positive")
    if cfg.tokenizer is None or eos is None or cfg.vocab_size > cfg.weight_cfg.V:
      parser.error("Common Crawl requires a tokenizer, an EOS token, and a matching model V")

  tracking = nullcontext()
  if args.wandb or args.wandb_profile:
    import wandb

    logger.info("Initializing Weights & Biases")
    tracking = wandb.init()

  with tracking as run, ExitStack() as resources, ExitStack() as trace:
    def log_loss(step, loss):
      run.log({"train_loss": loss}, step=step)

    on_log = log_loss if run is not None else None
    profile_dir = None
    profiled_steps = 0

    def profile_step(step, state):
      nonlocal profile_dir, profiled_steps
      if step == 1:
        jax.block_until_ready(state)
        profile_dir = resources.enter_context(TemporaryDirectory(prefix="qwen-jax-profile-"))
        trace.enter_context(jax.profiler.trace(profile_dir, create_perfetto_trace=True))
      elif step <= 6:
        profiled_steps += 1
        if step == 6:
          jax.block_until_ready(state)
          trace.close()

    def on_step(step, state):
      if args.common_crawl or local_shard_directory:
        checkpoint_periodically(step, state)
      if args.wandb_profile:
        profile_step(step, state)

    if args.common_crawl:
      logger.info("Training on Common Crawl %s with a byte budget of %s and step limit %s",
                  args.crawl, f"{args.crawl_bytes:,}", args.steps)
      with closing(stream_documents(args.crawl, args.crawl_bytes)) as documents:
        packed = pack_batches(
          documents, cfg.tokenizer, batch_size=cfg.batch_size,
          sequence_length=cfg.weight_cfg.T, eos_token_id=eos,
        )
        batches = packed if args.steps is None else islice(packed, args.steps)

        state, _ = train_loop(
          cfg, mesh=mesh, batches=batches, on_step=on_step,
          log_every=log_every, on_log=on_log, init_params=init_params,
        )
    else:
      logger.info("Training on dataset %s", dataset_path)
      state, _ = train_loop(
        cfg, mesh=mesh, on_step=on_step, log_every=log_every, on_log=on_log,
        init_params=init_params,
      )
    if profile_dir is not None:
      if profiled_steps < 5:
        jax.block_until_ready(state)
        trace.close()
      if profiled_steps:
        artifact = wandb.Artifact(f"jax-profile-{run.id}", type="profile")
        artifact.add_dir(profile_dir)
        run.log_artifact(artifact)
      else:
        logger.warning("JAX profiling requires at least two training steps")
    logger.info("Saving final checkpoint to %s", args.output)
    save_checkpoint(args.output, state)
  logger.info("Training complete")


if __name__ == "__main__":
  main()
