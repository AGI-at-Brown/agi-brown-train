# 350M model

The FineWeb-Edu 350M Qwen Flash Next model (~328M parameters, ~158M used per token), trained on
10B tokens of FineWeb-Edu plus Stack code; 0.905 bits per byte on FineWeb-Edu validation. Its
shape and training run are described in [qwen_flash_next_350m.toml](qwen_flash_next_350m.toml),
which both the evaluation tools and the trainer read. The weights are shared outside git as an
exported bf16 file, `fineweb-edu-350m.msgpack` below (655 MB).

Run every command from the repository root.

## Evaluate and sample

The 130M tools work for any config, so use them with this one:

```bash
uv run python -m experiments.models_130m.generate \
  experiments/models_350m/qwen_flash_next_350m.toml fineweb-edu-350m.msgpack "The water cycle is"

uv run python -m experiments.models_130m.bpb --out bpb.jsonl --dataset NAME=validation.parquet \
  --clubfm web350 experiments/models_350m/qwen_flash_next_350m.toml fineweb-edu-350m.msgpack
```

See [models_130m/README.md](../models_130m/README.md) for the others (autocomplete, harness).

## Train further from these weights

`--init-weights` starts training from a weights file instead of a random initialization, with a
fresh Adam state. It accepts an exported weights file or a full training checkpoint, and the
config must describe the same model shape.

```bash
uv run python -m experiments.pretraining.qwen_flash_next \
  --config experiments/models_350m/qwen_flash_next_350m.toml \
  --init-weights fineweb-edu-350m.msgpack \
  --dataset-path my-data.parquet --output runs/my-run/full.msgpack --steps 1000
```

Set `lr` and `num_train_steps` in a copy of the config, or `--steps` on the command line.
Loading code: `clubfm.training.checkpoint.load_params`.

What main's trainer does not have yet:

- A learning-rate schedule. The rate is constant.
- A loss mask. The loss covers every token; supervised fine-tuning that trains only on replies
  needs its own loss.
