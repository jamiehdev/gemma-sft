# gemma-sft

Fine-tunes Gemma 3 12B with LoRA to turn rough notes into short posts. Training runs on your own NVIDIA GPU or on a Modal GPU. Generation runs on either, or on a Mac with MLX.

## Setup

You need [uv](https://docs.astral.sh/uv/). Install the dependencies for where the model will run:

```bash
# a machine with an NVIDIA GPU
uv sync --group train

# an Apple silicon Mac, for MLX generation (the model is a 7 GB download)
uv sync --extra mlx

# optional: a Modal account, for runs on a Modal GPU
uv sync --extra modal
uv run modal token new
```

## Train

`configs/gemma3_12b_lora.toml` sets the model, data paths, data limits (`min_words`, `max_words`, `max_date`), seed and hyperparameters. Its batch settings fit an 80 GB GPU. For a smaller one, set `batch_size = 1`, `grad_accum = 8` and `activation_checkpointing = true`, which is untested on those GPUs.

Training reads `data/sft_train.jsonl` and `data/sft_val.jsonl`, with one example per line. `examples/` holds a sample of each, which only shows the format and won't train a useful model. This command overwrites files of the same name in `data/`:

```bash
mkdir -p data && cp examples/sft_*.jsonl data/
```

In your own rows, `completion_text` must have `min_words` to `max_words` words, and `word_count` must match it, not counting the closing `---`. `date` must be `max_date` or earlier. The two files must not share an `id` or a post.

Check the config and data, then train on this machine's GPU:

```bash
uv run --group train python -m train.sft --config configs/gemma3_12b_lora.toml --dry-run
uv run --group train python -m train.sft --config configs/gemma3_12b_lora.toml
```

Or train on a Modal GPU:

```bash
uv run --extra modal modal run train/modal_app.py --config configs/gemma3_12b_lora.toml
```

The direct run writes the LoRA adapter to `adapters/gemma3-12b-sft/peft`, and the Modal run downloads it there.

## Generate

Each route generates from the `dev` notes in `prompts/notes.jsonl`. Each note gets one row, and the row is marked `failed` with empty `text` if no attempt passes the checks.

On a Mac, convert the adapter to MLX, then generate. The output file is overwritten unless you pass `--resume`:

```bash
uv run --extra mlx python -m train.peft_to_mlx \
  --input-dir adapters/gemma3-12b-sft/peft \
  --output-dir adapters/gemma3-12b-sft/mlx

uv run --extra mlx python -m scripts.generate \
  --mlx-model mlx-community/gemma-3-12b-pt-4bit-text \
  --adapter-path adapters/gemma3-12b-sft/mlx \
  --zero-shot \
  --out runs/posts_mlx.jsonl
```

On this machine's NVIDIA GPU, or on a Modal GPU. Both overwrite their output file, and both load the base model the adapter was trained on unless `--model-id` names another. The Modal command loads the adapter that a Modal training run saved on Modal's volume, not the local `peft` directory:

```bash
uv run --group train python -m train.infer --adapter-dir adapters/gemma3-12b-sft/peft --output-jsonl runs/posts_gpu.jsonl

uv run --extra modal modal run train/modal_infer.py --adapter-run gemma3-12b-sft --output-jsonl runs/posts_modal.jsonl
```

Code is MIT licensed.
