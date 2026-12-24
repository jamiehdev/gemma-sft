# gemma-sft

Fine-tunes Gemma 3 12B to turn rough notes into short posts. Training runs on a Modal GPU, and generation runs locally on a Mac with MLX.

## Setup

You need [uv](https://docs.astral.sh/uv/), a [Modal](https://modal.com) account and an Apple silicon Mac. The local model is a 7 GB download.

```bash
uv sync --all-extras
uv run modal token new
```

## Train

Add your own `data/sft_train.jsonl` and `data/sft_val.jsonl`, with one example per line. This row only shows the fields. Its post is cut short, so it would fail the checks:

```json
{"id": "1", "prompt_text": "Notes:\nyour notes\n\nPost:\n", "completion_text": "The finished post.\n---\n", "date": "2019-04-02", "word_count": 210}
```

A real `completion_text` must be 180 to 275 words, and `word_count` must match it, not counting the closing `---`. `date` must be `2021-12-31` or earlier. The two files must not share an `id` or a post.

The model, data paths, seed and hyperparameters are set in `configs/gemma3_12b_lora.toml`. Check the config and data locally, then train:

```bash
uv run train/modal_train_gemma12b.py \
  --config configs/gemma3_12b_lora.toml \
  --dry-run

uv run modal run train/modal_train_gemma12b.py \
  --config configs/gemma3_12b_lora.toml
```

The LoRA adapter is downloaded to `adapters/gemma3-12b-sft/peft`.

## Generate

Convert the LoRA adapter to MLX, then generate from each `dev` note in `prompts/notes.jsonl`. Each note gets one row, and the row is marked `failed` with empty `text` if no attempt passes the checks. The output file is overwritten unless you pass `--resume`:

```bash
uv run python -m train.peft_to_mlx \
  --input-dir adapters/gemma3-12b-sft/peft \
  --output-dir adapters/gemma3-12b-sft/mlx

uv run python -m scripts.generate \
  --mlx-model mlx-community/gemma-3-12b-pt-4bit-text \
  --adapter-path adapters/gemma3-12b-sft/mlx \
  --zero-shot \
  --out runs/posts_mlx.jsonl
```

To generate a batch on the Modal GPU instead, which overwrites its output file:

```bash
uv run modal run train/modal_infer.py \
  --adapter-run gemma3-12b-sft \
  --output-jsonl runs/posts_modal.jsonl
```

Code is MIT licensed. Gemma is covered by the [Gemma terms](https://ai.google.dev/gemma/terms).
