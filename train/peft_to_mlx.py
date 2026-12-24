from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import mlx.core as mx

try:
    from train import adapter_lock
except ImportError:
    import adapter_lock

# mlx-lm adapter_config num_layers value that applies LoRA to every entry of model.layers
MLX_ALL_LAYERS = -1
GEMMA3_TEXT_LORA_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]

PEFT_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?"
    r"(?:model\.language_model|language_model\.model)\.layers\.(?P<layer>\d+)\."
    r"(?P<suffix>self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)"
    r"\.lora_(?P<ab>[AB])(?:\.[^.]+)?\.weight$"
)


def convert_peft_key_to_mlx(peft_key: str) -> tuple[str, str, int]:
    match = PEFT_KEY_RE.match(peft_key)
    if match is None:
        raise ValueError(
            f"Unsupported or non-text PEFT adapter key: {peft_key!r}. "
            "Expected (model.language_model|language_model.model).layers.<N>."
            "(self_attn.(q|k|v|o)_proj|mlp.(gate|up|down)_proj).lora_[AB].weight"
        )
    layer_idx = int(match.group("layer"))
    suffix = match.group("suffix")
    ab = match.group("ab")
    mlx_key = f"language_model.model.layers.{layer_idx}.{suffix}.lora_{ab.lower()}"
    return mlx_key, ab, layer_idx


def convert_peft_state_dict(
    peft_weights: dict[str, mx.array],
    peft_config: dict[str, Any],
    *,
    num_layers: int | None = None,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Convert PEFT LoRA tensors to an mlx-lm adapter.

    mlx-lm applies LoRA to the last ``num_layers`` entries of ``model.layers`` and wraps
    every layer when the count is -1. Wrapped modules that the adapter does not target
    keep mlx-lm's zero-initialised lora_b and contribute no delta.

    num_layers is the base model's total decoder layer count. When given, the written
    count runs from the lowest adapted layer to the end of the model. When omitted, the
    written count is -1, which is correct for a base model of any depth.
    """
    if not peft_weights:
        raise ValueError("PEFT adapter weights dictionary is empty")

    rank = int(peft_config["r"])
    alpha = float(peft_config["lora_alpha"])
    dropout = float(peft_config.get("lora_dropout", 0.0))
    if rank <= 0:
        raise ValueError(f"Invalid LoRA rank: {rank}")

    mlx_weights: dict[str, mx.array] = {}
    factors_by_module: dict[tuple[int, str], set[str]] = {}

    for peft_key, tensor in peft_weights.items():
        mlx_key, ab, layer_idx = convert_peft_key_to_mlx(peft_key)
        if tensor.ndim != 2:
            raise ValueError(f"Expected 2D LoRA tensor for {peft_key!r}, got shape {tuple(tensor.shape)}")
        if ab == "A" and tensor.shape[0] != rank:
            raise ValueError(
                f"PEFT lora_A {peft_key!r} shape {tuple(tensor.shape)} does not match rank {rank}"
            )
        if ab == "B" and tensor.shape[1] != rank:
            raise ValueError(
                f"PEFT lora_B {peft_key!r} shape {tuple(tensor.shape)} does not match rank {rank}"
            )
        if mlx_key in mlx_weights:
            raise ValueError(f"Duplicate converted MLX key: {mlx_key!r}")

        # PEFT: lora_A is (r, in), lora_B is (out, r).
        # MLX LoRALinear: lora_a is (in, r), lora_b is (r, out).
        mlx_weights[mlx_key] = mx.transpose(tensor)
        suffix = mlx_key.split(f"layers.{layer_idx}.", 1)[1].rsplit(".", 1)[0]
        factors_by_module.setdefault((layer_idx, suffix), set()).add(ab)

    unpaired = sorted(
        f"layers.{layer_idx}.{suffix} (missing lora_{'B' if factors == {'A'} else 'A'})"
        for (layer_idx, suffix), factors in factors_by_module.items()
        if factors != {"A", "B"}
    )
    if unpaired:
        raise ValueError(f"PEFT adapter has unpaired LoRA factors: {', '.join(unpaired)}")

    if num_layers is None:
        mlx_num_layers = MLX_ALL_LAYERS
    else:
        layer_indices = [layer_idx for layer_idx, _ in factors_by_module]
        max_layer_idx = max(layer_indices)
        if num_layers <= max_layer_idx:
            raise ValueError(f"num_layers ({num_layers}) must be > max adapted layer index ({max_layer_idx})")
        mlx_num_layers = num_layers - min(layer_indices)

    seen_target_suffixes = {suffix for _, suffix in factors_by_module}
    ordered_keys = [key for key in GEMMA3_TEXT_LORA_KEYS if key in seen_target_suffixes]

    mlx_config: dict[str, Any] = {
        "fine_tune_type": "lora",
        "num_layers": mlx_num_layers,
        "lora_parameters": {
            "rank": rank,
            "dropout": dropout,
            "scale": alpha / rank,
            "keys": ordered_keys,
        },
    }
    return mlx_weights, mlx_config


def convert_peft_dir_to_mlx(
    input_dir: Path,
    output_dir: Path,
    *,
    num_layers: int | None = None,
) -> dict[str, Any]:
    config_path = input_dir / "adapter_config.json"
    weights_path = input_dir / "adapter_model.safetensors"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing PEFT config: {config_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing PEFT weights: {weights_path}")

    # a download replaces input_dir as a whole and holds the same lock: the config and weights read
    # here are one adapter's, and an output_dir inside input_dir is not replaced while half-written
    with adapter_lock.exclusive(input_dir):
        peft_config = json.loads(config_path.read_text(encoding="utf-8"))
        peft_weights = mx.load(str(weights_path))
        mlx_weights, mlx_config = convert_peft_state_dict(
            peft_weights,
            peft_config,
            num_layers=num_layers,
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(output_dir / "adapters.safetensors"), mlx_weights)
        (output_dir / "adapter_config.json").write_text(
            json.dumps(mlx_config, indent=2) + "\n",
            encoding="utf-8",
        )
    return mlx_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a Gemma-3-12B-pt PEFT LoRA adapter into mlx-lm 0.32.2 format."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with adapter_model.safetensors.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination directory for MLX adapter.")
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Total decoder layers in the base model (default: apply LoRA to every layer).",
    )
    args = parser.parse_args(argv)
    mlx_config = convert_peft_dir_to_mlx(
        args.input_dir,
        args.output_dir,
        num_layers=args.num_layers,
    )
    print(
        json.dumps(
            {
                "input_dir": str(args.input_dir),
                "output_dir": str(args.output_dir),
                "num_layers": mlx_config["num_layers"],
                "lora_parameters": mlx_config["lora_parameters"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
