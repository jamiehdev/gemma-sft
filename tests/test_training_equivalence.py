"""The live training config and code against a frozen trace of the baseline.

One tiny Gemma 3 is trained on the CPU through `train.sft.run_training`, with `batch_size`, `grad_accum`
and every other key of `configs/gemma3_12b_lora.toml` as they are now, apart from the few that
`live_equivalence_config` fixes. The examples of every optimizer step, the logged losses, the LoRA gradients
before every optimizer step and the saved adapter must match `tests/fixtures/baseline_equivalence.json`,
which the baseline commit produced. A change to the config or to the training code that keeps the training
mathematically the same passes; one that reorders, drops or reweights examples does not.

The fixture also holds the tolerances and how they were derived. It is written once:

    uv run --group train python -m tests.test_training_equivalence --freeze-baseline

That command refuses to replace an existing fixture, or to run on training code that differs from HEAD.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import platform
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")
# the Trainer and the saving of an adapter need these two
pytest.importorskip("accelerate")
safetensors_torch = pytest.importorskip("safetensors.torch")

from train import sft, sft_utils, train_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIVE_CONFIG_PATH = PROJECT_ROOT / "configs" / "gemma3_12b_lora.toml"
BASELINE_PATH = Path(__file__).resolve().parent / "fixtures" / "baseline_equivalence.json"
# the files whose baseline behaviour the fixture records
BASELINE_SOURCES = (
    "train/sft.py",
    "train/sft_utils.py",
    "train/train_config.py",
    "train/modal_app.py",
    "configs/gemma3_12b_lora.toml",
)

EFFECTIVE_BATCH_SIZE = 8
TRAIN_ROW_COUNT = 16
VAL_ROW_COUNT = 4
EPOCHS = 2
OPTIMIZER_STEPS = EPOCHS * TRAIN_ROW_COUNT // EFFECTIVE_BATCH_SIZE
# two epoch evaluations while training, then the evaluation of the saved adapter
EVALUATION_PASSES = EPOCHS + 1

SPECIAL_TOKENS = ("<pad>", "<eos>", "<bos>", "<unk>")
PROMPT_MARKERS = ("Notes:", "Post:")
LEXICON = (
    "alder", "birch", "cedar", "dune", "ember", "fjord", "glade", "heath",
    "inlet", "jetty", "kelp", "loam", "marsh", "nook", "orchard", "pond",
    "quarry", "reed", "shoal", "tarn", "upland", "vale", "weir", "yew",
)  # fmt: skip
NOTES_WORD_COUNTS = range(2, 11)
COMPLETION_WORD_COUNTS = range(6, 23)
MIN_WORDS = 5
MAX_WORDS = 30
# the tiny model's weights are whole multiples of two to this power
WEIGHT_EXPONENT = -28

# the Trainer's logged learning rate is plain Python arithmetic on the schedule, the same on every machine
LEARNING_RATE_RTOL = 1e-9
SPREAD_MULTIPLIER = 10.0
# the least each tolerance may be, whatever the repeat runs measured: see `TOLERANCE_RULE`
TOLERANCE_FLOORS = {
    "step_loss_max_abs": 2e-5,
    "eval_loss_max_abs": 2e-5,
    "grad_max_abs": 2e-6,
    "grad_max_rel_l2": 2e-5,
    "weight_max_abs": 2e-5,
}
TOLERANCE_RULE = (
    "tolerance = max(10 * repeat_runs.max_spread, floor), per measure. repeat_runs.max_spread is the largest "
    "difference between baseline runs of the same code at 1, 2 and 4 threads. The floor allows what a "
    "mathematically equal float32 computation can differ by when its sums are taken in another order "
    "(other micro-batch sizes, padding widths or kernels): it is at least 10 times the largest difference "
    "that reformulation_probes measured on the baseline code, and each run in `sensitivity`, which is not "
    "the same training, exceeds it by the factor recorded there."
)
FLOOR_MARGIN_OVER_PROBES = 10.0
REPEAT_RUN_THREADS = (1, 2, 4, 1, 2, 4)
PADDING_PROBE_MULTIPLE = 16
MICRO_BATCH_PROBE_SIZES = (2, 4, 8)

# the first example of the second optimizer step, the first step with a learning rate above zero
DROPPED_LABEL_EXAMPLE_INDEX = EFFECTIVE_BATCH_SIZE
# two train rows that the seeded shuffle puts in different optimizer steps
SWAPPED_TRAIN_ROWS = (0, 1)

Example = tuple[tuple[int, ...], tuple[int, ...]]


def _word_stream(seed: int) -> Iterator[str]:
    """Lexicon words from a linear congruential generator: the same on every Python and platform."""
    state = seed
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        yield LEXICON[(state >> 33) % len(LEXICON)]


def synthetic_rows(split_name: str, count: int, *, seed: int) -> list[dict[str, Any]]:
    """Rows with prompts of 4 to 12 words and completions of 6 to 22 words, so no two batches pad alike."""
    words = _word_stream(seed)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        notes_words = NOTES_WORD_COUNTS[(index * 5 + seed) % len(NOTES_WORD_COUNTS)]
        completion_words = COMPLETION_WORD_COUNTS[(index * 7 + seed) % len(COMPLETION_WORD_COUNTS)]
        notes = " ".join(next(words) for _ in range(notes_words))
        completion = " ".join(next(words) for _ in range(completion_words))
        rows.append(
            {
                "id": f"{split_name}-{index:02d}",
                "prompt_text": f"Notes:\n{notes}\n\nPost:\n",
                "completion_text": completion,
                "date": "2021-06-15",
                "word_count": completion_words,
            }
        )
    return rows


def train_rows() -> list[dict[str, Any]]:
    return synthetic_rows("train", TRAIN_ROW_COUNT, seed=3)


def val_rows() -> list[dict[str, Any]]:
    return synthetic_rows("val", VAL_ROW_COUNT, seed=11)


def _splitmix64(state: int) -> Iterator[int]:
    """Uniform 64-bit integers from Steele, Lea and Flood's SplitMix64: the same on every Python and platform."""
    mask = 2**64 - 1
    while True:
        state = (state + 0x9E3779B97F4A7C15) & mask
        mixed = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & mask
        yield mixed ^ (mixed >> 31)


def _initialise_portably(model: Any) -> None:
    """Give the model weights that are bit for bit the same on every platform.

    PyTorch draws normal numbers with other instructions on ARM than on x86, and their last bits differ. Here
    every matrix is uniform in [-2**-5, 2**-5), about as wide as Gemma's own initialisation. A weight is a
    24-bit integer times 2**WEIGHT_EXPONENT, which float32 holds exactly. Norm weights keep their constants.
    """
    integers = _splitmix64(0)
    with torch.no_grad():
        for name, parameter in sorted(model.named_parameters()):
            if parameter.ndim > 1:
                drawn = [
                    math.ldexp((next(integers) >> 40) - 2**23, WEIGHT_EXPONENT) for _ in range(parameter.numel())
                ]
                parameter.copy_(torch.tensor(drawn, dtype=torch.float32).reshape(parameter.shape))
            elif "bias" in name:
                parameter.zero_()


def build_tiny_gemma3() -> sft.CpuModel:
    """A Gemma 3 with two small text layers, arbitrary weights and a word tokenizer; the same weights every call."""
    vocab = {token: token_id for token_id, token in enumerate([*SPECIAL_TOKENS, *PROMPT_MARKERS, *LEXICON])}
    word_tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    word_tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=word_tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )
    gemma3_config = transformers.Gemma3Config(
        text_config={
            "vocab_size": len(vocab),
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "pad_token_id": vocab["<pad>"],
            "eos_token_id": vocab["<eos>"],
            "bos_token_id": vocab["<bos>"],
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
        },
        mm_tokens_per_image=4,
    )
    model = transformers.Gemma3ForConditionalGeneration(gemma3_config)
    _initialise_portably(model)
    return sft.CpuModel(model=model, tokenizer=tokenizer)


def live_equivalence_config() -> train_config.TrainConfig:
    """The run config as it is now, with only what a four-step CPU run on the synthetic rows needs replaced.

    `batch_size`, `grad_accum`, the LoRA shape and any key added to the config later stay as the file has them.
    """
    live = train_config.load_train_config(LIVE_CONFIG_PATH)
    return replace(
        live,
        run=replace(live.run, name="equivalence", seed=42, output_dir="adapters/equivalence"),
        data=replace(
            live.data,
            train_path="equivalence/train.jsonl",
            val_path="equivalence/val.jsonl",
            min_words=MIN_WORDS,
            max_words=MAX_WORDS,
        ),
        lora=replace(live.lora, dropout=0.0),
        training=replace(
            live.training,
            epochs=EPOCHS,
            learning_rate=1e-3,
            warmup_ratio=0.25,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            logging_steps=1,
        ),
    )


@dataclass(frozen=True)
class ParamSlot:
    """Where one LoRA tensor sits in the flat vectors of a trace."""

    name: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class Trace:
    """What one training run did, in the terms a mathematically equal run must reproduce."""

    base_model_sha256: str
    lora_param_layout: tuple[ParamSlot, ...]
    # one per optimizer step, as the Trainer logged them
    step_losses: tuple[float, ...]
    step_learning_rates: tuple[float, ...]
    # one per evaluation pass: each epoch, then the saved adapter
    eval_losses: tuple[float, ...]
    # per optimizer step, every LoRA gradient the optimizer was about to apply, flattened in layout order
    step_lora_grads: tuple[Any, ...]
    # the saved adapter, flattened in layout order
    final_lora_weights: Any
    # every training example without its padding, in the order the model saw them
    train_example_order: tuple[Example, ...]
    # per optimizer step, the sorted examples whose gradients it accumulated
    step_example_fingerprints: tuple[tuple[Example, ...], ...]
    # per evaluation pass, the sorted examples it scored
    eval_example_fingerprints: tuple[tuple[Example, ...], ...]


def _encode_float32(tensor: Any) -> str:
    return base64.b64encode(tensor.to(torch.float32).numpy().astype("<f4").tobytes()).decode("ascii")


def _decode_float32(encoded: str) -> Any:
    return torch.frombuffer(bytearray(base64.b64decode(encoded)), dtype=torch.float32)


def _examples_to_json(examples: Sequence[Example]) -> list[list[list[int]]]:
    return [[list(input_ids), list(labels)] for input_ids, labels in examples]


def _examples_from_json(raw: Sequence[Sequence[Sequence[int]]]) -> tuple[Example, ...]:
    return tuple((tuple(input_ids), tuple(labels)) for input_ids, labels in raw)


def trace_to_json(trace: Trace) -> dict[str, Any]:
    return {
        "base_model_sha256": trace.base_model_sha256,
        "lora_param_layout": [{"name": slot.name, "shape": list(slot.shape)} for slot in trace.lora_param_layout],
        "step_losses": list(trace.step_losses),
        "step_learning_rates": list(trace.step_learning_rates),
        "eval_losses": list(trace.eval_losses),
        "float32_encoding": "base64 of little-endian float32 values, tensors concatenated in lora_param_layout order",
        "step_lora_grads": [_encode_float32(grads) for grads in trace.step_lora_grads],
        "final_lora_weights": _encode_float32(trace.final_lora_weights),
        "example_encoding": "[input_ids, labels] of one example with its padding removed",
        "train_example_order": _examples_to_json(trace.train_example_order),
        "step_example_fingerprints": [_examples_to_json(step) for step in trace.step_example_fingerprints],
        "eval_example_fingerprints": [_examples_to_json(step) for step in trace.eval_example_fingerprints],
    }


def trace_from_json(raw: dict[str, Any]) -> Trace:
    return Trace(
        base_model_sha256=raw["base_model_sha256"],
        lora_param_layout=tuple(
            ParamSlot(name=slot["name"], shape=tuple(slot["shape"])) for slot in raw["lora_param_layout"]
        ),
        step_losses=tuple(raw["step_losses"]),
        step_learning_rates=tuple(raw["step_learning_rates"]),
        eval_losses=tuple(raw["eval_losses"]),
        step_lora_grads=tuple(_decode_float32(grads) for grads in raw["step_lora_grads"]),
        final_lora_weights=_decode_float32(raw["final_lora_weights"]),
        train_example_order=_examples_from_json(raw["train_example_order"]),
        step_example_fingerprints=tuple(_examples_from_json(step) for step in raw["step_example_fingerprints"]),
        eval_example_fingerprints=tuple(_examples_from_json(step) for step in raw["eval_example_fingerprints"]),
    )


def _unpadded_examples(batch: dict[str, Any]) -> list[Example]:
    """Each row of a batch as (input_ids, labels) at the attended positions only, whatever the padding width."""
    examples: list[Example] = []
    rows = zip(batch["input_ids"].tolist(), batch["labels"].tolist(), batch["attention_mask"].tolist(), strict=True)
    for input_ids, labels, attention_mask in rows:
        attended = [position for position, is_attended in enumerate(attention_mask) if is_attended]
        examples.append(
            (tuple(input_ids[position] for position in attended), tuple(labels[position] for position in attended))
        )
    return examples


def _lora_tensor_name(parameter_name: str) -> str:
    """The name PEFT saves a trainable parameter under: no adapter name, and no torch.compile wrapper prefix."""
    return parameter_name.removeprefix("_orig_mod.").replace(".default.", ".").replace(".default", "")


def _flatten(tensors: dict[str, Any], layout: Sequence[ParamSlot]) -> Any:
    return torch.cat([tensors[slot.name].detach().to(torch.float32).reshape(-1) for slot in layout])


class TraceRecorder(transformers.TrainerCallback):
    """Collects a run's batches, gradients and logged losses from outside the training code."""

    def __init__(self) -> None:
        self.train_example_order: list[Example] = []
        self.step_examples: list[tuple[Example, ...]] = []
        self.step_grads: list[dict[str, Any]] = []
        self.step_losses: list[float] = []
        self.step_learning_rates: list[float] = []
        self.eval_examples: list[tuple[Example, ...]] = []
        self.eval_losses: list[float] = []
        self._accumulating: list[Example] = []
        self._evaluating: list[Example] = []

    def record_training_batch(self, batch: dict[str, Any]) -> None:
        examples = _unpadded_examples(batch)
        self.train_example_order.extend(examples)
        self._accumulating.extend(examples)

    def record_evaluation_batch(self, batch: dict[str, Any]) -> None:
        self._evaluating.extend(_unpadded_examples(batch))

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
        # gradients are accumulated and clipped here: these are the values the optimizer applies
        self.step_grads.append(
            {
                _lora_tensor_name(name): parameter.grad.detach().to(device="cpu", dtype=torch.float32).clone()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            }
        )
        self.step_examples.append(tuple(sorted(self._accumulating)))
        self._accumulating = []

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
        if logs and "loss" in logs:
            self.step_losses.append(float(logs["loss"]))
            self.step_learning_rates.append(float(logs["learning_rate"]))

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: Any = None, **kwargs: Any) -> None:
        self.eval_losses.append(float(metrics["eval_loss"]))
        self.eval_examples.append(tuple(sorted(self._evaluating)))
        self._evaluating = []

    def trace(self, base_model_sha256: str, saved_adapter: dict[str, Any]) -> Trace:
        layout = tuple(ParamSlot(name=name, shape=tuple(saved_adapter[name].shape)) for name in sorted(saved_adapter))
        saved_names = {slot.name for slot in layout}
        for step_number, grads in enumerate(self.step_grads, start=1):
            if set(grads) != saved_names:
                raise AssertionError(
                    f"optimizer step {step_number} had gradients for {sorted(set(grads) ^ saved_names)[:4]}..., "
                    "which the saved adapter does not hold tensor for tensor"
                )
        return Trace(
            base_model_sha256=base_model_sha256,
            lora_param_layout=layout,
            step_losses=tuple(self.step_losses),
            step_learning_rates=tuple(self.step_learning_rates),
            eval_losses=tuple(self.eval_losses),
            step_lora_grads=tuple(_flatten(grads, layout) for grads in self.step_grads),
            final_lora_weights=_flatten(saved_adapter, layout),
            train_example_order=tuple(self.train_example_order),
            step_example_fingerprints=tuple(self.step_examples),
            eval_example_fingerprints=tuple(self.eval_examples),
        )


@contextmanager
def recording(recorder: TraceRecorder) -> Iterator[None]:
    """Attach the recorder to every Trainer built inside the block, without touching the training code."""
    trainer_class = transformers.Trainer
    original_init = trainer_class.__init__
    original_training_step = trainer_class.training_step
    original_prediction_step = trainer_class.prediction_step

    def init_with_recorder(trainer: Any, *args: Any, **kwargs: Any) -> None:
        original_init(trainer, *args, **kwargs)
        trainer.add_callback(recorder)

    def recorded_training_step(trainer: Any, model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        recorder.record_training_batch(inputs)
        return original_training_step(trainer, model, inputs, *args, **kwargs)

    def recorded_prediction_step(trainer: Any, model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        recorder.record_evaluation_batch(inputs)
        return original_prediction_step(trainer, model, inputs, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(trainer_class, "__init__", init_with_recorder)
        patches.setattr(trainer_class, "training_step", recorded_training_step)
        patches.setattr(trainer_class, "prediction_step", recorded_prediction_step)
        yield


def _state_sha256(model: Any) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().to(torch.float32).numpy().astype("<f4").tobytes())
    return digest.hexdigest()


def run_traced_training(
    config: train_config.TrainConfig,
    work_dir: Path,
    *,
    train: list[dict[str, Any]] | None = None,
    prepare_model: Callable[[Any], Any] | None = None,
) -> Trace:
    """Train the tiny Gemma 3 through the real `sft.run_training` and return what the run did.

    `work_dir` must not hold an earlier run. `prepare_model` changes the freshly built base model first.
    """
    cpu_model = build_tiny_gemma3()
    base_model_sha256 = _state_sha256(cpu_model.model)
    if prepare_model is not None:
        cpu_model = replace(cpu_model, model=prepare_model(cpu_model.model))
    rows = train_rows() if train is None else train
    validation = val_rows()
    inputs = sft.RunInputs(
        config=config,
        identity=train_config.identify_run(config, rows, validation),
        train_rows=rows,
        val_rows=validation,
    )
    recorder = TraceRecorder()
    adapter_dir = work_dir / "adapter"
    with recording(recorder):
        sft.run_training(inputs, checkpoints_dir=work_dir / "checkpoints", adapter_dir=adapter_dir, cpu_model=cpu_model)
    saved_adapter = safetensors_torch.load_file(adapter_dir / "adapter_model.safetensors")
    return recorder.trace(base_model_sha256, saved_adapter)


@dataclass(frozen=True)
class Spread:
    """The largest numeric differences between two traces of the same shape."""

    step_loss_max_abs: float
    eval_loss_max_abs: float
    grad_max_abs: float
    grad_max_rel_l2: float
    weight_max_abs: float

    def largest(self, other: Spread) -> Spread:
        return Spread(**{name: max(value, getattr(other, name)) for name, value in asdict(self).items()})


ZERO_SPREAD = Spread(0.0, 0.0, 0.0, 0.0, 0.0)


def _max_abs_difference(values: Sequence[float], reference: Sequence[float]) -> float:
    return max(abs(value - expected) for value, expected in zip(values, reference, strict=True))


def non_finite_numbers(trace: Trace) -> dict[str, str]:
    """The first NaN or infinity of each of a trace's numeric fields, by field name.

    `max` and `>` can both pass over a NaN, so this looks at every number before any of them is compared.
    """
    fields_of_vectors = {
        "step_losses": [trace.step_losses],
        "step_learning_rates": [trace.step_learning_rates],
        "eval_losses": [trace.eval_losses],
        "step_lora_grads": [grads.tolist() for grads in trace.step_lora_grads],
        "final_lora_weights": [trace.final_lora_weights.tolist()],
    }
    found: dict[str, str] = {}
    for name, vectors in fields_of_vectors.items():
        bad = next((value for vector in vectors for value in vector if not math.isfinite(value)), None)
        if bad is not None:
            found[name] = f"holds {bad}, which is not a finite number"
    return found


def measure_spread(trace: Trace, reference: Trace) -> Spread:
    """How far a trace's numbers are from the reference's; both must have the same steps, passes and layout.

    A number that is not finite, in either, is an error: no tolerance may be derived from it.
    """
    for run in (trace, reference):
        non_finite = non_finite_numbers(run)
        if non_finite:
            raise ValueError(f"a trace has numbers that are not finite: {non_finite}")
    grad_max_abs = 0.0
    grad_max_rel_l2 = 0.0
    for grads, reference_grads in zip(trace.step_lora_grads, reference.step_lora_grads, strict=True):
        difference = grads.double() - reference_grads.double()
        grad_max_abs = max(grad_max_abs, difference.abs().max().item())
        grad_max_rel_l2 = max(grad_max_rel_l2, (difference.norm() / reference_grads.double().norm()).item())
    weight_difference = trace.final_lora_weights.double() - reference.final_lora_weights.double()
    return Spread(
        step_loss_max_abs=_max_abs_difference(trace.step_losses, reference.step_losses),
        eval_loss_max_abs=_max_abs_difference(trace.eval_losses, reference.eval_losses),
        grad_max_abs=grad_max_abs,
        grad_max_rel_l2=grad_max_rel_l2,
        weight_max_abs=weight_difference.abs().max().item(),
    )


def derive_tolerances(max_spread: Spread) -> Spread:
    """`TOLERANCE_RULE`, applied to the largest spread the baseline repeat runs showed."""
    if not all(math.isfinite(measured) for measured in asdict(max_spread).values()):
        raise ValueError(f"no tolerance follows from a spread that is not finite: {max_spread}")
    return Spread(
        **{
            name: max(SPREAD_MULTIPLIER * measured, TOLERANCE_FLOORS[name])
            for name, measured in asdict(max_spread).items()
        }
    )


@dataclass
class Comparison:
    """Every way a trace differs from the reference, by check name; empty when the two runs are the same training."""

    mismatches: dict[str, str] = field(default_factory=dict)
    spread: Spread | None = None

    def describe(self) -> str:
        return "\n".join(f"{check}: {detail}" for check, detail in self.mismatches.items())


def _first_difference(values: Sequence[Any], reference: Sequence[Any]) -> str:
    if len(values) != len(reference):
        return f"{len(values)} entries, baseline has {len(reference)}"
    position = next(index for index, pair in enumerate(zip(values, reference, strict=True)) if pair[0] != pair[1])
    return f"entry {position} is {str(values[position])[:200]}, baseline has {str(reference[position])[:200]}"


def compare_traces(trace: Trace, reference: Trace, tolerances: Spread) -> Comparison:
    """Check a trace against the baseline's: the same examples exactly, the same numbers within the tolerances."""
    comparison = Comparison()
    mismatches = comparison.mismatches
    exact_checks = (
        "base_model_sha256",
        "lora_param_layout",
        "train_example_order",
        "step_example_fingerprints",
        "eval_example_fingerprints",
    )
    for check in exact_checks:
        values, expected = getattr(trace, check), getattr(reference, check)
        if values != expected:
            mismatches[check] = values if isinstance(values, str) else _first_difference(values, expected)

    per_step = (trace.step_losses, trace.step_learning_rates, trace.step_lora_grads, trace.step_example_fingerprints)
    step_counts = sorted({len(series) for series in per_step})
    if step_counts != [len(reference.step_losses)]:
        mismatches["optimizer_steps"] = f"{step_counts} optimizer steps, baseline has {len(reference.step_losses)}"
    if len(trace.eval_losses) != len(reference.eval_losses):
        mismatches["evaluation_passes"] = (
            f"{len(trace.eval_losses)} evaluation passes, baseline has {len(reference.eval_losses)}"
        )
    if mismatches.keys() & {"lora_param_layout", "optimizer_steps", "evaluation_passes"}:
        # no number of this run has a counterpart to compare with
        return comparison

    non_finite = {
        check: f"{owner} {detail}"
        for owner, run in (("the baseline", reference), ("this run", trace))
        for check, detail in non_finite_numbers(run).items()
    }
    if non_finite:
        mismatches.update(non_finite)
        return comparison

    learning_rate_error = max(
        abs(rate - expected) / max(abs(expected), 1e-12)
        for rate, expected in zip(trace.step_learning_rates, reference.step_learning_rates, strict=True)
    )
    if learning_rate_error > LEARNING_RATE_RTOL:
        mismatches["step_learning_rates"] = (
            f"{list(trace.step_learning_rates)}, baseline has {list(reference.step_learning_rates)}"
        )

    comparison.spread = measure_spread(trace, reference)
    measured, allowed = asdict(comparison.spread), asdict(tolerances)
    numeric_checks = {
        "step_losses": ("step_loss_max_abs",),
        "eval_losses": ("eval_loss_max_abs",),
        "step_lora_grads": ("grad_max_abs", "grad_max_rel_l2"),
        "final_lora_weights": ("weight_max_abs",),
    }
    for check, measures in numeric_checks.items():
        exceeded = [
            f"{name} {measured[name]:.3e} > {allowed[name]:.3e}" for name in measures if measured[name] > allowed[name]
        ]
        if exceeded:
            mismatches[check] = ", ".join(exceeded)
    return comparison


def swapped_rows_trace(config: train_config.TrainConfig, work_dir: Path) -> Trace:
    """The same training with two train rows in each other's place."""
    rows = train_rows()
    first, second = SWAPPED_TRAIN_ROWS
    rows[first], rows[second] = rows[second], rows[first]
    return run_traced_training(config, work_dir, train=rows)


def halved_accumulation_trace(config: train_config.TrainConfig, work_dir: Path) -> Trace:
    """The same training with four examples per optimizer step instead of eight."""
    halved = replace(config, training=replace(config.training, batch_size=1, grad_accum=EFFECTIVE_BATCH_SIZE // 2))
    return run_traced_training(halved, work_dir)


def dropped_label_trace(config: train_config.TrainConfig, work_dir: Path) -> Trace:
    """The same training and the same recorded batches, with one completion token of one example left out of the loss.

    The label is masked after the recorder has seen the batch, so only the losses, gradients and weights can tell.
    """
    trainer_class = transformers.Trainer
    original_training_step = trainer_class.training_step
    examples_seen = 0

    def training_step_without_one_label(
        trainer: Any, model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        nonlocal examples_seen
        row = DROPPED_LABEL_EXAMPLE_INDEX - examples_seen
        batch_rows = inputs["labels"].shape[0]
        examples_seen += batch_rows
        if 0 <= row < batch_rows:
            supervised = (inputs["labels"][row] != sft_utils.IGNORE_INDEX).nonzero().flatten()
            inputs["labels"][row, supervised[-1]] = sft_utils.IGNORE_INDEX
        return original_training_step(trainer, model, inputs, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patches:
        # under the recorder's own wrapper, which `run_traced_training` installs around this one
        patches.setattr(trainer_class, "training_step", training_step_without_one_label)
        return run_traced_training(config, work_dir)


NEGATIVE_CONTROLS: dict[str, Callable[[train_config.TrainConfig, Path], Trace]] = {
    "reordered_examples": swapped_rows_trace,
    "four_examples_per_optimizer_step": halved_accumulation_trace,
    "one_completion_label_dropped": dropped_label_trace,
}


@dataclass(frozen=True)
class Baseline:
    trace: Trace
    tolerances: Spread
    raw: dict[str, Any]


def load_baseline(path: Path = BASELINE_PATH) -> Baseline:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Baseline(
        trace=trace_from_json(raw["trace"]),
        tolerances=Spread(**raw["tolerances"]["values"]),
        raw=raw,
    )


@pytest.fixture(scope="module")
def baseline() -> Baseline:
    return load_baseline()


@pytest.fixture(scope="module")
def live_config() -> train_config.TrainConfig:
    return live_equivalence_config()


@pytest.fixture(scope="module")
def live_trace(live_config: train_config.TrainConfig, tmp_path_factory: pytest.TempPathFactory) -> Trace:
    return run_traced_training(live_config, tmp_path_factory.mktemp("live"))


def test_synthetic_rows_vary_in_prompt_and_completion_length() -> None:
    rows = [*train_rows(), *val_rows()]
    prompt_lengths = {len(row["prompt_text"].split()) for row in train_rows()}
    completion_lengths = {row["word_count"] for row in train_rows()}

    assert (len(train_rows()), len(val_rows())) == (TRAIN_ROW_COUNT, VAL_ROW_COUNT)
    assert (min(prompt_lengths), max(prompt_lengths)) == (4, 12)
    assert (min(completion_lengths), max(completion_lengths)) == (6, 22)
    # every optimizer step pads and weights something: no eight rows could share one length
    assert len(prompt_lengths) >= 8
    assert len(completion_lengths) == TRAIN_ROW_COUNT
    assert all(MIN_WORDS <= row["word_count"] <= MAX_WORDS for row in rows)


def test_tiny_model_weights_come_from_integers_alone() -> None:
    # the published first outputs of SplitMix64 seeded with 0
    integers = _splitmix64(0)
    assert [next(integers) for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]

    for name, parameter in build_tiny_gemma3().model.named_parameters():
        multiples = torch.ldexp(parameter.detach().double(), torch.tensor(-WEIGHT_EXPONENT))
        assert torch.equal(multiples, multiples.round()), name


def test_live_config_keeps_eight_examples_per_optimizer_step(live_config: train_config.TrainConfig) -> None:
    assert live_config.training.batch_size * live_config.training.grad_accum == EFFECTIVE_BATCH_SIZE


def test_live_training_matches_the_frozen_baseline(live_trace: Trace, baseline: Baseline) -> None:
    comparison = compare_traces(live_trace, baseline.trace, baseline.tolerances)

    assert len(live_trace.step_losses) == OPTIMIZER_STEPS
    assert len(live_trace.eval_losses) == EVALUATION_PASSES
    assert comparison.mismatches == {}, (
        f"the live config and training code no longer train as the baseline did:\n{comparison.describe()}\n"
        f"baseline environment: {baseline.raw['baseline']['environment']}\nthis environment: {_environment()}"
    )


def test_fixture_tolerances_are_the_rule_applied_to_its_repeat_runs(baseline: Baseline) -> None:
    raw_tolerances = baseline.raw["tolerances"]
    max_spread = Spread(**baseline.raw["repeat_runs"]["max_spread"])

    assert raw_tolerances["floors"] == TOLERANCE_FLOORS
    assert raw_tolerances["spread_multiplier"] == SPREAD_MULTIPLIER
    assert baseline.tolerances == derive_tolerances(max_spread)
    assert sorted(baseline.raw["repeat_runs"]["num_threads"]) == sorted(REPEAT_RUN_THREADS)


def test_comparator_rejects_reordered_examples(
    live_config: train_config.TrainConfig, baseline: Baseline, tmp_path: Path
) -> None:
    comparison = compare_traces(swapped_rows_trace(live_config, tmp_path), baseline.trace, baseline.tolerances)

    # the two rows are in different optimizer steps, so the order, the sets and the numbers all move
    assert {"train_example_order", "step_example_fingerprints", "step_losses", "step_lora_grads"} <= set(
        comparison.mismatches
    )


def test_comparator_rejects_another_effective_batch_size(
    live_config: train_config.TrainConfig, baseline: Baseline, tmp_path: Path
) -> None:
    comparison = compare_traces(halved_accumulation_trace(live_config, tmp_path), baseline.trace, baseline.tolerances)

    # every example is still seen in the same order: only the optimizer steps give the run away
    assert "train_example_order" not in comparison.mismatches
    assert {"optimizer_steps", "step_example_fingerprints"} <= set(comparison.mismatches)


def test_comparator_rejects_one_dropped_completion_label(
    live_config: train_config.TrainConfig, baseline: Baseline, tmp_path: Path
) -> None:
    comparison = compare_traces(dropped_label_trace(live_config, tmp_path), baseline.trace, baseline.tolerances)

    # the recorded batches are the baseline's, so this run is told apart by its numbers alone
    assert set(comparison.mismatches) == {"step_losses", "eval_losses", "step_lora_grads", "final_lora_weights"}


def _with_number(trace: Trace, field_name: str, value: float) -> Trace:
    """The trace with one number of one field replaced: the last of its last vector."""
    numbers = getattr(trace, field_name)
    if field_name == "final_lora_weights":
        changed = numbers.clone()
        changed[-1] = value
        return replace(trace, final_lora_weights=changed)
    last = value
    if field_name == "step_lora_grads":
        last = numbers[-1].clone()
        last[-1] = value
    return replace(trace, **{field_name: (*numbers[:-1], last)})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "field_name", ["step_losses", "step_learning_rates", "eval_losses", "step_lora_grads", "final_lora_weights"]
)
def test_a_number_that_is_not_finite_never_matches_and_never_makes_a_tolerance(
    baseline: Baseline, field_name: str, value: float
) -> None:
    broken = _with_number(baseline.trace, field_name, value)

    for trace, reference in ((broken, baseline.trace), (baseline.trace, broken), (broken, broken)):
        assert set(compare_traces(trace, reference, baseline.tolerances).mismatches) == {field_name}
        with pytest.raises(ValueError, match="not finite"):
            measure_spread(trace, reference)
    with pytest.raises(ValueError, match="not finite"):
        derive_tolerances(replace(ZERO_SPREAD, grad_max_abs=value))


def _environment() -> dict[str, str]:
    packages = ("torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{package: metadata.version(package) for package in packages},
    }


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _run_at_threads(config: train_config.TrainConfig, scratch_dir: Path, name: str, num_threads: int) -> Trace:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        return run_traced_training(config, scratch_dir / name)
    finally:
        torch.set_num_threads(previous_threads)


def _padding_probe_trace(config: train_config.TrainConfig, work_dir: Path) -> Trace:
    """The baseline with every batch padded on to a multiple of 16 tokens: equal mathematics, other tensor shapes."""
    collate = sft._collate_completion_only

    def collate_to_multiple(features: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, Any]:
        batch = collate(features, pad_token_id)
        extra = -batch["input_ids"].shape[1] % PADDING_PROBE_MULTIPLE
        fills = {"input_ids": pad_token_id, "labels": sft_utils.IGNORE_INDEX, "attention_mask": 0}
        return {key: torch.nn.functional.pad(batch[key], (0, extra), value=fill) for key, fill in fills.items()}

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(sft, "_collate_completion_only", collate_to_multiple)
        return run_traced_training(config, work_dir)


def _float64_probe_trace(config: train_config.TrainConfig, work_dir: Path) -> Trace:
    """The baseline computed in float64 from the same float32 start: how far float32 rounding moves the run."""
    return run_traced_training(config, work_dir, prepare_model=lambda model: model.double())


def _micro_batch_trace(
    config: train_config.TrainConfig, work_dir: Path, batch_size: int, *, eval_batch_size: int | None
) -> Trace:
    """The baseline's eight examples per optimizer step, taken `batch_size` at a time.

    The baseline evaluates with its training batch size. `eval_batch_size` keeps the evaluation batches at
    another size, and None leaves them at `batch_size`.
    """
    build_training_arguments = sft.build_training_arguments

    def build_with_eval_batch_size(*args: Any, **kwargs: Any) -> Any:
        training_arguments = build_training_arguments(*args, **kwargs)
        if eval_batch_size is not None:
            training_arguments.per_device_eval_batch_size = eval_batch_size
        return training_arguments

    training = replace(config.training, batch_size=batch_size, grad_accum=EFFECTIVE_BATCH_SIZE // batch_size)
    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(sft, "build_training_arguments", build_with_eval_batch_size)
        return run_traced_training(replace(config, training=training), work_dir)


def _reformulation_probes(config: train_config.TrainConfig, scratch_dir: Path) -> dict[str, Trace]:
    """Runs of the baseline code that are the same training, computed another way."""
    probes = {
        f"padded_to_multiple_of_{PADDING_PROBE_MULTIPLE}": _padding_probe_trace(config, scratch_dir / "padding"),
        "float64_arithmetic": _float64_probe_trace(config, scratch_dir / "float64"),
    }
    for batch_size in MICRO_BATCH_PROBE_SIZES:
        name = f"micro_batches_of_{batch_size}_evaluated_as_the_baseline"
        probes[name] = _micro_batch_trace(
            config, scratch_dir / name, batch_size, eval_batch_size=config.training.batch_size
        )
    return probes


def _evaluation_in_batches_trace(config: train_config.TrainConfig, work_dir: Path) -> Trace:
    """The baseline's training in one batch of eight per optimizer step, evaluated in batches of eight too.

    The gradients are the baseline's. The evaluation loss is not: the Trainer averages each batch over its
    tokens and then the batches over their rows, which weights the rows of a batch by their length.
    """
    return _micro_batch_trace(config, work_dir, EFFECTIVE_BATCH_SIZE, eval_batch_size=None)


def _format_json(value: Any, indent: int = 0) -> str:
    """JSON with one line per key, and each list of numbers or examples on a line of its own."""
    if isinstance(value, dict) and value:
        pad = " " * (indent + 2)
        entries = (f"{pad}{json.dumps(key)}: {_format_json(item, indent + 2)}" for key, item in value.items())
        return "{\n" + ",\n".join(entries) + "\n" + " " * indent + "}"
    if isinstance(value, list) and any(isinstance(item, dict) for item in value):
        pad = " " * (indent + 2)
        return (
            "[\n" + ",\n".join(f"{pad}{_format_json(item, indent + 2)}" for item in value) + "\n" + " " * indent + "]"
        )
    return json.dumps(value)


def freeze_baseline(path: Path = BASELINE_PATH) -> dict[str, Any]:
    """Run the baseline, measure its repeat-run spread, derive the tolerances and write the fixture once."""
    if path.exists():
        raise FileExistsError(f"{path} is the frozen baseline and is not replaced; it is written once")
    if _git("status", "--porcelain", "--", *BASELINE_SOURCES):
        raise RuntimeError(f"the baseline is HEAD's training code, and one of {BASELINE_SOURCES} differs from it")
    config = live_equivalence_config()
    if config.training.batch_size * config.training.grad_accum != EFFECTIVE_BATCH_SIZE:
        raise RuntimeError(f"the baseline config must train on {EFFECTIVE_BATCH_SIZE} examples per optimizer step")

    with tempfile.TemporaryDirectory(prefix="gemma-sft-equivalence-") as scratch:
        scratch_dir = Path(scratch)
        reference_threads, *repeat_threads = REPEAT_RUN_THREADS
        reference = _run_at_threads(config, scratch_dir, "reference", reference_threads)
        repeat_spreads = [
            measure_spread(_run_at_threads(config, scratch_dir, f"repeat-{index}", num_threads), reference)
            for index, num_threads in enumerate(repeat_threads)
        ]
        max_spread = ZERO_SPREAD
        for spread in repeat_spreads:
            max_spread = max_spread.largest(spread)
        tolerances = derive_tolerances(max_spread)

        probe_reports: dict[str, Any] = {}
        probe_max_spread = ZERO_SPREAD
        for name, probe in _reformulation_probes(config, scratch_dir).items():
            comparison = compare_traces(probe, reference, tolerances)
            if comparison.mismatches or comparison.spread is None:
                raise RuntimeError(
                    f"the tolerances reject {name}, which is the same training:\n{comparison.describe()}"
                )
            probe_reports[name] = asdict(comparison.spread)
            probe_max_spread = probe_max_spread.largest(comparison.spread)
        for measure, probed in asdict(probe_max_spread).items():
            if TOLERANCE_FLOORS[measure] < FLOOR_MARGIN_OVER_PROBES * probed:
                raise RuntimeError(
                    f"the floor of {measure} is {TOLERANCE_FLOORS[measure]:.1e}, under "
                    f"{FLOOR_MARGIN_OVER_PROBES:g} times the {probed:.3e} a reformulation probe measured"
                )

        sensitivity: dict[str, Any] = {}
        controls = {**NEGATIVE_CONTROLS, "evaluation_in_batches_of_eight": _evaluation_in_batches_trace}
        for name, run_control in controls.items():
            comparison = compare_traces(run_control(config, scratch_dir / name), reference, tolerances)
            if not comparison.mismatches:
                raise RuntimeError(f"the tolerances accept {name}, which is not the same training")
            report: dict[str, Any] = {"rejected_by": sorted(comparison.mismatches)}
            if comparison.spread is not None:
                report["spread"] = asdict(comparison.spread)
                report["times_the_tolerance"] = {
                    measure: value / getattr(tolerances, measure)
                    for measure, value in asdict(comparison.spread).items()
                }
            sensitivity[name] = report

    payload = {
        "description": (
            "Frozen trace of the baseline training code and config on a tiny CPU Gemma 3, with the repeat-run "
            "spread and the tolerances tests/test_training_equivalence.py compares the live code against. "
            "Written once by `python -m tests.test_training_equivalence --freeze-baseline`; never edited."
        ),
        "baseline": {
            "commit": _git("rev-parse", "HEAD"),
            "source_sha256": {
                source: hashlib.sha256((PROJECT_ROOT / source).read_bytes()).hexdigest() for source in BASELINE_SOURCES
            },
            "environment": _environment(),
            "num_threads": reference_threads,
            "config": train_config.config_to_dict(config),
        },
        "repeat_runs": {
            "what": "each run is the unmodified baseline again at the given thread count, compared with the trace below",
            "num_threads": [reference_threads, *repeat_threads],
            "spread_vs_reference": [
                {"num_threads": num_threads, **asdict(spread)}
                for num_threads, spread in zip(repeat_threads, repeat_spreads, strict=True)
            ],
            "max_spread": asdict(max_spread),
        },
        "reformulation_probes": {
            "what": (
                "the baseline code run in a mathematically equal way, compared with the trace below: the "
                "float32 differences a faithful change to the training code may show"
            ),
            **probe_reports,
            "max_spread": asdict(probe_max_spread),
        },
        "tolerances": {
            "rule": TOLERANCE_RULE,
            "spread_multiplier": SPREAD_MULTIPLIER,
            "floors": TOLERANCE_FLOORS,
            "values": asdict(tolerances),
            "learning_rate_rtol": LEARNING_RATE_RTOL,
        },
        "sensitivity": {
            "what": (
                "runs that are not the same training, compared with the trace below under the tolerances above: "
                "the checks that reject each, and its differences as multiples of the tolerances"
            ),
            **sensitivity,
        },
        "trace": trace_to_json(reference),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_format_json(payload) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the frozen baseline of the training equivalence test, once.")
    parser.add_argument("--freeze-baseline", action="store_true", required=True)
    parser.parse_args(argv)
    payload = freeze_baseline()
    report = {
        key: payload[key] for key in ("baseline", "repeat_runs", "reformulation_probes", "tolerances", "sensitivity")
    }
    print(_format_json(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
