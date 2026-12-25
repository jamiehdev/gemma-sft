from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

import pytest


class _NoCudaDevice:
    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def device_count() -> int:
        return 0


HF_CACHE_VARIABLES = ("HF_HOME", "HF_XET_CACHE")


@pytest.fixture
def no_hf_cache_named() -> Iterator[None]:
    """Run a test on a machine that names no Hugging Face cache, and fail it if one is named afterwards.

    A test asks for this before its other fixtures. It is then torn down after them, when
    whatever they set for the test must be gone.
    """
    with pytest.MonkeyPatch.context() as environment:
        for name in HF_CACHE_VARIABLES:
            # delenv alone records nothing to restore for a variable that is not set
            environment.setenv(name, "")
            environment.delenv(name)
        yield
        assert [name for name in HF_CACHE_VARIABLES if name in os.environ] == []


@pytest.fixture
def modal_infer() -> ModuleType:
    pytest.importorskip("modal")
    from train import modal_infer

    return modal_infer


@pytest.fixture
def start_writer(modal_infer: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Callable[..., Any]]:
    """Start a GemmaWriter as one container holds it, with nothing loaded.

    `start_writer(adapter_run, model_id)` gives `call(method, *arguments)`, which runs a method
    of that one writer as plain Python: "load" is the container's start, and the others are
    requests to it.
    """
    from modal._utils.async_utils import synchronizer

    # a writer that loads a model points the Hugging Face caches at its container; these restore them after the test
    for name in HF_CACHE_VARIABLES:
        # delenv alone records nothing to restore for a variable that is not set
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    cls = modal_infer.GemmaWriter._get_user_cls()

    def start(adapter_run: str, model_id: str = "") -> Callable[..., Any]:
        writer = cls()
        writer.model_id = model_id
        writer.adapter_run = adapter_run

        def call(method: str, *arguments: Any) -> Any:
            return synchronizer._translate_in(getattr(cls, method)).raw_f(writer, *arguments)

        return call

    return start


@pytest.fixture(params=["PyTorch is not installed", "no CUDA GPU is available"])
def gpu_problem(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make this machine one that cannot run a model on a GPU, whatever it really has.

    The value is how the error a direct GPU command reports starts.
    """
    if request.param == "PyTorch is not installed":
        # a None module entry makes `import torch` raise
        monkeypatch.setitem(sys.modules, "torch", None)
    else:
        torch_without_cuda = ModuleType("torch")
        torch_without_cuda.cuda = _NoCudaDevice
        monkeypatch.setitem(sys.modules, "torch", torch_without_cuda)
    # reaching a model or tokenizer load fails on the import, not on a download
    monkeypatch.setitem(sys.modules, "transformers", None)
    return request.param
