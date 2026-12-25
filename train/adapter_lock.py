"""Advisory lock on one local adapter directory, for what replaces it, converts it to MLX or loads it."""

from __future__ import annotations

import fcntl
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class _HeldByThread(threading.local):
    def __init__(self) -> None:
        self.lock_dirs: set[Path] = set()


_held = _HeldByThread()


@contextmanager
def exclusive(adapter_dir: Path) -> Iterator[None]:
    """Hold the lock of a local adapter directory, waiting while another process or thread holds it.

    A training run or a download exchanges the whole directory for a new one; a conversion reads
    the adapter in it and writes mlx/ inside it; a load reads its config, then its weights. Each
    holds this lock, so none runs in the middle of another.

    The lock is flock on the directory that contains adapter_dir: that directory stays the same
    file while adapter_dir is exchanged, and locking it leaves no lock file behind. A thread that
    holds the lock enters again without waiting, because a second flock would wait on its own first.
    """
    lock_dir = adapter_dir.resolve().parent
    if lock_dir in _held.lock_dirs:
        yield
        return
    descriptor = os.open(lock_dir, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        _held.lock_dirs.add(lock_dir)
        try:
            yield
        finally:
            _held.lock_dirs.remove(lock_dir)
    finally:
        # closing the descriptor releases the lock
        os.close(descriptor)
