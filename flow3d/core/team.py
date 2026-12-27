"""One run, shared by several workers on one computer. Chapter 20 explains the method.

The settings alone decide what a run learns. The number of workers only changes the time.
"""

import multiprocessing
import os
import signal
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

from flow3d.core.fit import CannotLearn, TimeIsUp
from flow3d.core.runs import NEXT, RunFolder, helper
from flow3d.core.settings import Settings, SettingsError


def check_team(settings: Settings, workers: int, device: str) -> None:
    """Refuse a team that cannot share the work evenly, or that has too few cards."""
    if workers < 1:
        raise SettingsError("--workers must be at least 1")
    if workers == 1:
        return
    parts, batch = settings.train.accumulate, settings.train.batch_size
    if parts % workers:
        even = max(1, round(batch * parts / workers))
        raise SettingsError(
            f"{workers} workers cannot share train.accumulate={parts} evenly. For about the same "
            f"number of shapes in a step, use: train.batch_size={even} train.accumulate={workers}"
        )
    if device == "mps":
        raise SettingsError("this computer has one graphics chip. Use --device cpu for a team")
    if device == "cuda" and torch.cuda.device_count() < workers:
        raise SettingsError(f"this computer has {torch.cuda.device_count()} cards, not {workers}")


def _share(path: Path, device: str, model_id: str, minutes: float | None):
    """What every worker does: open the run and train. Returns ("report" or "stopped", result)."""
    from flow3d.core.pipeline import Pipeline
    from flow3d.train.distributed import wait_for_all

    pipeline = Pipeline(RunFolder(path), device, model_id, (lambda _: None) if helper() else print)
    if minutes is not None:
        pipeline.stop_at = time.perf_counter() + minutes * 60
    wait_for_all()  # everybody has read the folder before the first worker changes it
    try:
        return "report", pipeline.run()
    except (KeyboardInterrupt, TimeIsUp, CannotLearn, SettingsError) as reason:
        return "stopped", reason  # all workers end together, so this is not a crash


@contextmanager
def pass_on_signals() -> Iterator[list[int]]:
    """Let the workers finish their step and save, when this program is asked to stop."""
    asked: list[int] = []

    def forward(number: int, _frame) -> None:
        asked.append(number)
        if sys.platform != "win32":  # there, Ctrl+C reaches every program by itself
            for worker in multiprocessing.active_children():
                os.kill(worker.pid, signal.SIGTERM)

    names = [n for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)]
    main_thread = threading.current_thread() is threading.main_thread()
    before = {n: signal.signal(getattr(signal, n), forward) for n in names if main_thread}
    try:
        yield asked
    finally:
        for name, handler in before.items():
            signal.signal(getattr(signal, name), handler)


def _correct_state(path: Path, state: str) -> None:
    """Write down how a run ended, when no worker was left to do it."""
    folder = RunFolder(path)
    if state in NEXT[folder.state]:
        folder.set_state(state)


def run_together(path: Path, device: str, model_id: str, minutes: float | None, workers: int):
    """Train a run folder with several workers. Returns the report, like Pipeline.run."""
    from flow3d.train.distributed import run_team

    with pass_on_signals() as asked:
        try:
            kind, result = run_team(_share, workers, device, path, device, model_id, minutes)
        except Exception:  # a worker crashed, or it was not yet ready to stop politely
            _correct_state(path, "stopped" if asked else "failed")
            if asked:
                raise KeyboardInterrupt from None
            raise
    if kind == "stopped":
        raise result
    return result
