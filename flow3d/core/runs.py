"""Run folders, checkpoints, and stopping and resuming.

A run folder holds settings.toml, state.json, log.jsonl, checkpoints/, images/ and report.json.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from flow3d.core.settings import Settings, load

NEXT = {
    "created": {"running", "failed"},
    "running": {"done", "stopped", "failed"},
    "stopped": {"running"},
    "failed": {"running"},
    "done": set(),
}


def code_version() -> str:
    """The git commit of this code, with "-changed" after it when files differ from the commit.

    "unknown" outside a git folder.
    """
    try:
        done = subprocess.run(
            ["git", "describe", "--always", "--exclude=*", "--abbrev=40", "--dirty=-changed"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return done.stdout.strip() or "unknown"


def helper() -> bool:
    """True for every worker of a team except the first. Only the first one writes files."""
    team = torch.distributed
    return team.is_available() and team.is_initialized() and team.get_rank() > 0


def _replace(temporary: Path, path: Path) -> None:
    """Put a finished file in place. It is on the disk first, in case the machine disappears."""
    with open(temporary, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(temporary, path)


def _write_safely(path: Path, text: str) -> None:
    """Write a file so that a crash can never leave half of it behind."""
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    _replace(temporary, path)


class RunFolder:
    """One training run on disk."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not (self.path / "state.json").exists():
            raise FileNotFoundError(f"{path} is not a run folder: it has no state.json")
        self.settings = load(self.path / "settings.toml")
        self._facts = json.loads((self.path / "state.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ making and opening

    @classmethod
    def create(cls, settings: Settings, root: Path | str = "runs") -> "RunFolder":
        """Make a new folder named after the run. A number is added when the name is taken."""
        root, name, extra = Path(root), settings.run.name, 1
        while (root / name).exists():
            extra += 1
            name = f"{settings.run.name}-{extra}"
        path = root / name
        for part in ("checkpoints", "images"):
            (path / part).mkdir(parents=True)
        settings.save(path / "settings.toml")
        facts = {
            "state": "created",
            "finished_stages": [],
            "seconds": {},
            "code_version": code_version(),
        }
        _write_safely(path / "state.json", json.dumps(facts, indent=2))
        return cls(path)

    # ------------------------------------------------------------------ state

    @property
    def state(self) -> str:
        """created, running, stopped, failed or done."""
        return self._facts["state"]

    def set_state(self, state: str) -> None:
        """Move to a new state. Only sensible moves are allowed."""
        if state == self.state:
            return
        if state not in NEXT[self.state]:
            raise ValueError(f"a run cannot go from {self.state!r} to {state!r}")
        self._facts["state"] = state
        self._save_facts()

    def finished(self, stage: str) -> bool:
        """True when a stage is complete, so a resumed run can skip it."""
        return stage in self._facts["finished_stages"]

    def finish(self, stage: str) -> None:
        """Mark a stage as complete."""
        if not self.finished(stage):
            self._facts["finished_stages"].append(stage)
            self._save_facts()

    def report(self) -> dict:
        """The saved report of a finished run."""
        return json.loads((self.path / "report.json").read_text(encoding="utf-8"))

    def seconds_by_stage(self) -> dict[str, float]:
        """Time spent on each stage."""
        return dict(self._facts["seconds"])

    def seconds(self, stage: str | None = None) -> float:
        """Time spent on one stage, or on all of them, over every session."""
        spent = self._facts["seconds"]
        return sum(spent.values()) if stage is None else spent.get(stage, 0.0)

    def add_seconds(self, stage: str, seconds: float) -> None:
        """Add time spent on a stage."""
        self._facts["seconds"][stage] = self.seconds(stage) + seconds
        self._save_facts()

    @property
    def code_version(self) -> str:
        """The code version that started this run."""
        return self._facts["code_version"]

    def _save_facts(self) -> None:
        if helper():
            return
        _write_safely(self.path / "state.json", json.dumps(self._facts, indent=2))

    # ------------------------------------------------------------------ log

    def log(self, stage: str, step: int, **values) -> None:
        """Add one line of numbers to log.jsonl."""
        if helper():
            return
        line = json.dumps({"stage": stage, "step": step, **values})
        with open(self.path / "log.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    def read_log(self, stage: str | None = None) -> list[dict]:
        """All logged lines, or only those of one stage."""
        path = self.path / "log.jsonl"
        if not path.exists():
            return []
        texts = [x for x in path.read_text(encoding="utf-8").splitlines() if x]
        lines = []
        for number, text in enumerate(texts, start=1):
            try:
                lines.append(json.loads(text))
            except json.JSONDecodeError:
                if number < len(texts):
                    raise
                # A program that was killed can leave half a line at the end. Forget it.
        return [x for x in lines if stage is None or x["stage"] == stage]

    def cut_log(self, stage: str, step: int) -> None:
        """Forget lines after a step. A resumed run writes them again."""
        if helper():
            return
        kept = [x for x in self.read_log() if x["stage"] != stage or x["step"] <= step]
        _write_safely(self.path / "log.jsonl", "".join(json.dumps(x) + "\n" for x in kept))

    # ------------------------------------------------------------------ checkpoints

    def checkpoint(self, stage: str) -> Path:
        """Where the checkpoint of a stage lives."""
        return self.path / "checkpoints" / f"{stage}.safetensors"

    def _older(self, stage: str) -> Path:
        """The checkpoint before the newest one, in case the newest cannot be read."""
        return self.path / "checkpoints" / f"{stage}.previous.safetensors"

    def newest(self, stage: str) -> tuple[dict[str, torch.Tensor], dict[str, str]] | None:
        """The newest checkpoint that can be read, or None. A cloud disk may hold a broken one."""
        for path in (self.checkpoint(stage), self._older(stage)):
            try:
                return load_checkpoint(path)
            except (FileNotFoundError, SafetensorError):
                continue
        return None

    def steps_done(self, stage: str) -> int:
        """The step of the newest readable checkpoint, without loading its weights."""
        for path in (self.checkpoint(stage), self._older(stage)):
            try:
                with safe_open(str(path), framework="pt") as f:
                    return int((f.metadata() or {}).get("step", 0))
            except (OSError, SafetensorError):
                continue
        return 0

    def drop_older(self) -> None:
        """Free the space of the second checkpoints. Called when the run is complete."""
        for path in (self.path / "checkpoints").glob("*.previous.safetensors"):
            path.unlink()

    def save(self, stage: str, step: int, tensors: dict[str, torch.Tensor], card: str) -> Path:
        """Save tensors with the settings and data that made them. Keeps one older version."""
        from flow3d.train.distributed import first_worker_first

        path = self.checkpoint(stage)
        with first_worker_first():  # the others go on when the file is there
            if not helper():
                self._write_checkpoint(path, stage, step, tensors, card)
        return path

    def _write_checkpoint(self, path: Path, stage: str, step: int, tensors: dict, card: str):
        facts = {
            "step": str(step),
            "settings_sha256": self.settings.sha256(),
            "data_card": card,
            "code_version": self.code_version,
        }
        # Copies, because the format refuses tensors that share memory.
        plain = {k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}
        temporary = path.with_name(path.name + ".partial")
        save_file(plain, temporary, metadata=facts)
        if path.exists():
            os.replace(path, self._older(stage))
        _replace(temporary, path)

    def load(self, stage: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """Read a checkpoint: its tensors and its facts."""
        return load_checkpoint(self.checkpoint(stage))


def load_checkpoint(path: Path | str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read tensors and facts from a safetensors file."""
    if not Path(path).exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    with safe_open(str(path), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, dict(f.metadata() or {})


class Stopwatch:
    """Counts the time of one session of a stage."""

    def __init__(self, run: RunFolder, stage: str):
        self.run, self.stage, self.start = run, stage, time.perf_counter()

    def minutes(self) -> float:
        """Total minutes of this stage, earlier sessions included."""
        return (self.run.seconds(self.stage) + time.perf_counter() - self.start) / 60

    def bank(self) -> None:
        """Store the time so far."""
        now = time.perf_counter()
        self.run.add_seconds(self.stage, now - self.start)
        self.start = now
