# %% [markdown]
# # Run This Course on a Free Cloud Computer
#
# This notebook works on Google Colab, on Kaggle and on your own computer. It gets the project, runs one job, and keeps the result in a safe place.
#
# **Did the session end too early?** Open the notebook again and run all cells again. Training goes on from the last saved point, at most 5 minutes before the end.
#
# Before you start, choose a graphics card if you want one:
#
# - Colab: *Runtime → Change runtime type → T4 GPU*
# - Kaggle: *Settings → Accelerator → GPU T4 x2*, and switch *Internet* on
#
# No lesson needs a graphics card. A T4 only helps in chapters 00, 07, 10, 11, 18, 19, 21 and 22.
#
# Free time on a graphics card is short. So do the slow preparation without one: run `"prepare"` first, then choose the card, and run `"train"` with the same `COMMAND`.
#
# ## 1. Choose what to do
#
# | TASK | What happens |
# |---|---|
# | `"train"` | Runs `COMMAND`, saves every few minutes, and continues an earlier run |
# | `"prepare"` | Makes the training shapes and photos for `COMMAND`, and saves them beside the runs. It needs no graphics card |
# | `"lesson"` | Runs the chapter in `CHAPTER` from top to bottom |
# | `"tests"` | Runs all fast tests |
# | `"build"` | Checks that all generated pages and notebooks are up to date |

# %%
TASK = "train"
COMMAND = "milestone m2"  # any flow3d command that trains, with its settings
CHAPTER = "ch04"
SESSION_MINUTES = 660  # save and stop after 11 hours, before the 12-hour limit
SOURCE = "https://github.com/truongpx396/flow-3d-latent-from-scratch.git"
VERSION = "main"  # a branch or tag

# %% [markdown]
# ## 2. Find a safe place for the results
#
# The disk of a cloud computer is deleted after the session. So the runs go somewhere else:
#
# - **Colab** keeps them in your Google Drive, in the folder `flow3d-runs`. It asks for your permission first. A lesson or a test keeps nothing, so it does not ask.
# - **Kaggle** keeps them as the output of this notebook. Use *Save Version → Save & Run All*. To continue later, add that output with *Add Input*, and this cell copies it back.

# %%
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path


def find_places() -> tuple[str, Path, Path]:
    """Name of the service, folder for the code, folder for the runs."""
    if "COLAB_RELEASE_TAG" in os.environ:
        if TASK not in ("train", "prepare"):
            return "Colab", Path("/content/flow3d"), Path("/content/flow3d-runs")
        from google.colab import drive

        try:
            drive.mount("/content/drive")
        except ValueError as problem:  # such as "mount failed", even after you have allowed it
            raise SystemExit(f"Google Drive: {problem}. Run this cell again.") from None
        return "Colab", Path("/content/flow3d"), Path("/content/drive/MyDrive/flow3d-runs")
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "Kaggle", Path("/tmp/flow3d"), Path("/kaggle/working/flow3d-runs")
    return "this computer", Path("flow3d-code").resolve(), Path("flow3d-runs").resolve()


def bring_back(earlier: Path, runs: Path) -> None:
    """Copy runs from an earlier session, unless they are here already."""
    for state in sorted(earlier.rglob("state.json")):
        target = runs / state.parent.name
        if not target.exists():
            shutil.copytree(state.parent, target)
            print("brought back", target.name)


SERVICE, CODE, RUNS = find_places()
RUNS.mkdir(parents=True, exist_ok=True)
if SERVICE == "Kaggle":
    bring_back(Path("/kaggle/input"), RUNS)
print(f"{SERVICE}: code in {CODE}, runs in {RUNS}")

# %% [markdown]
# ## 3. Get the project
#
# The first time takes a few minutes, because PyTorch is a large download. The function `call` starts a program and shows what it prints. When you press the stop button, it asks the program to save first. `show_picture` displays the pictures of a lesson.

# %%
def show_picture(line: str) -> None:
    """Display the picture that a lesson has just saved."""
    found = re.match(r"\[(?:picture|3D shape)\] (\S+)\.\w+:", line)
    for path in CODE.glob(f"*/{CHAPTER}*/output/{found[1]}.png") if found else []:
        from IPython.display import Image, display

        display(Image(filename=str(path)))


def call(*words, check: bool = True) -> int:
    """Run a program inside the project folder, and show its output line by line."""
    folder = CODE if CODE.exists() else None
    program = subprocess.Popen(
        [str(w) for w in words], cwd=folder, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},  # show each line at once
    )
    try:
        for line in program.stdout:
            print(line, end="", flush=True)
            show_picture(line)
    except KeyboardInterrupt:
        print("Saving. Please wait ...", flush=True)
        program.send_signal(signal.SIGTERM)
        print(program.communicate()[0] or "", end="")
        raise
    if program.wait() and check:
        raise SystemExit(f"this command failed: {' '.join(map(str, words))}")
    return program.returncode


if not CODE.exists():
    call("git", "clone", "--depth", "1", "--branch", VERSION, SOURCE, CODE)
if shutil.which("uv") is None:
    call(sys.executable, "-m", "pip", "install", "--quiet", "uv")
UV = ["uv"] if shutil.which("uv") else [sys.executable, "-m", "uv"]
call(*UV, "sync", "--locked", "--quiet")
print("ready")

# %% [markdown]
# ## 4. Look for a graphics card
#
# If the service gave you a card but PyTorch cannot use it, the job still runs on the processor. Only slower.

# %%
found = subprocess.run(
    [*UV, "run", "python", "-c", "import torch; print(torch.cuda.is_available())"],
    cwd=CODE, capture_output=True, text=True,
)
HAS_GPU = found.stdout.strip().endswith("True")
print("PyTorch can use a graphics card:", HAS_GPU)
if shutil.which("nvidia-smi") and not HAS_GPU:
    print("There is a card, but its driver does not fit this PyTorch version.")
    print(found.stderr[-500:])

# %% [markdown]
# ## 5. Run
#
# `--continue` looks for an earlier run with the same settings and goes on from there. If there is none, it starts a new one. `--stop-after` saves and stops before the service ends the session.

# %%
if TASK == "train":
    words = [*UV, "run", "flow3d", *COMMAND.split(), "--runs", RUNS, "--continue", "--yes"]
    words += ["--stop-after", SESSION_MINUTES, "--device", "cuda" if HAS_GPU else "cpu"]
    result = call(*words, check=False)
elif TASK == "prepare":
    words = [*UV, "run", "flow3d", *COMMAND.split(), "--runs", RUNS, "--prepare-only"]
    result = call(*words, "--device", "cpu", check=False)
elif TASK == "lesson":
    os.environ["FLOW3D_DEVICE"] = "cuda" if HAS_GPU else "cpu"  # for the small runs of a lesson
    result = call(*UV, "run", "python", "tools/run_chapter.py", CHAPTER, "--dry")
elif TASK == "tests":
    chosen = "not smoke and not gpu and not multigpu and not net"
    result = call(*UV, "run", "pytest", "-q", "-n", "2", "-m", chosen)
elif TASK == "build":
    result = call(*UV, "run", "python", "tools/check_chapters.py")
else:
    raise SystemExit(f"TASK must be train, prepare, lesson, tests or build, not {TASK!r}")
print("done" if result == 0 else "Not finished yet. Read the last lines above.")

# %% [markdown]
# ## 6. Look at the results
#
# Every training run has a folder with a report, pictures, and pages that show the shapes in 3D. Download a page and open it in your browser.
#
# A lesson has shown its pictures above. Its 3D shapes are files that end in `.glb`. The list below says where they are.

# %%
for report in sorted(RUNS.glob("*/report.json")):
    print("finished:", report.parent)
for state in sorted(RUNS.glob("*/state.json")):
    if not (state.parent / "report.json").exists():
        print("not finished, run all cells again:", state.parent)
for shape in sorted(CODE.glob(f"*/{CHAPTER}*/output/*.glb")):
    print("3D shape:", shape)
