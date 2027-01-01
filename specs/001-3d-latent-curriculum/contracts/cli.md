# Contract: Command Line

Everything a learner runs is one command, `flow3d`, or a chapter's `script.py`.

## Learner commands

| Command | What it does |
|---|---|
| `flow3d doctor` | Checks the machine and suggests a track |
| `flow3d fetch <id>` | Shows size and license, then downloads and verifies a data pack or checkpoint |
| `flow3d data <mesh or folder>` | Cleans meshes and writes a report of repairs and rejections |
| `flow3d milestone {m1,m2,m3}` | Trains a milestone model and makes its gallery |
| `flow3d train <stage> --config FILE` | Trains up to one stage: `autoencoder`, `splats`, `generator`, or a part of a staged generator such as `structure_generator`. `flow3d train splats --resume DIR` adds a splat decoder to a finished run, and changes nothing else in it. `flow3d train distill --teacher DIR` trains a fast copy that needs fewer steps. `flow3d train finetune --base DIR` teaches a finished run new shapes with small extra matrices. `--base triposg` starts from the open model and needs `--config` |
| `flow3d sample --run DIR [--image FILE] [--seed N]` | Creates shapes, `rough.png` for staged generators, and `painted.png` when there are materials. A photo is cleaned and framed first |
| `flow3d export --run DIR --format {glb,ply} [--faces N] [--texture N] [--image FILE] [--seed N] [--count N] [--out FOLDER]` | Writes new shapes as clean meshes (`glb`) or splats (`ply`), and reports what the export changed. Splats need a trained `splats` stage |
| `flow3d view FILE` | Opens an interactive viewer for a mesh or a splat file. The page works offline |
| `flow3d eval --run DIR [--compare DIR\|base] [--count N] [--seeds N] [--people N]` | Writes a full report. `--compare` says for each score whether two models really differ, and times both in turns. `base` stands for the model before its fine-tuning. `--people` writes a test page with N questions |
| `flow3d bench` | Measures each efficiency technique on this machine |
| `flow3d plan --gpu NAME (--hours N \| --usd N) --objects N [--goal {narrow,general}] [--workers N] [--usd-per-hour N]` | Suggests a path, model size and cost. `--gpu here` measures this machine |
| `flow3d demo --run DIR [--port N] [--small-memory] [--no-open]` | Starts the photo-to-3D web page on this computer. It names what the model knows, and warns about other photos |
| `flow3d speedrun --size {smoke,baseline,pro}` | Runs the capstone, which is milestone M4. Checks the data first, shows each stage with its time, and refuses a run that needs more than the limit of its size (SC-006). The smoke size has no such stop |
| `flow3d submit REPORT [--name NAME]` | Checks the report card of a finished capstone run, writes an entry into `leaderboard/entries/` and makes `LEADERBOARD.md` again. It sends nothing, and shortens full folder names |

Speedrun options: `--add materials,splats`, `--from-scratch-encoder`, `--resume DIR`, `--usd-per-hour N` (the rent of the whole computer, for the cost and the money limit), and `--over-limit` (start although the limit will be missed).

## Shared behavior

- **Settings**: `--config FILE`, plus changes such as `train.batch_size=8`. Unknown names are errors with a suggestion.
- **Before a long run**: print estimated time, memory, disk and cost, then ask to continue. `--yes` skips the question.
- **Output**: `runs/<name>/` holds the final settings, log, checkpoints, images and report.
- **Resume**: `--resume DIR` continues after the last saved point. `--continue` finds the newest run with the same settings, or starts one. Save at least every 15 minutes.
- **Preparation**: `--prepare-only` makes the training shapes and photos, saves them in `prepared/` beside the runs, and stops. It needs no graphics card. Later runs with the same settings and the same code use them, and give exactly the same model.
- **Time-limited machines**: `--stop-after MINUTES` saves and ends the session. Ctrl+C and a shutdown signal finish the current step and save it.
- **Sudden loss**: a killed program must leave a run folder that can be continued. The checkpoint before the newest one is kept until the run is done.
- **Device**: `--device {auto,cpu,mps,cuda}`.
- **Several workers**: `--workers N` trains one model with N programs, one for each graphics card. The settings stay the same, because the batch is shared.
- **Privacy**: the demo listens only on this computer and does not keep uploaded photos.

| Exit code | Meaning |
|---|---|
| 0 | Worked |
| 1 | Failed while running |
| 2 | Wrong command or settings |
| 3 | A check failed |
| 4 | Out of memory or disk; prints the list of fixes in order |

## Contributor commands

| Command | What it does |
|---|---|
| `python tools/new_chapter.py NN slug` | Creates a chapter from the template |
| `python tools/build_chapters.py [--check]` | Generates all views; `--check` only compares |
| `python tools/check_chapters.py` | Runs every check in one command: parts, style, ownership, licenses, targets, links and age |
| `python tools/build_gallery.py [--pictures] [id ...]` | Writes the gallery page; `--pictures` also regenerates the failure pictures |
| `python labs/common.py [--pictures]` | Writes the lab pages; `--pictures` also makes their first pictures |
| `python tools/check_patterns.py --write` | Corrects the line numbers in `docs/patterns.md` |
| `python tools/check_links.py [--online]` | Checks links to files, headings and, with `--online`, web pages |
| `python tools/maintenance.py [--offline] [--accept-licenses] [--output FILE]` | Writes the monthly report about old chapters, dead links and changed licenses |
