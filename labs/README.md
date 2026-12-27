# Debugging Labs

Each lab is a model with one planted fault. You find the fault, repair it, and a check confirms the repair.

| Lab | Do it after | What you see |
|---|---|---|
| [0: The chair that never forms](lab0_first_win/README.md) | Chapter 01 | Training ends without an error, but there is no chair |
| [1: The shape that turned inside out](lab1_speaking_3d/README.md) | Chapter 03 | A file is read upright, but the shape is hollow |
| [2: Good parts, bad shapes](lab2_generative_core/README.md) | Chapter 07 | Every part works alone, and together they make rubbish |
| [3: It worked with seven photos](lab3_photo_to_3d/README.md) | Chapter 11 | Many photos at once work, and a single photo gives a lump |
| [4: Good blocks, bad object](lab4_detail_and_materials/README.md) | Chapter 15 | Every block is right, and the object still falls apart |
| [5: Holes that are not there](lab5_usable_assets/README.md) | Chapter 16 | The file is closed, and still the viewer shows holes |
| [6: Worse after the break](lab6_going_pro/README.md) | Chapter 18 | A training goes on after a break, and the shapes get worse |

Start a lab with one command, for example:

```bash
uv run python labs/lab0_first_win/run.py
```

It fails at first. That is right: the page of the lab leads you to the cause with questions and hints. With `--answer` you see what the repaired version makes.

**For contributors:** a lab folder holds `lab.toml`, `broken.py`, `fixed.py` and `run.py`. The rest is made by `python labs/common.py --pictures`. The rules are at the top of [common.py](common.py).
