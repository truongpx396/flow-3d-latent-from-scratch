# Contributing

Thank you for helping. You do not need a graphics card, and small changes are welcome. A clearer sentence is as useful as new code.

## Which change do you want to make?

| You want to | Do this |
|---|---|
| Report something unclear or wrong | Open an issue. Name the chapter and the sentence. The [feedback form](dev/feedback/form.md) helps if you tested a whole chapter. |
| Correct a lesson | Follow "Change a lesson" below |
| Add a topic that not everybody needs | Follow "Add a bonus topic" below |
| Add a chapter | Open an issue first, then follow "Add a chapter" below |
| Change what the course promises | Follow "Change the specification" below |

By sending a change, you agree to the licenses of the project. Code is under [Apache-2.0](LICENSE). Text and pictures are under [CC BY 4.0](LICENSE-TEXT).

## Set up once

You need [uv](https://docs.astral.sh/uv/) and `git`. Make your own copy of the repository on GitHub (a "fork"), then:

```bash
git clone https://github.com/YOUR-NAME/flow-3d-latent-from-scratch.git
cd flow-3d-latent-from-scratch
uv sync
uv run python tools/check_chapters.py
```

The last command checks the whole project. It should end with "chapters are fine".

## Change a lesson

Edit only `main.py` in the folder of the chapter. The notebook, the page, the script and some library files are made from it. In the same way, `exercises.ipynb` is made from `exercises.py`. If you edit those files, your change is lost.

1. Change `chapters/chNN_name/main.py`.
2. Did you change code? Then run the lesson again, so that its results are recorded:

   ```bash
   uv run python tools/run_chapter.py chNN
   ```

3. Make all other files again, then check everything:

   ```bash
   uv run python tools/build_chapters.py
   uv run python tools/check_chapters.py
   uv run pytest chapters/chNN_name
   ```

Do you have a graphics card? Then also run the lesson there, without recording it. Write `mps` instead of `cuda` on a Mac:

```bash
FLOW3D_DEVICE=cuda uv run python tools/run_chapter.py chNN --dry
```

In Google Colab, lessons run like this. An error about "the same device" means that a cell made its numbers on the processor, while the model is on the card.

Each message of the check says what to do next. It does not matter how often it fails before you send your change.

## Add a chapter

**1. Plan it.** Open an issue with one sentence: "After this chapter, you can ...". Add the chapter to `curriculum/chapters.toml` when we agree.

**2. Start from the template.** This command makes the folder and fills in what it knows:

```bash
uv run python tools/new_chapter.py ch24 my_topic
uv run python tools/check_chapters.py ch24
```

The second command lists every open place, marked `TODO(fill)`, and every missing file.

Every notebook has a menu of all chapters. So a new chapter, or a new title, changes all notebooks. Run `uv run python tools/build_chapters.py` without a chapter name, and send them all.

**3. Write in this order.** Each step makes the next one easier.

1. **The facts** in `chapter.toml`: goals, needs and the part of the pipeline that changes.
2. **A tiny example by hand**, with numbers that fit on a napkin. If you cannot do it by hand, the topic is too large.
3. **The tests** in `tests/`. Compare your code with a trusted library or an exact answer. The example from step 2 is the first test. They fail for now.
4. **The simple code** in `main.py`, until the tests pass. Write for the reader, not for speed.
5. **The faster version**, with a test that both give the same result.
6. **The text and pictures** around the code. Start each idea with a picture or a comparison from daily life. Formulas come last.
7. **The pitfalls.** You met them in steps 4 and 5, so write them down while you remember them.
8. **Exercises, answers and the quiz.** Each quiz question names the section to read again.
9. **The recorded results**, with `tools/run_chapter.py`.

The [chapter contract](specs/001-3d-latent-curriculum/contracts/chapter-anatomy.md) lists all sections, cell tags and limits. Chapter 04 is a good example to read first.

**4. Keep the promises of the course.**

- The small run needs no graphics card and no download. It aims for 5 minutes and must stay below 10.
- A chapter uses only earlier chapters. It never edits a library file of another chapter.
- Every tool, model and dataset allows commercial use. Write down its source and license.
- Report only numbers that you measured. Say on which computer. A bad result is also a result.

## Finishing steps

A chapter starts as `drafted`. It becomes `finished` when all of these are done:

1. All checks and tests pass on Linux, macOS and Windows. GitHub runs them for you.
2. Cells for graphics cards have run on a real card.
3. All sources and licenses are written down.
4. One person who did not write the chapter has followed it from a clean setup. The project owner arranges this.
5. Every target in `docs/targets.toml` is measured. No estimate is left.
6. Files that later chapters need are published, with their license and checksum.
7. New words are in the [glossary](docs/glossary.md), and the change is in the [changelog](CHANGELOG.md).
8. The status, reader and dates in `chapter.toml` are set.

You can send a draft. Do not wait for all eight.

## Add a bonus topic

A bonus topic is interesting, but nobody needs it to go on. It lives outside the main path:

- Put it in the `bonus/` folder of the chapter that it belongs to, as one Markdown page. Code files may lie beside it.
- Begin with this sentence: "This is a bonus topic. No later chapter needs it."
- Link to it only from "Further reading" of the same chapter.
- Nothing outside the folder may import its code or use its results.

If a later chapter needs your topic, it is not a bonus. Then it belongs in a chapter.

## Change the specification

The [specification](specs/001-3d-latent-curriculum/spec.md) says what the course promises. The [constitution](.specify/memory/constitution.md) holds the few rules that come before everything else.

1. Open a pull request that changes the document first, without other work.
2. State the change, the reason, and which chapters must change because of it.
3. For the constitution, also raise its version number. Its last section says how.
4. The change counts when the project owner merges it. Then change the chapters.

Did a measurement miss a promise? Do not hide it, and do not lower the promise quietly. Record the result in `docs/targets.toml` and [the experiment log](dev/LOG.md), then propose the change in the same way.

## Send your change

1. Make a branch, and keep the change small. One topic per pull request is easiest to read.
2. Run the checks once more:

   ```bash
   uv run ruff check . && uv run ruff format .
   uv run python tools/build_chapters.py --check
   uv run python tools/check_chapters.py
   uv run pytest -n 2 -m "not smoke and not gpu and not multigpu and not net"
   ```

3. Add a line to the [changelog](CHANGELOG.md): what changed for learners, and why.
4. Open the pull request. Say what you measured, and what you did not test.

GitHub then runs every small lesson on three systems. This can take more than an hour, so you can do something else.

## Keeping the course current

This field changes every month. On the 2nd of each month, GitHub writes a report and puts it into one issue called "Maintenance report". It lists chapters that nobody checked for 6 months, links that are gone and licenses that changed. Each line is a good first contribution. You can make the report yourself, too:

```bash
uv run python tools/maintenance.py
```
