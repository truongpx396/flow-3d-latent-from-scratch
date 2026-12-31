# Leaderboard

[LEADERBOARD.md](../LEADERBOARD.md) shows capstone runs that learners shared. It is made from the folders in `entries/`.

## Add your run

1. Finish a run: `uv run flow3d speedrun --size smoke`. The large sizes work the same way.
2. Prepare the entry. This only writes files on your computer:

   ```bash
   uv run flow3d submit runs/speedrun-smoke/report.json --name my-first-speedrun
   ```

3. Look at the new folder in `leaderboard/entries/`. It holds the report card, the settings and the pictures. Full folder names are shortened, because they often contain your own name.
4. Open a pull request with the new folder and the new `LEADERBOARD.md`.

## Rules

- An entry is one finished run, as it came out of the program. Do not change the numbers by hand.
- Compare only runs of the same size and the same data card.
- The time counts from the first check of the data to the report card. Downloads do not count.
- Reuse only the parts that the course allows: the photo encoder and the background remover. The report names them.
- Your own ideas are welcome. Say in the pull request what you changed and why.
- Use only data that you may use, and that allows others to use the result.

A smoke run learns from toy furniture. Its score says nothing about real photos.
