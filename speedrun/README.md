# Speedrun

One command trains the whole model. Chapter 23 explains every stage.

```bash
uv run flow3d speedrun --size smoke
```

| Size | Computer | Limit | Data | Has anybody run it? |
|---|---|---|---|---|
| smoke | Any laptop | 30 minutes | Toy furniture, made on the spot | Yes |
| baseline | One graphics card with 24 GB | 24 hours and US$50 | Furniture pack with 256 cells per side | Not yet, and the pack is not published |
| pro | One computer with 8 large graphics cards | 8 hours and US$300 | Furniture pack with 512 cells per side | Not yet, and the pack is not published |

The files in [configs/](configs/) hold the settings. `recipe.toml` is shared, and the three sizes change only numbers and names.

| Option | What it does |
|---|---|
| `--add materials,splats` | Trains the optional parts, too. Their time and cost come on top |
| `--from-scratch-encoder` | Trains our own small photo encoder instead of using DINOv2 |
| `--usd-per-hour N` | The rent of the whole computer. The report then shows the cost, and the money limit counts |
| `--continue` | Goes on with a stopped run |
| `--over-limit` | Starts even when the run needs more than its limit |
| `--workers 8` | Shares the work between eight graphics cards |
