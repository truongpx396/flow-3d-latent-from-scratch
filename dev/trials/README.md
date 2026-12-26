# Trials

Throwaway code that answers one question early. Results go into [LOG.md](../LOG.md).

## The capstone budget trial

**Question:** can one 24 GB GPU make recognizable furniture from a photo in one day ([FR-029](../../specs/001-3d-latent-curriculum/spec.md), [research R8](../../specs/001-3d-latent-curriculum/research.md#r8-capstone-budget-and-trial))?

**Pass:** a small group of people picks the right photo for at least 60% of the shapes. Guessing gives 25%.

| File | What it does |
|---|---|
| `data.py` | Fetches furniture from Amazon Berkeley Objects (CC BY 4.0) and stores distances, photos and masks |
| `tokens.py` | Counts the tokens of real objects |
| `autoencoders.py` | The structure and shape autoencoders, with their targets |
| `image_features.py` | DINOv2-small with registers (Apache-2.0), the only pretrained part |
| `flows.py` | The structure and detail flow models, sampling, and the human test |
| `common.py` | Time budget, and stopping and resuming |

The tests are in `tests/trials/`. They need no download and no GPU.

## Try it on a laptop

These checks are free. They fetch about 200 MB and take a few minutes.

```bash
uv sync --group geometry
export PYTHONPATH=.
uv run --group geometry python dev/trials/data.py --per-group 2
uv run python dev/trials/autoencoders.py structure --check
uv run python dev/trials/autoencoders.py shape --check
uv run python dev/trials/flows.py structure --check
uv run python dev/trials/flows.py detail --check
```

## The paid run

**Do not start this before the owner has chosen a provider and a spending limit (task T105).**

The machine needs one NVIDIA GPU with 24 GB, 16 or more processor cores, 32 GB of memory and 60 GB of disk. The training stages take 21 hours. Fetching and preparing all 4,281 objects needs about 57 GB of traffic and one more hour, depending on the network. At US$0.40–1.00 an hour, one pass costs about US$9–22 (estimate).

```bash
uv sync --group geometry
export PYTHONPATH=.
uv run --group geometry python dev/trials/data.py --workers 16
uv run python dev/trials/autoencoders.py structure --hours 1
uv run python dev/trials/autoencoders.py shape --hours 5
uv run python dev/trials/flows.py save
uv run python dev/trials/flows.py structure --hours 6
uv run python dev/trials/flows.py detail --hours 8
uv run python dev/trials/flows.py sample --count 50
```

- **Stopped?** Start the same command again. It continues where it was, and loses at most five minutes.
- **An autoencoder missed its target?** The next stages refuse to start. This is on purpose: a generator cannot be better than its autoencoder.
- **Stop paying early.** Copy `runs/` to your own computer after each stage, and shut the machine down at the end.

Then send `runs/trial-human-test/page/index.html` to people, collect their files, and count:

```bash
uv run python -m flow3d.core.human_test score runs/trial-human-test/page answers/*.json --goal 0.6
```

## If it misses 60%

Change one thing at a time, in this order, and give every try its own `--name`:

1. `--groups chair sofa table`
2. also `--detail 128`, which needs about four times fewer tokens
3. also twice the hours for the flow models. This needs a constitution change first.

The data does not have to be prepared again for any of these steps.
