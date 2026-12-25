"""The four-photo test: can people tell which photo a generated shape was made from?

    python -m flow3d.core.human_test make items.csv --out runs/human --count 50
    python -m flow3d.core.human_test score runs/human answers/*.json --goal 0.6

Each question shows one picture of a generated shape and four photos. One photo is the true input.
The other three show different objects from the same group, for example three other chairs.
Guessing gives 25%.

`items.csv` has the columns id, group, shape, photo and render, with paths relative to the file.
`shape` is a name that color variants of one object share, so that they never appear together.
Rows without a render can only be wrong choices. All photos should use the same camera and
background, and so should all renders. Otherwise people can find the answer without looking at
the shape.

`make` writes index.html, which works offline and can be sent to people, and key.json with the
right answers, which should not be sent. People send back the small file that the page saves.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from flow3d.core.device import seeded

CHOICES = 4


@dataclass
class Item:
    """One object: its true photo, and maybe a picture of the shape generated from that photo."""

    id: str
    group: str
    shape: str
    photo: Path
    render: Path | None = None


@dataclass
class Question:
    """One generated shape with four photos to choose from."""

    item: str
    group: str
    choices: list[str]  # ids of the objects, in the order on the page
    right: int  # position of the true photo


def read_items(path: Path | str) -> list[Item]:
    """The objects listed in a CSV file."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    needed = {"id", "group", "shape", "photo", "render"}
    if not rows or not needed <= set(rows[0]):
        raise ValueError(f"{path.name} needs the columns {', '.join(sorted(needed))}")
    items = []
    for row in rows:
        render = path.parent / row["render"] if row["render"] else None
        items.append(
            Item(row["id"], row["group"], row["shape"], path.parent / row["photo"], render)
        )
    if len({item.id for item in items}) < len(items):
        raise ValueError(f"{path.name} lists an id twice")
    return items


def make_questions(items: list[Item], count: int, seed: int = 0) -> list[Question]:
    """Pick generated shapes, spread over the groups, and three wrong photos for each.

    The same items and seed always give the same questions.
    """
    random = seeded(seed, 4)

    def mixed(values: list) -> list:
        return [values[i] for i in torch.randperm(len(values), generator=random).tolist()]

    waiting = defaultdict(list)
    for item in mixed(sorted((i for i in items if i.render), key=lambda i: i.id)):
        waiting[item.group].append(item)
    chosen = []
    while len(chosen) < count and any(waiting.values()):  # one of each group at a time
        for group in sorted(waiting):
            if waiting[group] and len(chosen) < count:
                chosen.append(waiting[group].pop())
    if len(chosen) < count:
        raise ValueError(f"only {len(chosen)} generated shapes, but the test needs {count}")
    questions = []
    for item in chosen:
        others = {}  # one object for each different shape
        for other in mixed(sorted((i for i in items if i.group == item.group), key=lambda i: i.id)):
            if other.shape != item.shape:
                others.setdefault(other.shape, other.id)
        if len(others) < CHOICES - 1:
            raise ValueError(
                f"group {item.group!r} needs {CHOICES - 1} other shapes with a photo, "
                f"and has only {len(others)}"
            )
        choices = mixed([item.id, *list(others.values())[: CHOICES - 1]])
        questions.append(Question(item.id, item.group, choices, choices.index(item.id)))
    return questions


def _embedded(path: Path, size: int = 320) -> str:
    """A picture as text inside the page. File names and hidden facts are lost on purpose."""
    picture = Image.open(path)
    if picture.mode in ("RGBA", "LA", "P"):
        picture = picture.convert("RGBA")
        white = Image.new("RGBA", picture.size, "white")
        picture = Image.alpha_composite(white, picture)
    picture = picture.convert("RGB")
    picture.thumbnail((size, size))
    data = io.BytesIO()
    picture.save(data, "PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def make_page(items: list[Item], folder: Path | str, count: int, seed: int = 0) -> Path:
    """Write index.html for people, and key.json for us. Returns the path of the page."""
    folder, by_id = Path(folder), {item.id: item for item in items}
    questions = make_questions(items, count, seed)
    shown = [
        {
            "render": _embedded(by_id[q.item].render),
            "photos": [_embedded(by_id[c].photo) for c in q.choices],
        }
        for q in questions
    ]
    name = hashlib.sha256(json.dumps(shown).encode()).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    key = {"test": name, "seed": seed, "questions": [vars(q) for q in questions]}
    (folder / "key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    page = PAGE.replace("@NAME@", name).replace("@QUESTIONS@", json.dumps(shown))
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8", newline="\n")
    return path


def score(folder: Path | str, answers: list[Path], seed: int = 0) -> dict:
    """The share of right answers, with a range that would hold it 95 times out of 100.

    People differ, and so do the shapes. The range covers both: it draws people and shapes again
    and again, with repeats.
    """
    key = json.loads((Path(folder) / "key.json").read_text(encoding="utf-8"))
    questions, people = key["questions"], {}
    for path in answers:
        given = json.loads(Path(path).read_text(encoding="utf-8"))
        if given.get("test") != key["test"]:
            raise ValueError(f"{Path(path).name} belongs to another test")
        if given["person"] in people:
            raise ValueError(f"{Path(path).name} holds answers that were already counted")
        chosen = given["answers"]
        good = len(chosen) == len(questions) and all(c in range(CHOICES) for c in chosen)
        if not good:
            raise ValueError(f"{Path(path).name} is not complete")
        people[given["person"]] = [c == q["right"] for c, q in zip(chosen, questions, strict=True)]
    if not people:
        raise ValueError("there are no answers yet")
    right = torch.tensor(list(people.values()), dtype=torch.float64)  # (people, questions)
    random, rates = seeded(seed, 95), []
    for _ in range(2000):
        who = torch.randint(0, right.shape[0], (right.shape[0],), generator=random)
        what = torch.randint(0, right.shape[1], (right.shape[1],), generator=random)
        rates.append(right[who][:, what].mean())
    rates, groups = torch.stack(rates), defaultdict(list)
    for q, share in zip(questions, right.mean(0).tolist(), strict=True):
        groups[q["group"]].append(share)
    return {
        "human_match_rate": right.mean().item(),
        "low": rates.quantile(0.025).item(),
        "high": rates.quantile(0.975).item(),
        "human_raters": len(people),
        "outputs": len(questions),
        "by_group": {g: sum(v) / len(v) for g, v in sorted(groups.items())},
    }


def main(words: list[str] | None = None) -> int:
    """Make a test, or score its answers. Returns 1 when the goal is missed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    jobs = parser.add_subparsers(dest="job", required=True)
    make = jobs.add_parser("make", help="write the page")
    make.add_argument("items", type=Path)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--count", type=int, default=50)
    make.add_argument("--seed", type=int, default=0)
    count = jobs.add_parser("score", help="count the answers")
    count.add_argument("folder", type=Path)
    count.add_argument("answers", type=Path, nargs="+")
    count.add_argument("--goal", type=float, default=0.6)
    args = parser.parse_args(words)
    try:
        if args.job == "make":
            page = make_page(read_items(args.items), args.out, args.count, args.seed)
            print(f"Send {page} to people. Keep key.json for yourself.")
            return 0
        out = score(args.folder, args.answers)
    except (OSError, ValueError) as problem:
        print(f"human_test: {problem}", file=sys.stderr)
        return 2
    passed = out["human_match_rate"] >= args.goal
    print(f"{out['human_match_rate']:.0%} right (range {out['low']:.0%} to {out['high']:.0%})")
    print(f"{out['human_raters']} people, {out['outputs']} shapes. Guessing gives 25%.")
    print("  " + ", ".join(f"{g} {share:.0%}" for g, share in out["by_group"].items()))
    print(f"goal {args.goal:.0%}: {'reached' if passed else 'missed'}")
    return 0 if passed else 1


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Which photo fits the shape?</title>
<style>
  body { font: 18px/1.5 system-ui, sans-serif; max-width: 760px; margin: 0 auto; padding: 16px;
         background: #fff; color: #222; }
  h1 { font-size: 24px; }
  #render { display: block; margin: 0 auto 16px; width: min(320px, 80vw); }
  #photos { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  @media (max-width: 600px) { #photos { grid-template-columns: repeat(2, 1fr); } }
  #photos button { padding: 6px; border: 3px solid #bbb; border-radius: 8px; background: #fff;
                   font: inherit; cursor: pointer; }
  #photos button[aria-pressed=true] { border-color: #1b62c4; background: #e8f0fc; }
  #photos img { width: 100%; display: block; }
  nav { display: flex; justify-content: space-between; margin-top: 16px; }
  nav button { font: inherit; padding: 8px 20px; }
</style>
<h1>Which photo fits the shape?</h1>
<main id="test">
  <p>A computer made the blue shape from <b>one</b> of these photos. Choose that photo. If you
     are not sure, choose the best one. Look at the form, because the shape has no real color.</p>
  <p id="count" aria-live="polite"></p>
  <img id="render" alt="The generated shape">
  <div id="photos"></div>
  <nav><button id="back">Back</button><button id="next">Next</button></nav>
</main>
<main id="end" hidden>
  <p><b>Thank you!</b> Save your answers, and send the file to the person who gave you this page.
     It holds only your choices and a random number.</p>
  <p><button id="save">Save my answers</button></p>
</main>
<script>
const test = "@NAME@", questions = @QUESTIONS@;
const get = id => document.getElementById(id);
const mix = list => list.map(v => [Math.random(), v]).sort((a, b) => a[0] - b[0]).map(p => p[1]);
let state = {person: Math.random().toString(36).slice(2, 12), at: 0,
             order: mix(questions.map((_, i) => i)), answers: questions.map(() => null)};
// A closed tab does not lose the answers. Some browsers refuse this for local files.
try { state = JSON.parse(localStorage.getItem(test)) || state; } catch {}
const keep = () => { try { localStorage.setItem(test, JSON.stringify(state)); } catch {} };

function show() {
  const done = state.at >= questions.length;
  get("test").hidden = done;
  get("end").hidden = !done;
  if (done) return;
  const number = state.order[state.at], q = questions[number];
  get("count").textContent = `Question ${state.at + 1} of ${questions.length}`;
  get("render").src = q.render;
  get("photos").replaceChildren(...q.photos.map((photo, i) => {
    const button = document.createElement("button"), picture = document.createElement("img");
    picture.src = photo;
    picture.alt = `Photo ${i + 1}`;
    button.append(picture, `${i + 1}`);
    button.setAttribute("aria-pressed", state.answers[number] === i);
    button.onclick = () => choose(i);
    return button;
  }));
  get("back").disabled = state.at === 0;
  get("next").disabled = state.answers[number] === null;
}
function choose(i) { state.answers[state.order[state.at]] = i; keep(); show(); }
function move(step) { state.at += step; keep(); show(); }
get("back").onclick = () => move(-1);
get("next").onclick = () => move(1);
document.onkeydown = event => {
  if (get("test").hidden || event.ctrlKey || event.metaKey || event.altKey) return;
  if ("1234".includes(event.key)) choose(Number(event.key) - 1);
  if (event.key === "ArrowRight" && !get("next").disabled) move(1);
  if (event.key === "ArrowLeft" && !get("back").disabled) move(-1);
};
get("save").onclick = () => {
  const text = JSON.stringify({test, person: state.person, answers: state.answers});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], {type: "application/json"}));
  link.download = `answers-${state.person}.json`;
  link.click();
};
show();
</script>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
