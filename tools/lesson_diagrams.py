"""The diagrams of all lessons. Run this file after changing one.

python tools/lesson_diagrams.py
"""

from pathlib import Path

from diagrams import Diagram, color_key

ROOT = Path(__file__).resolve().parents[1]


def ch00_pipeline() -> Diagram:
    """The five parts of every 3D generator."""
    d = Diagram(880, 190, "Shapes, autoencoder, generator, decoder and report, joined by arrows")
    d.box("source", 15, 30, "Shapes", "shape", width=120)
    d.box("coder", 195, 30, "Autoencoder\nmakes them small", "network", width=150)
    d.box("maker", 405, 30, "Generator\nnoise to shape", "network", width=140)
    d.box("decoder", 605, 30, "Decoder\ntriangles", "file", width=110)
    d.box("report", 755, 30, "Report\nscores", "loss", width=110)
    for a, b in (
        ("source", "coder"),
        ("coder", "maker"),
        ("maker", "decoder"),
        ("decoder", "report"),
    ):
        d.arrow(a, b)
    d.box("noise", 415, 130, "Noise", "noise", width=120, height=48)
    d.arrow("noise", "maker")
    return d


def ch01_loop() -> Diagram:
    """Guess, compare, slope, step."""
    d = Diagram(720, 210, "The training loop: guess, compare with the truth, change the weights")
    d.box("points", 20, 30, "Points\n(batch, 3)", "shape")
    d.box("net", 210, 30, "Network\nweights", "network")
    d.box("loss", 420, 30, "Loss\nhow wrong?", "loss")
    d.box("truth", 580, 130, "Truth\n(batch,)", "shape", width=120)
    d.arrow("points", "net")
    d.arrow("net", "loss", "guess")
    d.line((580, 162), (485, 97))
    d.add("<path d='M 470 95 C 440 180, 290 180, 276 100' fill='none' stroke='#1f2937' "
          "stroke-width='1.8' marker-end='url(#tip)'/>")  # fmt: skip
    d.text(365, 182, "slopes change every weight a little", 12)
    return d


def ch02_forms() -> Diagram:
    """The five forms and the tools between them."""
    d = Diagram(780, 300, "A mesh becomes points or distances; distances become blocks or a mesh")
    d.box("mesh", 20, 110, "Mesh\ntriangles", "shape")
    d.box("grid", 320, 110, "Distance grid\n(n, n, n)", "shape", width=150)
    d.box("points", 320, 20, "Points\n(count, 3)", "shape", width=150)
    d.box("voxels", 620, 110, "Voxels\nfull or empty", "shape", width=140)
    d.box("splats", 620, 20, "Splats\nsoft blobs", "shape", width=140)
    d.arrow("mesh", "grid", "distance + side")
    d.arrow("mesh", "points", "sample")
    d.arrow("grid", "voxels", "sign")
    d.arrow("points", "splats", "add size, color")
    d.add("<path d='M 395 177 C 380 260, 110 260, 90 184' fill='none' stroke='#1f2937' "
          "stroke-width='1.8' marker-end='url(#tip)'/>")  # fmt: skip
    d.text(245, 262, "marching cubes", 12)
    return d


def ch02_cubes() -> Diagram:
    """Two of the 256 cases of marching cubes."""
    d = Diagram(560, 230, "Marching cubes: one inside corner gives a triangle, four give a square")
    cases = (
        (60, "one corner inside", {0}, [(0, 1), (0, 2), (0, 4)]),
        (340, "four corners inside", {0, 1, 4, 5}, [(0, 2), (1, 3), (5, 7), (4, 6)]),
    )
    for left, words, full, cuts in cases:
        place = {}
        for i in range(8):
            x, y, z = i & 1, i >> 1 & 1, i >> 2 & 1
            place[i] = (left + 100 * x + 45 * (1 - z), 170 - 100 * y - 30 * (1 - z))
        ends = [(*place[a], *place[b]) for a, b in cuts]
        middle = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in ends]
        outline = " ".join(f"{x:.0f},{y:.0f}" for x, y in middle)
        d.add(f"<polygon points='{outline}' fill='#93c5fd' fill-opacity='0.8' stroke='#1d4ed8' "
              "stroke-width='2'/>")  # fmt: skip
        for a in range(8):
            for bit in (1, 2, 4):
                if not a & bit:
                    (x0, y0), (x1, y1) = place[a], place[a | bit]
                    d.add(f"<line x1='{x0}' y1='{y0}' x2='{x1}' y2='{y1}' stroke='#6b7280' "
                          "stroke-width='1.4'/>")  # fmt: skip
        for i, (x, y) in place.items():
            paint = "#1f2937" if i in full else "#ffffff"
            d.add(f"<circle cx='{x}' cy='{y}' r='6' fill='{paint}' stroke='#1f2937' "
                  "stroke-width='1.6'/>")  # fmt: skip
        d.text(left + 72, 215, words, 13)
    return d


def ch03_line() -> Diagram:
    """The cleaning line."""
    d = Diagram(800, 220, "The cleaning line: license, clean, copies, split, samples")
    names = ("License\nmay we use it?", "Clean\nrepair", "Copies\ncompare all")
    names += ("Split\ntrain or test", "Samples\npoints, views")
    for i, name in enumerate(names):
        d.box(f"b{i}", 20 + 156 * i, 30, name, "shape" if i == 4 else "step", width=126)
        if i:
            d.arrow(f"b{i - 1}", f"b{i}")
        if i < 3:
            d.line((83 + 156 * i, 97), (83 + 156 * i, 150))
    d.text(240, 175, "rejected, always with a reason in the report", 13)
    return d


def ch04_overview() -> Diagram:
    """Noise, model, small steps, data."""
    d = Diagram(720, 170, "The model turns noise into data in many small steps")
    d.box("noise", 20, 50, "Noise\nt = 0", "noise")
    d.box("model", 250, 50, "Model\nwhich way?", "network")
    d.box("data", 560, 50, "Data\nt = 1", "shape")
    d.arrow("noise", "model", "place, time")
    d.arrow("model", "data", "many small steps")
    d.text(310, 148, "ask again after every step", 12)
    d.add("<path d='M 440 88 C 440 150, 400 150, 390 118' fill='none' stroke='#1f2937' "
          "stroke-width='1.8' marker-end='url(#tip)'/>")  # fmt: skip
    return d


def ch05_overview() -> Diagram:
    """What goes into a diffusion transformer, and what comes out."""
    d = Diagram(800, 230, "Noisy tokens pass a stack of blocks that time and label steer")
    d.box("noisy", 20, 30, "Noisy tokens\n(batch, 64, 64)", "noise", width=150)
    d.box("place", 20, 140, "Positions\nwhere am I?", "step", width=150)
    d.box("net", 270, 30, "Blocks: look, think\nrepeated 3 times", "network", width=210)
    d.box("clean", 610, 30, "Clean tokens\n(batch, 64, 64)", "shape", width=160)
    d.box("steer", 300, 140, "Time and label\n(batch, width)", "step", width=150)
    d.arrow("noisy", "net", "widen")
    d.arrow("net", "clean", "narrow")
    d.line((170, 160), (268, 88))
    d.line((375, 138), (375, 98))
    return d


def ch06_overview() -> Diagram:
    """Shape, encoder, latent, decoder, shape."""
    d = Diagram(860, 190, "The encoder squeezes a shape, and the decoder rebuilds it")
    d.box("shape", 15, 30, "Shape\n32,768 numbers", "shape", width=140)
    d.box("encoder", 190, 30, "Encoder\nsqueeze", "network", width=120)
    d.box("latent", 345, 30, "Latent\n64 x 8 = 512", "latent", width=130)
    d.box("decoder", 510, 30, "Decoder\nrebuild", "network", width=120)
    d.box("back", 665, 30, "Rebuilt shape\n32,768 numbers", "shape", width=150)
    for a, b in (("shape", "encoder"), ("encoder", "latent"), ("latent", "decoder")):
        d.arrow(a, b)
    d.arrow("decoder", "back")
    d.add("<path d='M 740 97 C 730 165, 100 165, 85 101' fill='none' stroke='#b91c1c' "
          "stroke-width='1.8' stroke-dasharray='10 3' marker-end='url(#tip)'/>")  # fmt: skip
    d.text(412, 172, "loss: both must look the same", 13)
    return d


def ch07_overview() -> Diagram:
    """The two trainings, and the way from noise to a mesh."""
    d = Diagram(
        880, 330, "Train: shapes become latents. Generate: noise becomes a latent and a mesh"
    )
    d.text(20, 24, "Generate a new shape", 13, bold=True, anchor="start")
    d.box("noise", 20, 40, "Noise\n64 x 8", "noise", width=110)
    d.box("flow", 170, 40, "Flow model\n25 steps", "network", width=130)
    d.box("latent", 340, 40, "Latent\nscaled back", "latent", width=130)
    d.box("decoder", 510, 40, "Decoder\nrebuild", "network", width=120)
    d.box("grid", 670, 40, "Distances\n32 x 32 x 32", "shape", width=120)
    d.box("mesh", 670, 150, "Mesh\nmarching cubes", "file", width=120)
    for a, b in (("noise", "flow"), ("flow", "latent"), ("latent", "decoder"), ("decoder", "grid")):
        d.arrow(a, b)
    d.line((730, 106), (730, 146))
    d.text(20, 214, "Train, before that", 13, bold=True, anchor="start")
    d.box("shapes", 20, 230, "Shapes\n4,000 grids", "shape", width=110)
    d.box("encoder", 170, 230, "Encoder\nsqueeze", "network", width=130)
    d.box("codes", 340, 230, "Latents\nscaled, kept", "latent", width=130)
    d.box("loss", 510, 230, "Flow loss\ntrains the model", "loss", width=140)
    for a, b in (("shapes", "encoder"), ("encoder", "codes"), ("codes", "loss")):
        d.arrow(a, b)
    return d


def ch08_overview() -> Diagram:
    """Measure, change, check, and again."""
    d = Diagram(760, 190, "Measure a step, change one thing, check the result, measure again")
    d.box("measure", 20, 40, "Measure\ntime and memory", "step", width=150)
    d.box("change", 225, 40, "Change\none thing", "step", width=130)
    d.box("check", 410, 40, "Check\nsame result?", "loss", width=130)
    d.box("keep", 600, 40, "Keep it\nor undo it", "step", width=130)
    for a, b in (("measure", "change"), ("change", "check"), ("check", "keep")):
        d.arrow(a, b)
    d.add("<path d='M 665 106 C 640 175, 130 175, 97 110' fill='none' stroke='#1f2937' "
          "stroke-width='1.8' marker-end='url(#tip)'/>")  # fmt: skip
    d.text(380, 178, "until nothing large is left", 12)
    return d


def ch09_overview() -> Diagram:
    """Points become a set of vectors, and places ask the set."""
    d = Diagram(760, 210, "Points become a set of vectors. A place asks, and gets a distance")
    d.box("points", 20, 50, "Surface points\n512 × 6", "shape", width=130)
    d.box("encoder", 190, 50, "Encoder\nvectors ask points", "network", width=150)
    d.box("set", 380, 50, "Set of vectors\n64 × 8", "latent", width=130)
    d.box("decoder", 555, 50, "Decoder\nplaces ask vectors", "network", width=150)
    d.box("place", 380, 145, "Any place\nx, y, z", "shape", width=130)
    d.box("distance", 575, 145, "Distance", "shape", width=110)
    for a, b in (("points", "encoder"), ("encoder", "set"), ("set", "decoder")):
        d.arrow(a, b)
    d.arrow("place", "decoder")
    d.arrow("decoder", "distance")
    return d


def ch10_overview() -> Diagram:
    """Noise becomes a set of vectors, and the set grows during the training."""
    d = Diagram(760, 215, "Noise becomes a set of vectors. The set grows during the training")
    d.box("noise", 20, 40, "Noise\n64 × 8", "noise", width=120)
    d.box("flow", 185, 40, "Flow model\nno positions", "network", width=150)
    d.box("set", 380, 40, "Set of vectors\n64 × 8", "latent", width=130)
    d.box("decoder", 555, 40, "Decoder\nof chapter 09", "network", width=140)
    for a, b in (("noise", "flow"), ("flow", "set"), ("set", "decoder")):
        d.arrow(a, b)
    d.text(90, 160, "In training:", 12)
    for x, width, words in ((150, 240, "16 vectors"), (390, 120, "32"), (510, 120, "64")):
        d.add(f"<rect x='{x}' y='140' width='{width}' height='32' fill='#ffedd5' "
              "stroke='#c2410c'/>")  # fmt: skip
        d.text(x + width / 2, 161, words, 12)
    d.text(390, 195, "time", 11)
    return d


def ch11_overview() -> Diagram:
    """A photo steers the flow model in every step."""
    d = Diagram(760, 225, "A photo becomes tokens, and the flow model looks at them in every step")
    d.box("photo", 20, 20, "Photo", "file", width=100)
    d.box("clean", 160, 20, "Cut out\nand frame", "step", width=120)
    d.box("eye", 320, 20, "Image encoder\nphoto to tokens", "network", width=150)
    d.box("noise", 160, 140, "Noise\n64 × 8", "noise", width=120)
    d.box("flow", 320, 140, "Flow model\nlooks at the photo", "network", width=150)
    d.box("set", 510, 140, "Set of vectors", "latent", width=110)
    d.box("mesh", 650, 140, "Shape", "shape", width=90)
    for a, b in (("photo", "clean"), ("clean", "eye"), ("eye", "flow"), ("noise", "flow"),
                 ("flow", "set"), ("set", "mesh")):  # fmt: skip
        d.arrow(a, b)
    return d


def ch12_overview() -> Diagram:
    """A cube with few full cells becomes a list, and all tools work on the list."""
    d = Diagram(760, 225, "A cube with few full cells becomes a short list. All tools work on it")
    full = {(0, 1), (0, 2), (1, 0), (1, 3), (2, 0), (2, 3), (3, 1), (3, 2)}
    for x in range(5):
        for y in range(5):
            color = "#bfdbfe" if (x, y) in full else "#ffffff"
            d.add(f"<rect x='{30 + 26 * x}' y='{40 + 26 * y}' width='26' height='26' "
                  f"fill='{color}' stroke='#94a3b8'/>")  # fmt: skip
    d.text(95, 192, "Cube: mostly empty", 12)
    d.add("<path d='M166 95 L224 92' stroke='#1f2937' stroke-width='1.6' marker-end='url(#tip)'/>")
    d.box("list", 232, 60, "Sorted list\ncells and values", "latent", width=140)
    d.box("find", 232, 150, "Find neighbors\nby their keys", "step", width=140)
    d.arrow("list", "find")
    d.box("result", 625, 82, "New values\nsame cells", "latent", width=115)
    for i, words in enumerate(("Convolution", "Coarser, finer", "Attention")):
        d.box(words, 435, 8 + 72 * i, words, "network" if i != 1 else "step", width=130)
        d.arrow("list", words)
        d.arrow(words, "result")
    return d


def ch13_overview() -> Diagram:
    """Bricks around a surface become tokens, and the decoder decides which bricks come back."""
    d = Diagram(800, 215, "Bricks around the surface become a few tokens and come back as bricks")

    def bricks(left: int, words: str, side: int, count: int, full: set, color: str) -> None:
        """A small flat picture of a cube with some full bricks."""
        for x in range(count):
            for y in range(count):
                fill = color if (x, y) in full else "#ffffff"
                d.add(f"<rect x='{left + side * x}' y='{35 + side * y}' width='{side}' "
                      f"height='{side}' fill='{fill}' stroke='#94a3b8'/>")  # fmt: skip
        d.text(left + side * count / 2, 168, words, 12)

    fine = {(1, 2), (1, 3), (1, 4), (1, 5), (2, 1), (2, 6), (3, 1), (3, 6), (4, 1), (4, 6)}
    fine |= {(5, 1), (5, 6), (6, 2), (6, 3), (6, 4), (6, 5), (2, 2), (5, 2), (2, 5), (5, 5)}
    coarse = {(x // 2, y // 2) for x, y in fine}
    bricks(15, "Bricks at the surface", 14, 8, fine, "#bfdbfe")
    bricks(345, "One token for 8 bricks", 28, 4, coarse, "#ddd6fe")
    bricks(673, "Bricks again", 14, 8, fine, "#bfdbfe")
    d.box("enc", 180, 62, "Encoder:\nlook around, join", "network", width=125)
    d.box("dec", 500, 62, "Decoder:\nwhich bricks exist?", "network", width=135)
    tip = "stroke='#1f2937' stroke-width='1.6' marker-end='url(#tip)'"
    for start, end in ((131, 176), (308, 341), (461, 496), (638, 669)):
        d.add(f"<path d='M{start} 91 L{end} 91' {tip}/>")
    d.text(400, 200, "Air costs nothing: it is not in the list", 12)
    return d


def ch14_overview() -> Diagram:
    """Photo and noise, stage 1 with a rough structure, stage 2 with detail, then the decoder."""
    d = Diagram(850, 220, "Stage 1 makes a rough structure from a photo, and stage 2 fills it")
    tip = "stroke='#1f2937' stroke-width='1.6' marker-end='url(#tip)' fill='none'"
    d.box("photo", 10, 80, "A photo", "file", width=85)
    d.box("one", 135, 80, "Stage 1:\nwhich blocks?", "network", width=125)
    full = {(0, 1), (1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (4, 1), (4, 3), (5, 1), (5, 3)}
    for left, words, fine in ((300, "Rough structure", False), (620, "Fine shape", True)):
        for row, column in full:
            x, y = left + 22 * column, 42 + 22 * row
            if fine:
                leg = column != 2 and row != 3
                place = f"x='{x + 5}' y='{y}'" if leg else f"x='{x}' y='{y + 5}'"
                size = "width='11' height='22'" if leg else "width='22' height='11'"
                d.add(f"<rect {place} {size} fill='#2563eb'/>")
            else:
                d.add(f"<rect x='{x}' y='{y}' width='22' height='22' fill='#bfdbfe' "
                      f"stroke='#64748b'/>")  # fmt: skip
        d.text(left + 33 + 11 * 2, 28, words, 12)
    d.box("two", 440, 80, "Stage 2:\nwhat is inside?", "network", width=130)
    d.add(f"<path d='M95 104 L131 104' {tip}/><path d='M260 104 L304 104' {tip}/>")
    d.add(f"<path d='M392 104 L436 104' {tip}/><path d='M570 104 L622 104' {tip}/>")
    d.add(f"<path d='M52 146 C52 225 505 225 505 150' {tip}/>")
    d.text(775, 95, "The decoder", 12)
    d.text(775, 112, "of chapter 13", 12)
    d.text(775, 129, "draws it", 12)
    return d


def ch15_overview() -> Diagram:
    """Photo and shape go in, the material stage paints, and three lights test the result."""
    d = Diagram(850, 230, "A photo and a shape go in, and a material for every spot comes out")
    tip = "stroke='#1f2937' stroke-width='1.6' marker-end='url(#tip)' fill='none'"
    d.box("photo", 10, 30, "A photo\nin some light", "file", width=115)
    d.box("shape", 10, 135, "The shape\nfrom chapter 14", "shape", width=115)
    d.box("paint", 205, 80, "Stage 3:\nwhat is it made of?", "network", width=150)
    d.add(f"<path d='M127 62 C165 62 165 95 201 100' {tip}/>")
    d.add(f"<path d='M127 167 C165 167 165 130 201 122' {tip}/>")
    d.add(f"<path d='M357 111 L396 111' {tip}/>")
    for y, words, fill in (
        (58, "Base color", "#b91c1c"),
        (98, "Roughness", "#9ca3af"),
        (138, "Metalness", "#d4a017"),
    ):
        d.add(f"<rect x='404' y='{y}' width='24' height='24' rx='4' fill='{fill}'/>")
        d.text(438, y + 17, words, 13, anchor="start")
    d.add(f"<path d='M520 111 L562 111' {tip}/>")
    for x, words, sky, ball in (
        (605, "Noon", "#bae6fd", "#ef4444"),
        (695, "Evening", "#fdba74", "#c2410c"),
        (785, "Studio", "#e5e7eb", "#dc2626"),
    ):
        d.add(f"<circle cx='{x}' cy='111' r='36' fill='{sky}'/>")
        d.add(f"<circle cx='{x}' cy='111' r='20' fill='{ball}'/>")
        d.text(x, 170, words, 12)
    d.text(695, 50, "The same material looks right in every light", 12)
    return d


def ch16_overview() -> Diagram:
    """Five steps from a dense mesh to one file, with a small picture of the triangles."""
    d = Diagram(880, 190, "A generated shape goes through five steps and leaves as one file")
    d.box("field", 10, 40, "Generated\nshape", "shape", width=105)
    steps = ("Clean:\nno crumbs", "Simplify:\nfewer triangles", "Unfold:\nlay it flat",
             "Bake:\npaint a picture")  # fmt: skip
    before, x = "field", 145
    for words, width in zip(steps, (105, 125, 105, 130), strict=True):
        d.box(words, x, 40, words, "step", width=width)
        d.arrow(before, words)
        before, x = words, x + width + 30
    d.box("file", x, 40, "One .glb file", "file", width=115)
    d.arrow(before, "file")
    line = "fill='none' stroke='#475569'"
    for left, cells in ((165, 8), (315, 2)):  # the same square with many and with few triangles
        side = 64 / cells
        for i in range(cells):
            for j in range(cells):
                a, b = left + i * side, 118 + j * side
                d.add(f"<path d='M{a} {b} h{side} v{side} h{-side} z l{side} {side}' {line}/>")
    d.add(f"<path d='M470 134 h24 v-16 h24 v16 h24 v16 h-24 v16 h-24 v-16 h-24 z' {line}/>")
    for i, fill in enumerate(("#b91c1c", "#d4a017", "#2563eb")):
        d.add(f"<rect x='{620 + 24 * i}' y='130' width='22' height='34' fill='{fill}'/>")
    return d


def ch17_overview() -> Diagram:
    """One latent with two decoders. The splat decoder learns from pictures."""
    d = Diagram(880, 250, "One latent, two ways out: a mesh with materials, or splats that hold "
                "the finished light")  # fmt: skip
    d.box("latent", 10, 95, "Latent:\nsparse tokens", "latent", width=130)
    d.box("mesh", 200, 20, "Mesh decoder\n(chapter 16)", "step", width=150)
    d.box("splats", 200, 170, "Splat decoder\n(this chapter)", "network", width=150)
    d.box("glb", 420, 20, ".glb file:\ntriangles, materials", "file", width=175)
    d.box("ply", 420, 170, ".ply file:\nthousands of soft blobs", "file", width=185)
    d.arrow("latent", "mesh")
    d.arrow("latent", "splats")
    d.arrow("mesh", "glb")
    d.arrow("splats", "ply")
    d.add("<path d='M660 74 l34 -52 h70 l34 52 z M694 22 l35 52 l35 -52' fill='none' "
          "stroke='#475569'/>")  # fmt: skip
    blobs = ((676, 206, 24, 9, -55), (704, 178, 26, 9, 10), (748, 178, 26, 9, -8),
             (778, 206, 24, 9, 55), (727, 216, 38, 9, 0), (727, 196, 20, 12, 30))  # fmt: skip
    for i, (x, y, wide, high, turn) in enumerate(blobs):
        fill = ("#b91c1c", "#d4a017", "#2563eb")[i % 3]
        d.add(f"<ellipse cx='{x}' cy='{y}' rx='{wide}' ry='{high}' fill='{fill}' "
              f"fill-opacity='0.45' transform='rotate({turn} {x} {y})'/>")  # fmt: skip
    return d


def ch18_overview() -> Diagram:
    """Both halves of a model go through checks into one report card."""
    d = Diagram(880, 300, "The autoencoder and the generator go through different checks, and all "
                "results meet in one report card")  # fmt: skip
    d.box("coder", 10, 40, "Autoencoder:\nrebuilt shapes", "network", width=145)
    d.box("maker", 10, 180, "Generator:\nnew shapes", "network", width=145)
    checks = (("Close to the original?\nSharp edges?", 40, "coder"),
              ("Varied? Copied?\nFits the photo?", 125, "maker"),
              ("Good files?\nFast? Small?", 210, "maker"))  # fmt: skip
    d.box("report", 520, 125, "Report card:\nnumbers and pictures", "file", width=170)
    for words, y, owner in checks:
        d.box(words, 250, y, words, "loss", width=190)
        d.arrow(owner, words)
        d.arrow(words, "report")
    d.box("people", 755, 40, "People:\nfour photos", "step", width=115)
    d.box("compare", 755, 210, "Real or luck?\ntwo models", "step", width=115)
    d.arrow("report", "people")
    d.arrow("report", "compare")
    return d


def ch19_overview() -> Diagram:
    """A teacher marks points on its path, and a student learns the jumps."""
    d = Diagram(880, 230, "A teacher with many steps saves points of its path, and a student "
                "learns to jump from one point to the next")  # fmt: skip
    d.box("noise", 10, 85, "Noise", "noise", width=90)
    d.box("teacher", 150, 85, "Teacher:\n24 short steps", "network", width=160)
    d.box("paths", 360, 85, "Saved points\nof each path", "file", width=140)
    d.box("student", 550, 85, "Student:\n4 long jumps", "network", width=150)
    d.box("compare", 750, 20, "Quality:\nsame shape?", "loss", width=120)
    d.box("speed", 750, 150, "Speed:\nseconds", "loss", width=120)
    d.arrow("noise", "teacher")
    d.arrow("teacher", "paths")
    d.arrow("paths", "student")
    d.arrow("student", "compare")
    d.arrow("student", "speed")
    return d


def ch20_overview() -> Diagram:
    """From a small test to a plan, and from a plan to a team."""
    d = Diagram(880, 240, "A small test gives a speed. The planner turns speed, budget and data "
                "into a plan. Several workers train together and share gradients")  # fmt: skip
    d.box("test", 10, 20, "Small tests:\nspeed and loss", "step", width=140)
    d.box("money", 10, 150, "Budget, card\nand objects", "file", width=140)
    d.box("planner", 215, 85, "Planner", "step", width=110)
    d.box("way", 390, 85, "Use, fine-tune\nor build", "step", width=140)
    d.box("one", 610, 20, "Worker 1:\nhalf of the batch", "network", width=150)
    d.box("two", 610, 150, "Worker 2:\nhalf of the batch", "network", width=150)
    d.arrow("test", "planner")
    d.arrow("money", "planner")
    d.arrow("planner", "way")
    d.arrow("way", "one")
    d.arrow("way", "two")
    d.arrow("one", "two", "gradients")
    d.arrow("two", "one")
    return d


def ch21_overview() -> Diagram:
    """A frozen model, small extra matrices, and two comparisons."""
    d = Diagram(880, 250, "A finished model stays frozen. Small extra matrices learn from a few "
                "objects. New shapes are compared with training and held-out ones")  # fmt: skip
    d.box("old", 10, 20, "Finished model,\nfrozen", "network", width=150)
    d.box("own", 10, 165, "Your objects,\nchecked", "file", width=150)
    d.box("pairs", 245, 165, "Small pairs\nof matrices", "network", width=140)
    d.box("both", 245, 20, "Model with\nits pairs", "network", width=140)
    d.box("made", 470, 20, "New shapes", "latent", width=130)
    d.box("held", 470, 165, "Objects that\nwere held out", "file", width=140)
    d.box("close", 700, 20, "Copied from\ntraining?", "loss", width=160)
    d.box("good", 700, 165, "Close to\nreal ones?", "loss", width=160)
    d.arrow("old", "both")
    d.arrow("own", "pairs", "train")
    d.arrow("pairs", "both")
    d.arrow("both", "made")
    d.arrow("made", "close")
    d.arrow("made", "good")
    d.arrow("held", "good")
    return d


def ch22_overview() -> Diagram:
    """The way of a photo through the demo. Everything stays on one computer."""
    d = Diagram(880, 250, "A browser sends a photo to a small server on the same computer. The "
                "model makes a file, and two checks may add a warning")  # fmt: skip
    d.box("page", 10, 95, "Page in\nyour browser", "step", width=130)
    d.box("cut", 195, 95, "Cut out\nthe object", "step", width=120)
    d.box("maker", 370, 20, "Generator\n(visits first)", "network", width=140)
    d.box("decoder", 560, 20, "Decoder\n(visits second)", "network", width=145)
    d.box("file", 750, 20, "Clean .glb,\nlabelled", "file", width=120)
    d.box("before", 370, 170, "Unusual photo?", "loss", width=140)
    d.box("after", 560, 170, "Does it fit\nthe photo?", "loss", width=145)
    d.box("warn", 750, 170, "Warning", "step", width=120)
    d.arrow("page", "cut")
    d.arrow("cut", "maker")
    d.arrow("maker", "decoder")
    d.arrow("decoder", "file")
    d.arrow("cut", "before")
    d.arrow("before", "after")
    d.arrow("after", "warn")
    return d


def ch23_overview() -> Diagram:
    """All stages of the capstone, from the shapes to the report card."""
    d = Diagram(880, 270, "Shapes train two autoencoders. Their latents and photos train the "
                "structure and the detail generator. A report card comes out")  # fmt: skip
    d.box("data", 10, 105, "S0: shapes,\nchecked", "file", width=120)
    d.box("rough", 180, 20, "S1: structure\nautoencoder", "network", width=145)
    d.box("fine", 180, 190, "S2: shape\nautoencoder", "network", width=145)
    d.box("saved", 375, 105, "S3: latents and\nphoto features", "latent", width=145)
    d.box("where", 570, 20, "S4: structure\ngenerator", "network", width=145)
    d.box("what", 570, 190, "S5: detail\ngenerator", "network", width=145)
    d.box("report", 755, 105, "S7: report\ncard", "file", width=115)
    d.arrow("data", "rough")
    d.arrow("data", "fine")
    d.arrow("rough", "saved")
    d.arrow("fine", "saved")
    d.arrow("saved", "where")
    d.arrow("saved", "what")
    d.arrow("where", "what", "")
    d.arrow("where", "report")
    d.arrow("what", "report")
    return d


DIAGRAMS = {
    "chapters/ch23_capstone/images/overview.svg": ch23_overview,
    "chapters/ch20_scaling/images/overview.svg": ch20_overview,
    "chapters/ch21_fine_tuning/images/overview.svg": ch21_overview,
    "chapters/ch22_serving/images/overview.svg": ch22_overview,
    "chapters/ch19_few_steps/images/overview.svg": ch19_overview,
    "chapters/ch18_evaluation/images/overview.svg": ch18_overview,
    "chapters/ch17_splats/images/overview.svg": ch17_overview,
    "chapters/ch16_clean_mesh/images/overview.svg": ch16_overview,
    "chapters/ch15_materials/images/overview.svg": ch15_overview,
    "chapters/ch14_two_stage/images/overview.svg": ch14_overview,
    "chapters/ch13_sparse_autoencoder/images/overview.svg": ch13_overview,
    "chapters/ch11_image_to_3d/images/overview.svg": ch11_overview,
    "chapters/ch10_vecset_flow/images/overview.svg": ch10_overview,
    "chapters/ch09_vecset_autoencoder/images/overview.svg": ch09_overview,
    "chapters/ch08_efficiency/images/overview.svg": ch08_overview,
    "chapters/ch12_sparse_voxels/images/overview.svg": ch12_overview,
    "docs/images/diagram-key.svg": color_key,
    "chapters/ch00_first_shapes/images/pipeline.svg": ch00_pipeline,
    "chapters/ch01_training_loop/images/loop.svg": ch01_loop,
    "chapters/ch02_storing_shapes/images/forms.svg": ch02_forms,
    "chapters/ch02_storing_shapes/images/cubes.svg": ch02_cubes,
    "chapters/ch03_training_data/images/line.svg": ch03_line,
    "chapters/ch07_latent_generator/images/overview.svg": ch07_overview,
    "chapters/ch06_autoencoder/images/overview.svg": ch06_overview,
    "chapters/ch05_transformer/images/overview.svg": ch05_overview,
    "chapters/ch04_flow_matching/images/overview.svg": ch04_overview,
}

if __name__ == "__main__":
    for path, draw in DIAGRAMS.items():
        print(draw().save(ROOT / path))
