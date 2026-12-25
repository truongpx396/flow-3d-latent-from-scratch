# Sample shapes

Eleven small 3D files for chapter 03. All of them were made by formulas in [make_samples.py](../../tools/make_samples.py), so they are free to use for anything (CC0-1.0). The credits are in [CREDITS.csv](CREDITS.csv).

| File | What it is good for |
|---|---|
| `chair.glb`, `low_chair.glb`, `table.glb`, `shelf.glb` | Clean shapes with sharp edges |
| `lamp.glb`, `vase.glb`, `bowling_pin.glb` | Clean shapes with round sides |
| `chair_again.glb` | Nearly the same as `chair.glb`, but larger and moved. It must be found as a copy |
| `broken_chair.glb` | Holes, turned faces, repeated faces and an odd size. It can be repaired |
| `loose_triangles.glb` | Triangles in random places. It must be rejected |
| `chair_and_lamp.glb` | Two objects in one file. It must be rejected |

Make them again with:

```bash
uv run python tools/make_samples.py
```
