# Contract: Downloads

`artifacts/manifest.toml` lists every checkpoint and data pack that `flow3d fetch` can download (FR-005, FR-055, FR-056).

```toml
[[artifact]]
id = "ch11/image-to-3d"
kind = "checkpoint"              # checkpoint | data
made_by = "ch11"
summary = "VecSet image-to-3D model, milestone M3"
license = "Apache-2.0"
commercial_use = true
data_card = "furniture-baseline"
settings_sha256 = "<hash>"
url = "hf://<org>/<repo>@<revision>"
files = [{ name = "model.safetensors", sha256 = "<hash>", bytes = 0 }]
```

## Rules

- Checkpoints use `safetensors` only, because other formats can run hidden code.
- Files are pinned to an exact revision and checked after download. A wrong hash is an error.
- Partial downloads resume.
- Size, license and source are shown before downloading.
- `commercial_use = false` is allowed only for items used in optional sections. The check fails otherwise.
- Data packs include `CREDITS.csv`, with one row per object: id, title, creator, license, link and changes made.
- Every chapter that needs earlier results lists them in `needs_artifacts`, and each must exist here.
- When a creator asks for removal, publish a new pack version without the object, and record it in the changelog.
