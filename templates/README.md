# Templates

`chapter/` is the starting point for a new lesson. Do not copy it by hand. This command does it, and fills in the number, title, part and date:

```bash
uv run python tools/new_chapter.py ch08 efficient_training
```

Then replace every `TODO(fill)`. This command lists what is left:

```bash
uv run python tools/check_chapters.py ch08
```

[CONTRIBUTING.md](../CONTRIBUTING.md) says in which order to write.

The template is provisional. It follows chapter 00, and will be updated after five learners have tested that chapter.
