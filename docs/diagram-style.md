# Diagram Style

All diagrams in the lessons use the same boxes. Learn them once, and every later picture is faster to read.

![Seven boxes, one of each kind, with their colors and borders](images/diagram-key.svg)

| Kind | Word in the box | Color | Border | Use it for |
|---|---|---|---|---|
| Shape | shape | blue | solid | grids, meshes and points in 3D |
| Latent | latent | orange | dashed | the small code of a shape |
| Network | learns | green | thick, solid | anything with weights that change in training |
| Noise | noise | grey | dotted | random numbers |
| Loss | compare | red | long dashes | a place where two things are compared |
| File | file | purple | solid | something saved to disk |
| Step | step | pale grey | solid | work that is done, without learned weights |

## Rules

- **Never by color alone.** Every box has a word and its own border. A printed page in grey still works.
- **Read from left to right.** Time and data flow to the right, or down when there is no room.
- **Name the size.** Write the tensor shape on an arrow where it changes.
- **One idea per picture.** Use two small diagrams when one needs more than eight boxes.
- **Describe it.** Every picture has a short description for readers who cannot see it.

Draw with the helpers in `tools/diagrams.py`. They add the word, the border and the description for you.
