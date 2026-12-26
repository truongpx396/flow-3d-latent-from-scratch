# Responsible Use

You will learn to build a model from other people's 3D work, and to make objects that look real. Both need some care. This page says what we do, and what we ask you to do.

This is not legal advice. The law differs between countries, and it is changing. Ask a lawyer before you sell something that depends on it.

## The people behind the data

Someone spent hours on each 3D model in our training data. A license says what you **may** do. Respect goes a little further.

What we do in this project:

- We use only objects under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) or [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Both allow commercial use.
- We name every creator. The file `CREDITS.csv` in each data pack lists the creator, the license and the link of every object.
- Every data pack has a [card](https://github.com/truongpx396/flow-3d-latent-from-scratch/tree/main/data/cards). It says where the objects come from, how we chose them, and what is wrong with them.
- We leave out objects whose license is missing or unclear.

What we ask of you:

- Read the license of every object before you train on it. "Free to download" is not a license.
- Keep the credits when you share a data pack, or a part of one.
- Do not train on the work of one living artist to copy their style, unless they agree.
- Respect opt-outs. Some artists and websites say that their work must not be used for training. Follow that, even when the license would allow it.

## I want my work removed

Is one of your objects in our data? We remove it when you ask, whatever its license says.

1. [Open an issue](https://github.com/truongpx396/flow-3d-latent-from-scratch/issues/new) with a link to your object. You do not have to give a reason.
2. We take the object off the list, so that it is missing from the next version of the data pack.
3. We write the change into the card of the pack.

One thing we cannot do: a model that was trained before still carries a trace of your object. It stays there until we train again. We say so openly, because many projects do not.

## Say that it was generated

People should be able to tell a generated object from one that was made or measured by hand. So label it.

- Write it where people will look: in the title, in the description, or on the store page.
- Keep the label inside the file too. In a `.glb` file, the field `asset.extras` is made for such notes.
- Name the model and its version. Then others can find its known problems.

A good label is short:

```text
Generated with a small model from Flow-3D-Latent-from-Scratch, milestone M3.
Made from one photo. The hidden sides are invented.
```

Some stores and some countries require such a label. Look up the rules of the place where you publish.

## Photos

- Use your own photos, or photos with a license that allows it.
- A photo of a product can show a protected design or a brand. A 3D copy of it can break the same rights as a real copy.
- Do not make 3D models of real people without their consent. This course trains on furniture only, and we want to keep it that way.
- Our commands work on your own computer. They never send a photo anywhere.

## Not for engineering, not for safety

A generated shape is a good-looking guess. The model sees one photo, so it invents the back, the inside and the true size. [Chapter 11](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/README.md#the-hidden-side-is-a-guess) shows this with pictures.

| Fine | Not fine |
|---|---|
| Games, films, sketches and mood boards | Parts that carry a load |
| Placeholders for a room plan | Real dimensions for a room plan |
| Decoration from a 3D printer | Medical parts, toys for small children, anything that touches food |
| Teaching and research | Evidence, or a record of how a real object looked |

Never call a generated shape a scan or a measurement. If size or strength matters, measure the real object.

## Copies of the training data

A small data set makes copying more likely. A model may return a training object almost unchanged, and then the license of that object still applies.

Check before you publish. The [failure gallery](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/gallery/README.md#copied) shows what copies look like and how to find them.

## Before you share a model or an object

- [ ] I know the license of everything it was trained on.
- [ ] The credits travel with it.
- [ ] I looked for copies of training objects.
- [ ] It says that it was generated, and by which model.
- [ ] It names what the model cannot do.
- [ ] It shows no real person, and no design or brand that is not mine.
