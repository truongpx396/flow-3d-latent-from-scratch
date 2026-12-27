# Build a Photo-to-3D Model Yourself

Start with basic Python. Finish with a small model that turns one photo into one 3D object. You write and train every part.

<model-viewer src="chapters/ch00_first_shapes/best.glb" poster="chapters/ch00_first_shapes/best.png" alt="A smooth shape made by the small generator of chapter 00" camera-controls auto-rotate shadow-intensity="0.6"></model-viewer>

*A small generator made this shape in chapter 00, after about two minutes of training on a laptop. Turn it with your mouse or finger.*

## The idea in three steps

1. A **3D autoencoder** squeezes a shape into a short code.
2. A **flow-matching model** learns to turn random noise into that code, guided by a photo.
3. **Decoders** turn the code into a mesh or into Gaussian splats.

## Start here

- [Roadmap](roadmap.md): the whole way on one page
- [How to use this course](how-to-use.md): where to start, and how to get help
- [Chapter 00](chapters/ch00_first_shapes.md): your first 3D shapes in a few minutes

## What your own model makes after chapter 07

<model-viewer src="chapters/ch07_latent_generator/new_shape.glb" poster="chapters/ch07_latent_generator/new_shape.png" alt="A new shape made by the complete small generator of chapter 07" camera-controls auto-rotate shadow-intensity="0.6"></model-viewer>

*The complete recipe at small size: autoencoder, flow model and mesh.*

## An honest promise

Large published models trained for tens to thousands of days on graphics cards. Here you build a small one for a narrow set of objects, and later you fine-tune a large open one. One graphics card at home cannot match a commercial product, and we will never suggest that it can.

The shapes on this website are saved results. There is no live demo: you run the real models on your own computer.

Chapters 00 to 19 and 22 are drafts. They run, but no outside reader has tested them yet.
