---
name: sculpt
description: Sculpt a generated 3D asset in voxels so it looks better than its source image - faces, hands, hair, beards, armor, belts, cloth, engravings - with its colors and materials, and put it in the studio's library for review. Use for /sculpt, or when the user asks to fix, improve or change the shape, the colors or the materials of an asset.
argument-hint: <which asset> [what to change]
---

# Sculpt an asset

`/sculpt` comes first, `/animate` after it. The user names an asset loosely ("the dwarf") and may
say what to change. You write a script that adds, cuts and paints solids in an octree of voxels,
look at the result, publish it, and they review it in the studio. Then they say what to change and
you do another pass. Run everything from the repository root. No GPU is needed.

The original asset is never modified. The result is a separate asset named `NAME-voxel`.

## 1. Find and open

    .venv/bin/palette asset find the dwarf
    .venv/bin/palette asset open NAME

- One match: use it. Several: ask which one, unless they are versions of the same asset. Then open
  the `-voxel` one: its earlier edits come back.
- No match: the command lists every asset. Look at the previews, and ask if in doubt.
- `NO SHAPE FILE`: it cannot be reshaped. Say so.

This makes `refine/NAME/` with `source.png`, the recipe `voxels.py`, and `shape.png` (the source
beside front, left and back views). Only the octree is needed. The generated texture, if there is
one, gives the starting colors. Without it they come from the picture, and only the front is right:
repaint the sides and the back.

Read `shape.png` and `source.png`, then look closely at the face, hands, feet and gear:

    .venv/bin/palette asset show NAME --view 0,0,0,0.4,0.1,0.4 --view 30,0,0,0.4,0.1,0.4

A view is `front`, `back`, `left`, `right`, `top` or `YAW,PITCH,X,Y,Z,SPAN`. `--clay` leaves out the
colors and shows the shape best. The yellow rulers give model coordinates: read positions from them,
never guess. Y is up, the subject faces +Z, and +X is on the right of the front view.

List what is wrong before touching anything. People notice the face first, then hands and feet,
hair, and clothes that look fused with the body.

## 2. Write the recipe

Edit `sculpt(v)` in `refine/NAME/voxels.py`. It always starts from the original octree, so the file is
the whole recipe. Read `palette/mesh/voxels.py` and `palette/mesh/shapes.py` first. Then:

    .venv/bin/palette asset sculpt NAME
    .venv/bin/palette asset show NAME --view ...

This takes seconds, so work in small steps: one part of the body, look, correct, next part.

- `v.add(shape, rgb, metal, rough, blend, level, mirror, dark)` joins a solid. `blend=0` for gear,
  which must look separate, 0.01 to 0.03 for flesh. `v.cut` removes one.
- Shapes: `ball`, `block`, `disc`, `ring`, `tube` (with `strands` a lock of hair), `braid`, `chain`, and
  `Shape(low, high, field)` for your own distance function. It must not use `v` inside `field`.
- `v.front(x, y)` and `v.along(points, lift)` find the surface, to lay things on it.
- `v.paint(region, rgb, metal, rough, inside=shape)`, `v.smooth(region, rounds, inside=shape)` and
  `v.swell(region, height, inside=shape)`. A region is a function of the samples `p`, with `p.x`, `p.y`,
  `p.z`, `p.side` (|x|), `p.rgb` (0-1), `p.metal`, `p.normal`. Always give `inside`: it is much faster.
- `level` 0 is the generated detail, 1 suits most gear, 2 hair and jewelry, 3 only the smallest
  engravings. Each level takes four times the memory, only where it is used.
- Regions run on several threads. Never use `@` on arrays of floats in them: use `np.einsum`.
- Do not build on lumps. Cut the melted original away, for example behind a beard, and make the part anew.

What belongs where:

- **Shape**: whatever changes the outline or shows from the side. Also everything that is a thing of its
  own: rings, buckles, straps, locks of hair. Give it its own solid, color and material.
- **Relief** (`v.swell(..., relief=True)`): wrinkles, seams, leather grain, scars. It ends in the normal map.
- **Color only**: tattoos, stains, patterns.
- **Shadows**: never. The engine makes them. Painted shadows in the source are a clue to a form.

Look from the front, both sides, the back and close by, with and without `--clay`. Compare with the
source. Look for floating pieces, holes, ragged edges between colors, and parts that sink in.

## 3. Publish and report

    .venv/bin/palette asset publish NAME

This adds `NAME-voxel` with every triangle, often millions. That is meant for looking, not for a game.
The version it replaces is kept in a hidden `assets/.replaced-...` folder.

Tell the user to open it in **3D assets**. Say what you changed and what is not right yet, and ask what
to change. When they are happy, make the light models with textures. It takes about half a minute:

    .venv/bin/palette asset bake NAME

It adds `NAME-game` with 100,000 triangles, and `NAME-lod1` to `NAME-lod6` with 25,000, 6,250, 1,560, 400,
200 and 100 for farther away. Triangles go where the shape needs them, more where the voxels are finer.
Everything else goes to the normal and occlusion maps of that model. From `-lod3` on, narrow gaps are closed
first, so that hair, rings and cloth become one body. With `--draft` it only
writes the files in the workspace. Do not commit anything:
assets and workspaces are not tracked.
