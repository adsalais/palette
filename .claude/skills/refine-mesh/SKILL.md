---
name: refine-mesh
description: Reshape a generated 3D asset from the studio's library so it looks better than its source image - open closed eyes, sculpt brows, noses, moustaches, fingers and toes, melt lumps - then repaint it and put it in the library for review. Use for /refine-mesh, or when the user asks to fix, improve or change the shape of an asset.
argument-hint: <which asset> [what to change]
---

# Refine the mesh of an asset

This is the first of three steps: `/refine-mesh`, `/refine-texture`, `/animate`.

The user names an asset loosely ("the dwarf") and may say what to change. You sculpt it from a
script, look at the result, publish it, and they review it in the studio. Then they tell you
what to change and you do another pass. Run everything from the repository root.

The original asset is never modified. The result is a separate asset named `<name>-refined`.

## 1. Find the asset

    .venv/bin/palette asset find the dwarf

- One match: use it. Several: ask the user which one (AskUserQuestion, with the names). If one
  of them is the `-refined` version of another, they mean the refined one.
- No match: names like `edit-03ed51ad84-s17612` say nothing, so the command lists every
  asset. Read the preview pictures to find it, and ask if in doubt. Suggest renaming it in the
  studio (3D assets > open the asset > Rename).
- `NO SHAPE FILE` means it cannot be reshaped. Say so.

## 2. Open it and look

    .venv/bin/palette asset open NAME

This creates `refine/NAME/` with `source.png`, `sculpt.py` and `shape.png` (the source
image beside front, left and back views). If a `-refined` version exists, open that name: its
earlier edits come back in `sculpt.py`.

Read `shape.png` and `source.png`. Then zoom in on the face, both hands and both feet:

    .venv/bin/palette asset show NAME --view 0,0,0,0.4,0.1,0.4 --view 30,0,0,0.4,0.1,0.4

A view is `front`, `back`, `left`, `right`, `top` or `YAW,PITCH,X,Y,Z,SPAN`. The yellow rulers
give model coordinates: read positions from them, never guess. Y is up, the subject faces +Z,
and +X is on the right of the front view.

List what is wrong before touching anything: closed or missing eyes, lumpy skin, missing brows,
merged fingers or toes, melted hair, ragged ornaments. Compare with the source image, and fix
what people notice first: the face, then hands and feet, then hair, then clothes.

Then decide where each thing belongs. The engine should make the light and shadows, so a shadow
painted in the source image is a clue to a form, not something to keep:

- **Mesh**: whatever changes the outline or shows from the side. Nose, brows, lips, fingers, toes,
  hair locks, belt buckles, thick straps, muscles. Sculpt these.
- **Texture**: relief too fine for that. Engravings, braid patterns, stitches, leather grain, wood
  grain, scars. Leave them for `/refine-texture` and list them in your report.
- **Color only**: tattoos, war paint, stains, painted patterns. Never sculpt these.

## 3. Sculpt

Edit `sculpt(s)` in `refine/NAME/sculpt.py`. It always starts from the clean surface, so
the file is the whole recipe: change numbers and run again, instead of adding corrections on
top. The brushes are documented in `palette/mesh/sculpt.py`; read it first.

    .venv/bin/palette asset sculpt NAME
    .venv/bin/palette asset show NAME --view ...

Lessons that save a pass:

- `refine` first. A point every 0.004 is too coarse for an eye (two rounds) or toes (one).
  Regions made before a `refine` no longer fit, so make them again after it.
- Order: refine, `smooth(..., shrink=True)` to melt the lumps, large forms, eyes, then ridges.
- Heights are small: brows 0.011, moustache 0.014, lids 0.004, nails 0.003 on a model about 2
  units tall. Taller than half the width looks like a sausage.
- Place things with `s.front(x, y)`, which returns the surface point there. Call it again after
  the surface moved.
- The center of a `bulge` must lie inside the body.
- Match the sockets the model already has, even when the drawing puts the eyes slightly
  elsewhere: the painter follows the shape.
- If a brush makes a part worse than before (compare with `show --base`), remove it.
- Call `s.detail(region)` on the face, hands and feet. They get about three times their share
  of the final triangles.

Clothes and armor come out fused with the body. Set each piece apart with
`s.part(region, lift, groove, edge, metal, rough)`: it raises the piece, cuts a groove around it and
gives it a material (metal=1, rough=0.35 for bronze; metal=0, rough=0.85 for cloth). Do this after
the large forms, one piece at a time. `s.material` changes a small thing without moving it.

- Build the region from positions first: `between` and tilted planes for belts and bracers. Then
  narrow it with `s.like(rgb)`. Color alone also grabs skin that has the same tint.
- Check it before using it: `s.mark(region)` shows it in cyan in `asset show`. Remove the mark after.

Two calls act on the paint, not the shape:

- `s.closeup(center, size)` paints a cube of half-width `size` a second time, large. Always use it
  on the face, with the whole head and a little neck inside. It adds about 25 seconds, and it
  keeps the colors of the first paint: it sharpens, it does not invent.
- `s.color(center, radii, rgb)` paints an ellipsoid of color by hand. The painter leaves small
  things skin-colored, so eyes always need it: the white, the iris, the pupil, then a row of dark
  strokes over the top of the iris for the upper lid. Without that lid the subject looks
  surprised. Take the colors from the source image, a little muted.

Look at every pass from the front and from 30 degrees. Two or three passes are normal. Stop when
nothing obvious is wrong. Do not chase perfection: the user reviews it.

## 4. Publish

Painting needs the GPU, so the studio must not be building. It takes about two minutes.

    .venv/bin/palette asset publish NAME

It reduces and repaints the shape, applies `texture.py` if there is one, then adds `NAME-refined` to the library. The version it
replaces is kept in a hidden `assets/.replaced-...` folder. Read `result.png`, and zoom in on
the painted model with `show NAME --result --view ...`. If the paint shows a sculpting mistake
(paint sliding off an eye, a crack), fix the script and publish again.

## 5. Report

Tell the user, briefly and honestly: the asset's name to open in **3D assets**, what you
changed, what is still not right, and ask what they want changed. Texture-only problems are for
`/refine-texture`: mention them, do not sculpt around them. Do not commit anything: assets
and workspaces are not tracked by git.
