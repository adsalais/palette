---
name: refine-texture
description: Touch up the texture of a 3D asset by hand from its source picture - remove blotches and painted outlines, correct colors, add wrinkles, scars and tattoos, turn drawn engravings into real relief, set what is metal, shiny or matte - and put it in the library for review. Use for /refine-texture, or when the user asks to fix or change the colors, paint or materials of an asset.
argument-hint: <which asset> [what to change]
---

# Refine the texture of an asset

This is the second of three steps: `/refine-mesh`, `/refine-texture`, `/animate`. You look at
the source picture, write touch-ups in a script, look at the result, publish it, and the user
reviews it in the studio. Run everything from the repository root. No GPU is needed.

## 1. Find and open

    .venv/bin/palette asset find the dwarf
    .venv/bin/palette asset open NAME-refined

One match: use it. Several: ask which one, unless they are versions of the same asset, then take
the `-refined` one. `open` brings back the earlier edits. If a texture command then says that the
asset has not been painted yet, it needs `palette asset publish NAME` once: that uses the GPU
for about two minutes, and the studio must not be building.

## 2. Look

    .venv/bin/palette asset texture NAME --draft
    .venv/bin/palette asset show NAME --result --view 0,0,0,0.42,0.1,0.36 --view 35,0,0,0.42,0.1,0.4

Read `refine/NAME/source.png` and `result.png`. Zoom in on the face, hands, clothes, gear and
back. List the differences with the picture, and sort them:

- **Wrong paint**: blotches, black outlines, hair color on skin, one side worse than the other.
- **Missing drawing**: wrinkles, scars, tattoos, chains.
- **Flat relief**: engravings, braids, stitches, leather and wood grain that are only drawn.
- **Material**: what is metal, what is polished, what is matte.
- **Wrong shape**: leave it for `/refine-mesh` and say so. Paint cannot repair an outline.

Never paint shadows or highlights: the engine makes them. The occlusion map is computed.

## 3. Paint

Write `def texture(t)` in `refine/NAME/texture.py`. It always starts from the untouched paint, so
the file is the whole recipe. Read `palette/mesh/texture.py` and `Regions` in
`palette/mesh/sculpt.py` first. A region is an array of 0 to 1 per texel, and regions multiply.

- `t.heal(region)` replaces blemishes by the colors around them. Best first tool.
- `t.color`, `t.tint` (keeps the strokes), `t.light`, `t.mirror` (copies the better side).
- `t.color(t.line([t.front(x, y), ...], width), rgb)` draws. Wrinkles are 0.0035 wide.
- `t.engrave(region, depth)` turns dark strokes into grooves: 0.003 for metal and hair, 0.0012 for
  skin. More looks noisy. Not on tattoos.
- `t.material(region, metal, rough)`: polished 0.25, worn metal 0.4, leather 0.6, skin 0.8.

Lessons that save a pass:

- `t.like(rgb)` alone catches the same color elsewhere. Always multiply it by a `ball` or `between`.
- Heal a slightly larger region than the blemish, or its rim is spread over the hole.
- Do not draw objects such as chains or rings: they look like stickers. They belong to the mesh.
- Take colors from the source picture, a little muted.

Run the draft, look from the front and from 35 degrees, correct. Two or three passes.

## 4. Publish and report

    .venv/bin/palette asset texture NAME

It takes about 30 seconds and replaces `NAME-refined` in the library. The version before it is kept
in a hidden `assets/.replaced-...` folder. A later `asset publish` applies `texture.py` again, so
nothing is lost when the shape changes.

Tell the user which asset to open in **3D assets**, what you changed, what is still not right, and
ask what they want changed. The studio shows the real materials and light; your previews do not.
Do not commit anything: assets and workspaces are not tracked by git.
