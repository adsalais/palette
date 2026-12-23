---
name: animate
description: Give a 3D asset a skeleton and animation clips - idle, walk, run, attack and more - and put the moving model in the studio's library for review. Use for /animate, or when the user asks to rig an asset, make it move, or change one of its clips.
argument-hint: <which asset> [which motions]
---

# Animate an asset

This comes after `/sculpt`. You place the joints, BoneDry binds the skin and makes the motion, and the user reviews the clips in the studio.
The result is a separate asset named `NAME-animated`. Run everything from the repository root. No
GPU is needed.

## 1. Find and open

    .venv/bin/palette asset find the dwarf
    .venv/bin/palette asset open NAME

One match: use it. Several: ask which one, unless they are versions of the same asset. Then take
the most finished: `-animated` to change its clips, otherwise `-voxel`.

The clips go on the light model of the sculpture. Make it when it is missing or older than the recipe:

    .venv/bin/palette asset bake NAME --draft --levels 1

A character must stand in a
T-pose or an A-pose with its legs apart. If its arms touch its body, say that it will not bend well.

## 2. Place the joints

    .venv/bin/palette asset animate NAME --draft

The first run writes an example `refine/NAME/rig.py`. Read the joints off the rulers of
`palette asset show NAME`, and put them in `r.biped(...)`. Limbs are those at +X; the other side is
mirrored. A place is (x, y), halfway through the body, or (x, y, z). Run again and read `rig.png`:
every red joint must sit in the middle of the real elbow, knee, wrist and so on.

- `r.arms(down, bend)` lowers the arms of a T-pose before any motion. About 60 for a stocky body, 75
  for a slim one. For an A-pose, only the angle that remains. `arms=` on a clip overrides it.
- `r.attach(region, bone)` makes a part follow one bone. Nearly always needed: hair, hat and beard
  top to `head`, belt, skirt and loincloth to `pelvis`, a backpack to `chest`.
- `r.torso(region)` stops the arms from pulling on the ribs and the chest when a T-pose is lowered.
- `r.whole(region)` around `r.like(color)` closes its gaps. Without it, dark grooves in a beard or a
  cloth follow other bones and the part turns spiky.
- Hard pieces (bracers, shin guards, rings, chains) each need an `attach` to one bone.
- Other creatures: `r.bone(name, parent, head, tail)`. BoneDry's clips find bones by name; see
  `palette tool bonedry spec --gamedev`.

## 3. Make the clips

`r.clip(name, motion, duration, loop)`, where `motion` is BoneDry code:

- `idle_breathe(amp=1.0)` with a duration of 3
- `walk_cycle(speed=0.5, stride=0.6)` and `run_cycle(speed=1.6, stride=0.9)`. Sizes are in model
  units, and models are about 2 tall. Short legs need short strides.
- `swing_attack(arm="right")`, `hit_react(...)`, `jump_arc(...)` with `loop=False`

Several can be chained with ` | `. Start with idle, walk, run and what the user asked for.

    .venv/bin/palette asset frames NAME walk
    .venv/bin/palette asset frames NAME walk --view 90,0,0,1,0,2.3

Read `frames-walk.png`. Whole figures hide tears: also look closely with a small SPAN, such as
`--view 20,0,0,1.15,0,0.9`, at the largest pose of each clip. Here the ground is y=0. Look for torn cloth, arms through the body,
collapsed shoulders, spikes in hair and beards, and feet under the ground: the command prints the lowest point of each clip,
and below -0.03 is visible.

## 4. Publish and report

    .venv/bin/palette asset animate NAME

Tell the user to open `NAME-animated` in **3D assets**, where each clip has a button. List the clips,
say what is not right, and ask what to change. The GLB holds the skeleton and all clips, for
Godot, Unity, Unreal or Blender. Do not commit anything: assets and workspaces are not tracked.
