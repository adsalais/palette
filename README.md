# Palette

A local studio that turns prompts or your own pictures into textured 3D assets. Everything runs on your own GPU, one model at a time, so a 6 GB laptop card is enough.

```
prompt or picture  →  star the good ones  →  Make 3D  →  assets/<image>/
```

Images are generated with FLUX.2 Klein through stable-diffusion.cpp. Shapes and textures come from Hunyuan3D.

## Requirements

- Linux x86-64 with an NVIDIA GPU and its driver. Tested on an RTX 3060 Laptop (6 GB) with 16 GB of RAM.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. uv fetches Python 3.12 if you don't have it.
- The Vulkan loader, `nvcc` and a C++ compiler it accepts. On Ubuntu:

  ```bash
  sudo apt install libvulkan1 nvidia-cuda-toolkit g++-13
  ```

- About 60 GB of free disk for the default install, including download caches.

If `nvcc --version` shows a release older than 12.4, install `g++-12` instead of `g++-13`. The installer picks the first compiler that works.

`nvcc` and `g++` are only needed for textures. Skip them with `./install.sh --no-texture`.

[Rust](https://rustup.rs) 1.85 or later builds the tools that sculpt and animate assets. Skip them with `--no-refine`.

## Install

```bash
./install.sh
./palette.sh
```

The second command opens the studio at <http://127.0.0.1:7860>. Press Ctrl+C in the terminal to stop it.

The installer first checks that the tools above are present, then skips whatever is already in place. Run it again after a failure or an interrupted download.

| Step | Where it comes from | Download |
|---|---|---|
| Python packages, including PyTorch | prebuilt | about 6 GB on disk |
| Texture rasterizer | **compiled on your machine**, about a minute | sources only |
| Sculta and BoneDry, mesh and animation tools | **compiled on your machine**, about two minutes | sources only |
| Image engine, stable-diffusion.cpp Vulkan | prebuilt, pinned, checked by SHA-256 | 49 MB |
| Image model, FLUX.2 Klein 4B Q4 with its text encoder and VAE | weights | 5.4 GB |
| Background removal, ISNet | weights | 0.2 GB |
| Shape model, Hunyuan3D 2.0 | weights, **packed to FP4 on your machine** | 4.9 GB |
| Texture models, Hunyuan3D Paint 2.0 Turbo | weights | 13.4 GB |

Only the rasterizer, Sculta and BoneDry have to be compiled.

| Option | Effect |
|---|---|
| `--no-texture` | No texture models, no compiler. Assets are octrees, with an optional PLY mesh |
| `--no-refine` | No voxel tools and BoneDry, no Rust |
| `--image-model klein-q5` | Larger image model instead of Q4 |
| `--shape-model 2.1` or `mini` | Another Hunyuan3D shape model |
| `--quant fp8` | Higher precision shape model, more memory |
| `--dry-run` | List the steps and any missing tool, change nothing in the model folders |

## Use the studio

1. **Get images.** Write a prompt in **Create**, or choose **Add your own images** (dropping files on the page also works). **Edit** changes an existing image from an instruction. Everything lands in the **Images** tab.
2. **Star** the ones you like. **Starred** shows only those.
3. **Make 3D** on a card builds that image. **Make 3D · N starred** builds every starred image that has no 3D asset yet. **Select** does the same for any selection. Builds start right away.
4. **Look at the result** in **3D assets**: turn it around, tag it, download its files. **Rename** also renames its folder and files, so it is easy to refer to. The source image keeps its name.

Images and builds share one queue, so you can keep adding work while something runs.

**Tags** group images and assets. A 3D asset takes over the tags its image has when the build finishes. After that each keeps its own.

**Cancel** keeps the finished stages of a build. It then waits at the top of **3D assets**, where **Continue** runs only what is missing and **Discard** deletes it.

**Building an image again** replaces its asset. It keeps its tags, and the old version moves to your desktop trash. On a disk without a trash it is kept in `assets/.replaced-…` instead.

### Settings

| Setting | Default |
|---|---|
| System prompt, added in front of your prompts | empty. A line such as "white background, whole object visible" helps the 3D step |
| Maximum batch | 6 images |
| Remove the background | on |
| Textured mesh | on |
| Maximum triangles | 60,000 |
| More 3D options | Hunyuan3D 2.0, FP4, 30 steps, seed 42, no PLY |

Images and octrees are always 512, textures 1024. In our comparison a 512 texture lost visible detail and 2048 added little.

## What you get

```
assets/dwarf/
  dwarf.glb           textured mesh, for Blender, Godot, Unity…
  dwarf.svo.npz       sparse octree, full detail on a 512 grid
  dwarf.png           the image without its background
  dwarf-preview.png   colored picture used in the library
  dwarf.ply           optional full-resolution mesh, often 25 MB or more
  asset.json          tags, source image and options
```

| Folder | Contents |
|---|---|
| `inputs/` | Images you added. Subfolders are not read |
| `output/` | Generated images with their settings, plus tags and stars |
| `assets/` | One folder per source image. Unfinished builds stay in `assets/.work/` until they complete |
| `weights/`, `sd/`, `.vendor/` | Image models, image engine, Hunyuan3D sources, Sculta and BoneDry |
| `~/.cache/huggingface`, `~/.cache/hy3d`, `~/.cache/palette` | Hunyuan3D weights, the packed copy, background removal |

Use other folders with `./palette.sh --inputs DIR --output DIR --assets DIR`. Other options: `--port`, `--no-open`, and `--private` on a shared computer.

**Coming from a version with an Approved tab?** The first start stars the originals of everything in `approved/` and keeps their tags. An approved image whose original is gone is copied to `inputs/`. The folder itself is left alone and no longer used.

## Tips and problems

- **Walls or a slab around the object.** The background was taken for part of the shape. Leave **Remove the background** on and use plain backgrounds. Compare with **Cut-out** in the 3D viewer.
- **Thin or dark parts are missing.** The background removal cut them. Add a PNG that is already transparent, it is used as is.
- **Textures are unavailable.** Run `./install.sh` again. It tests the rasterizer and rebuilds it if it no longer loads.
- **Textures stopped working after a `uv` command.** Plain `uv sync` and `uv run` remove the rasterizer. Use `uv run --no-sync`, and `./install.sh` to repair.
- **Out of GPU memory.** Close other programs that use the GPU. For images, choose **More options → One image at a time**.
- **A build failed.** Its card in **3D assets** links to the log.
- **The page looks outdated after an update.** Restart `./palette.sh` and reload.

## Command line

Everything also works without the studio, with more options such as simplified meshes for games:

```bash
uv run --no-sync palette image run -p "One clay jug on white"
uv run --no-sync palette mesh run inputs/lamp.png --mesh
```

### Improve an asset with Claude Code

Generated assets are rough. Open [Claude Code](https://claude.com/claude-code) in this folder and name one:

```
/sculpt the dwarf     reshape and repaint it in voxels, down to hair, rivets and engravings
/animate the dwarf    add a skeleton and clips: idle, walk, run, attack
```

Each one makes a first pass and adds a new asset, `…-voxel` or `…-animated`. Look at it in **3D assets**, say what to change, and it makes another. The original stays as it was. The steps are scripts in `refine/`, run by `palette asset`.

Sculpting needs only the generated octree. If the asset has no texture, it starts from the colors of its picture. `…-voxel` keeps every triangle, for a quick look. `palette asset bake` makes light models from it, `…-game` with 100,000 triangles and `…-lod1` to `…-lod6` with 25,000 down to 100. Their textures are read from the voxels again, so what a mesh has lost still shows in its normal and occlusion maps.

The bundled [BoneDry](https://github.com/wrong-nebula/bonedry) runs with `palette tool`:

```bash
uv run --no-sync palette tool bonedry spec
```

Ready-made workflows are kept in `tests/images/examples/` and `tests/mesh/examples/`. Copy them before running them, because their paths are relative to the copy:

```bash
uv run --no-sync palette image examples --output examples-image
uv run --no-sync palette mesh examples --output examples-mesh
```

## Develop

| Path | Contents |
|---|---|
| `palette/studio/` | Web server, job queue, 3D builds and the page itself (`static/`) |
| `palette/images/` | Image generation, library, tags and stars |
| `palette/mesh/` | Shapes, octrees, painting. Runs as separate processes to free memory between stages |
| `native/` | The voxel tools in Rust: sculpting, pictures, meshes and textures from an octree |
| `palette/setup.py`, `palette/tools.py`, `scripts/` | Installer |

The tests need no GPU and no weights:

```bash
.venv/bin/python -m unittest discover -s tests/images
.venv/bin/python -m unittest discover -s tests/mesh
```

## License

BoneDry is MIT or Apache-2.0. Palette builds it from its own source and runs it as a separate program.

Hunyuan3D is covered by Tencent's own license, not an open source one. It limits commercial use and states that it does not apply in the European Union, the United Kingdom and South Korea. Read `.vendor/Hunyuan3D-2/LICENSE` before you use or share the results.
