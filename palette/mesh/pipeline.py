"""Batch generation, decoding, export and worker process entry points."""

import json
import multiprocessing as mp
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import storage
from .files import IMAGES, LATENT, OCTREE, inputs, metadata, needs_export
from .lod import ambiguous_cells, lod_resolutions, lods
from .metrics import measure, recover
from .models import MODELS, PACK_VERSION, Backend, checkpoint_id, digest, setup
from .preview import render
from .simplify import simplify
from .surface import BOUND, VERSION, MortonLeaves, Refiner, Surface, oct_decode, save_npz, seed_size
from .thin import ClusterMesh, defects


def modes(model, requested):
    if model == "mini":
        return ["fp16"]
    return ["fp8", "fp4"] if requested == "both" else [requested or "fp8"]


def upgrade(path, reconstruction="midpoint"):
    tree = Surface.load(path, reconstruction=reconstruction)
    with np.load(path, allow_pickle=False) as data:
        version = int(data["version"])
    if version < VERSION:
        tree.save(path, metadata(path))
        print(f"Upgraded {path} to solid octree v{VERSION}")
    return tree


def completed(journal, path):
    if journal:
        with journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(str(path)) + "\n")


def batch_worker(target, *params):
    # A worker may die before returning, including an OS kill under RAM pressure.
    # Only trust outputs committed during this attempt, especially with --force.
    with TemporaryDirectory() as tmp:
        journal = Path(tmp) / "finished"
        worker = mp.get_context("spawn").Process(target=target, args=(*params, journal))
        worker.start()
        worker.join()
        saved = []
        if journal.exists():
            saved = [
                Path(json.loads(line))
                for line in journal.read_text().splitlines(keepends=True)
                if line.endswith("\n")
            ]
        return saved, worker.exitcode


def encode(args, jobs, quant, journal=None):
    with measure(args, "load_encoder", quant=quant) as row:
        backend = Backend(args.model, args, quant)
        row["packing"] = getattr(backend, "pack_status", None)
    errors = []
    for i, (src, out, meta) in enumerate(jobs, 1):
        print(f"Generating {i}/{len(jobs)}  {src}  {quant}", flush=True)
        try:
            with measure(args, "encode", quant=quant, item=src):
                data = backend.generate(src, args.seed, args.steps)
                save_npz(out, meta=json.dumps(meta), latent=data)
                completed(journal, out)
                print(f"Saved {out}", flush=True)
        except Exception as exc:
            print(f"{src}: {exc}", file=sys.stderr)
            errors.append(src.name)
        else:
            continue
        recover()
    if errors:
        raise RuntimeError(f"Generation failed for {', '.join(errors)}")


def generation_batch(args):
    files = inputs(args.inputs, IMAGES)
    args.checkpoint_id = checkpoint_id(args.model, args.weights)
    outputs = []
    failures = []
    fingerprints = {}
    for src in files:
        try:
            fingerprints[src] = digest(src)
        except OSError as exc:
            failures.append(f"{src}: {exc}")
    for quant in modes(args.model, args.quant):
        jobs = []
        for src, fingerprint in fingerprints.items():
            meta = dict(
                model=args.model,
                quant=quant,
                seed=args.seed,
                steps=args.steps,
                source=src.name,
                sha256=fingerprint,
                cpu_conditioner=args.cpu_conditioner,
                device=args.device,
                checkpoint=args.checkpoint_id,
                encoder_version=2,
                pack_version=PACK_VERSION if quant != "fp16" else None,
                fused=args.fused and quant != "fp16" and args.device == "cuda",
            )
            out = args.output / args.model / "latents" / f"{src.stem}.{quant}{LATENT}"
            if out.exists() and not args.force:
                try:
                    with measure(args, "encode", gpu=False, item=src, quant=quant, status="cached"):
                        if metadata(out) != meta:
                            raise ValueError(
                                f"{out} has different settings or input. Use another --output or --force."
                            )
                        print(f"Reusing {out}")
                        outputs.append(out)
                except Exception as exc:
                    print(f"{src}: {exc}", file=sys.stderr)
                    failures.append(exc)
            else:
                jobs.append((src, out, meta))
        if jobs:
            saved, code = batch_worker(encode, args, jobs, quant)
            if code:
                failures.append(quant)
                outputs.extend(saved)
                print(f"{quant} worker exited with {code}. Retained {len(saved)} latents.", file=sys.stderr)
            else:
                outputs.extend(out for _, out, _ in jobs)
    return outputs, failures


def demo_field(p):
    """An analytic fluted vase with a hollow neck. Exercises the real meshing path."""
    x, y, z = p.T
    r = np.hypot(x, z)
    radius = (
        0.267 + 0.35 * np.exp(-(((y + 0.22) / 0.48) ** 2)) + 0.069 * np.exp(-(((y - 0.736) / 0.056) ** 2))
    )
    radius += 0.028 * np.cos(20 * np.arctan2(x, z) + 3 * y) * np.exp(-(((y + 0.2) / 0.52) ** 4))
    return np.minimum.reduce([radius - r, np.maximum(r - radius + 0.088, -0.708 - y), y + 0.80, 0.774 - y])


def tree_model(meta):
    model = meta.get("model")
    return model if model in (*MODELS, "demo") else "unknown"


def repack(args):
    for path in inputs(args.inputs, OCTREE):
        tree = Surface.load(path, reconstruction="midpoint")
        meta = metadata(path)
        model = tree_model(meta)
        out = args.output / model / str(tree.n) / path.name
        if path.resolve() == out.resolve() or (out.exists() and not args.force):
            raise ValueError(f"Choose a fresh --output directory for {path}")
        with measure(args, "repack", gpu=False, item=path, model=model, resolution=tree.n) as row:
            if args.offset_bits is not None:
                if args.offset_bits > tree.offset_bits:
                    raise ValueError("Missing offset precision cannot be recovered. Use the original tree.")
                tree.offset_bits = args.offset_bits
            tree.compression = args.compression
            tree.rgb565 |= args.rgb565
            if tree.rgb is not None:
                tree.paint["rgb565"] = tree.rgb565
            tree.save(out, meta)
            row.update(original_bytes=path.stat().st_size, bytes=out.stat().st_size)
            print(f"{out}  {row['original_bytes']:,} → {row['bytes']:,} bytes")


def write_tree(args, path, tree, details, preview, cached, journal):
    target = tree.n in args.resolution
    with measure(
        args,
        "save",
        gpu=False,
        model=details["model"],
        quant=details.get("quant"),
        resolution=tree.n,
        item=path,
    ) as row:
        if not cached:
            tree.compression = args.compression
            tree.offset_bits = args.offset_bits
            tree.save(path, details)
        row.update(cells=len(tree.ids), bytes=path.stat().st_size)
        if target:
            completed(journal, path)
        if not len(tree.ids):
            print(f"Uniform {'full' if tree.root_full else 'empty'} volume at {path}.")
            return
        base = path.name.removesuffix(OCTREE)
        png, ply = path.with_name(base + ".png"), path.with_name(base + ".ply")
        # Zero-offset archives can produce either mesh from the same bytes.
        # Timestamps alone cannot tell which reconstruction a prior export used.
        refresh = not cached or tree.offset_bits == 0
        want_png = preview and (refresh or needs_export(path, png))
        want_ply = (
            args.mesh
            and target
            and not getattr(args, "texture", False)
            and (refresh or needs_export(path, ply))
        )
        if not cached and (want_png or want_ply):
            if tree.offset_bits == 6:
                tree.offsets = storage.EIGHT[storage.SIX[tree.offsets]]
            else:
                tree.reconstruct(args.reconstruction)
        if want_png:
            render(tree, png)
            print(f"Preview {png}", flush=True)
        if want_ply:
            tree.ply(ply)


def decode_object(args, name, meta, query, targets, journal=None):
    model = meta["model"]
    details = dict(
        meta,
        seed_grid=args.seed_grid,
        decoder_version=2,
        decoder_device=getattr(args, "device", "cpu"),
        chunk=getattr(args, "chunk", None),
    )

    def counted(points):
        row["points"] += len(points)
        return query(points)

    refiner = Refiner(counted, args.seed_grid, cache=model != "demo")
    folder = args.output / model
    # Keep one writer at most. A preview is visible before continuing refinement.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for n, preview in targets:
            path = folder / str(n) / (name + OCTREE)
            with measure(
                args,
                "decode",
                model=model,
                quant=meta.get("quant"),
                item=path,
                resolution=n,
                gpu=model != "demo",
            ) as row:
                row["points"] = 0
                cached = False
                if path.exists() and not args.force:
                    with np.load(path, allow_pickle=False) as header:
                        cached = (
                            int(header["resolution"]) == n
                            and int(header.get("offset_bits", 8)) == args.offset_bits
                            and str(header.get("compression", "deflate")) == args.compression
                            and json.loads(str(header["meta"])) == details
                        )
                        current = int(header["version"]) == VERSION
                if cached:
                    print(f"Reusing {path}")
                    row["status"] = "cached"
                    target = n in args.resolution
                    want_ply = args.mesh and target and not getattr(args, "texture", False)
                    if (
                        current
                        and n == targets[-1][0]
                        and (args.offset_bits or not (preview or want_ply))
                        and not (preview and needs_export(path, path.with_name(name + ".png")))
                        and not (want_ply and needs_export(path, path.with_name(name + ".ply")))
                    ):
                        if pending:
                            pending.result()
                        if target:
                            completed(journal, path)
                        continue
                    tree = upgrade(path, args.reconstruction if preview or want_ply else "midpoint")
                    refiner.resume(tree)
                else:
                    # An earlier invocation or a preview pass may have already
                    # saved the last compatible parent grid. Reuse its active cells.
                    seed = seed_size(n, args.seed_grid)
                    if not args.force and (not refiner.n or seed_size(refiner.n, args.seed_grid) != seed):
                        parent = n
                        while parent > seed:
                            parent //= 2
                            source = folder / str(parent) / path.name
                            if source.exists() and metadata(source) == details:
                                refiner.resume(Surface.load(source, reconstruction="midpoint"))
                                break
                    print(f"Extracting {path}", flush=True)
                    tree = refiner.extract(n)
                row["cells"] = len(tree.ids)
                if not len(tree.ids):
                    row["status"] = "uniform"
            if pending:
                pending.result()
                pending = None
            if preview or cached or n == targets[-1][0]:
                write_tree(args, path, tree, details, preview, cached, journal)
            else:
                pending = pool.submit(write_tree, args, path, tree, details, preview, cached, journal)
            del tree
    return path


def decode(args, files, journal=None):
    backend = None
    model = None
    records, errors = [], []
    for path in files:
        try:
            meta = dict(metadata(path), latent_sha256=digest(path))
            if meta["model"] not in MODELS:
                raise ValueError("Unknown latent model")
        except Exception as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            errors.append(path.name)
            continue
        if model and model != meta["model"]:
            raise ValueError("Decode one model family at a time. FP8 and FP4 latents can share its VAE.")
        model = meta["model"]
        records.append((path, meta))
    if model:
        signature = getattr(args, "checkpoint_id", None) or checkpoint_id(model, args.weights)

    def decode_one(path, meta, targets):
        nonlocal backend
        if meta.get("checkpoint", signature) != signature:
            raise ValueError(
                "The latent was generated with a different checkpoint. Select matching --weights."
            )
        field = None

        def lazy_query(points):
            nonlocal backend, field
            if backend is None:
                backend = Backend(model, args)
            if field is None:
                with np.load(path, allow_pickle=False) as data:
                    field = backend.field(data["latent"], args.chunk)
            return field(points)

        decode_object(
            args,
            path.name.removesuffix(LATENT),
            dict(meta, decoder_checkpoint=signature),
            lazy_query,
            targets,
            journal,
        )

    targets = resolutions(args)
    # Large batches get all their previews first without retaining GPU features
    # for the whole queue. A single object keeps its features across all grids.
    passes = [targets]
    if len(records) > 1 and len(targets) > 1 and targets[0][1]:
        passes = [targets[:1], targets[1:]]
    for group in passes:
        for path, meta in records:
            if path.name in errors:
                continue
            try:
                decode_one(path, meta, group)
            except Exception as exc:
                print(f"{path}: {exc}", file=sys.stderr)
                errors.append(path.name)
            else:
                continue
            recover()
    if errors:
        raise RuntimeError(f"Decoding failed for {', '.join(errors)}")


def resolutions(args):
    targets = sorted(set(args.resolution))
    if args.preview:
        targets = sorted(set(targets + [min(args.preview, targets[0])]))
    for n in targets:
        seed_size(n, args.seed_grid)
    return [(n, args.preview != 0 and n == targets[0]) for n in targets]


def isolated(target, *params):
    worker = mp.get_context("spawn").Process(target=target, args=params)
    worker.start()
    worker.join()
    if worker.exitcode and worker.exitcode < 0:
        raise RuntimeError(
            f"{target.__name__} was stopped by signal {-worker.exitcode}. "
            "Signal 9 usually means the system ran out of memory."
        )
    if worker.exitcode:
        raise RuntimeError(f"{target.__name__} failed with exit code {worker.exitcode}")


def export_lods(args, paths):
    standalone = args.action == "lod"
    root = args.output if standalone else args.output / "lod"
    requested = args.resolution if standalone else args.lod
    failed = []
    for path in paths:
        try:
            with measure(args, "lod_source", gpu=False, item=path) as row:
                name = path.name.removesuffix(OCTREE)
                with np.load(path, allow_pickle=False) as header:
                    n = int(header["resolution"])
                    model = tree_model(json.loads(str(header["meta"])))
                targets = lod_resolutions(n, requested)
                row.update(model=model, source_resolution=n, targets=targets)
                _export_levels(args, path, root / model, name, targets)
        except Exception as exc:
            if len(paths) == 1:
                raise
            print(f"{path}: {exc}", file=sys.stderr)
            failed.append(path.name)
    if failed:
        raise RuntimeError(f"LOD export failed for {', '.join(failed)}")


def _cached_lod(manifest, files, settings):
    try:
        cached = json.loads(manifest.read_text())
        if not isinstance(cached, dict) or cached.get("settings") != settings:
            return None
        if any((manifest.parent / f).stat().st_size != cached["sizes"][f] for f in files):
            return None
        return cached["mesh"] if isinstance(cached["mesh"], dict) else None
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _reduce_lod(args, grid, previous, fraction, stats):
    """Keep the original grid's budget even when reducing a preceding mesh."""
    count = sum(map(len, grid.triangles()))
    stats["original_triangles"] = count
    mesh, ratio = grid, fraction
    if previous is not None:
        parent_count = sum(map(len, previous.triangles()))
        if parent_count and count:
            mesh = previous
            stats.update(simplified_from=previous.n, input_triangles=parent_count)
            ratio = min(1.0, max(4, round(count * fraction)) / parent_count)
    if not count:
        return grid
    result = simplify(
        mesh,
        ratio,
        vertex_placement=args.vertex_placement,
        protect_features=args.protect_features,
        optimize_triangles=args.optimize_triangles,
    )
    if result.n != grid.n:
        # Sampling radii, preview batching and subsequent levels use the target grid.
        if isinstance(result, ClusterMesh):
            return replace(result, n=grid.n)
        p = result.vertices()
        faces = np.concatenate(list(result.triangles()))
        _, bad, flipped = defects(p, oct_decode(result.normals), faces)
        return ClusterMesh(
            grid.n, p, result.normals, faces, result.rgb, ambiguous_cells(result.masks), bad, flipped
        )
    return result


def _export_levels(args, path, folder, base_name, targets):
    # Check before loading large arrays. A level is reusable only when its input,
    # settings and all requested files match the last completed export.
    signature = digest(path)
    # Use decimal arithmetic for stable filenames (0.75 * 0.8 becomes 0.6).
    start = Decimal(str(args.simplify))
    factor = Decimal(str(args.simplify_factor))
    progressive = args.simplify_mode == "progressive"
    paint = None
    if args.normal_map:
        from .albedo import paint_source

        paint = paint_source(path, args.lod_texture)
    paint_hash = digest(paint) if paint else None
    sequence = []
    pending = {}
    # Count all requested grids, including cache hits, from finest to coarsest.
    for level, n in enumerate(targets):
        fraction = float(start * factor**level)
        if fraction == 0:
            raise ValueError(f"Simplification fraction too small at grid {n}")
        name = f"{base_name}.keep-{fraction}" if fraction < 1 else base_name
        size = max(64, args.normal_map * n // targets[0]) if args.normal_map else 0
        sequence.append([n, fraction])
        settings = dict(
            source_sha256=signature,
            resolution=n,
            reconstruction=args.reconstruction,
            normal_map=size,
            simplify=fraction,
            simplify_mode=args.simplify_mode,
            preceding=sequence[:-1] if progressive else [],
            vertex_placement=args.vertex_placement,
            protect_features=args.protect_features,
            optimize_triangles=args.optimize_triangles,
            optimize_uv=args.optimize_uv,
            lod_texture=args.lod_texture,
            paint_sha256=paint_hash,
            protect_thin=args.protect_thin,
            previews=args.lod_previews,
            lod_version=4,
        )
        dest = folder / str(n)
        files = [name + ".ply"]
        if args.lod_previews:
            files.append(name + ".png")
        if size:
            files.extend([name + ".glb", name + ".normal.png"])
        if paint:
            files.append(name + ".albedo.png")
        manifest = dest / (name + ".lod.json")
        if not args.force and (cached := _cached_lod(manifest, files, settings)):
            with measure(args, "lod", gpu=False, item=path, resolution=n, fraction=fraction) as row:
                row.update(cached, status="cached")
                print(f"Reusing {dest / files[0]}")
            continue
        pending[n] = (name, dest, settings, files, manifest)
    if not pending:
        return
    source = MortonLeaves.load(path, load_rgb=paint is None and args.lod_texture != "none")
    atlas = None
    if paint:
        from .albedo import PaintAtlas

        atlas = PaintAtlas(paint)
    # A cache hit must not change the mesh that a later LOD is simplified from.
    # Replay only the necessary geometry, never its previews, maps or writes.
    requested = targets[: targets.index(min(pending)) + 1] if progressive else list(pending)
    levels = lods(source, requested, reconstruction=args.reconstruction, protect_thin=args.protect_thin)
    baker = None
    previous = None
    for level, n in enumerate(requested):
        if n not in pending:
            mesh = next(levels)
            fraction = sequence[level][1]
            if len(mesh.normals):
                previous = _reduce_lod(args, mesh, previous, fraction, {}) if fraction < 1 else mesh
            continue
        name, dest, settings, files, manifest = pending[n]
        fraction = settings["simplify"]
        with measure(args, "lod", gpu=False, item=path, resolution=n, fraction=fraction) as row:
            mesh = next(levels)
            if not len(mesh.normals):
                row["status"] = "uniform"
                print(f"Skipping {path} at {n}, no surface crosses this grid.")
                continue
            dest.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest) as tmp:
                work = Path(tmp)
                stats = {}
                if isinstance(mesh, ClusterMesh):
                    stats["clustered_from"] = mesh.n * 2
                    print(f"Protected thin features using the {mesh.n * 2} grid.")
                if fraction < 1:
                    with measure(args, "simplify", gpu=False, item=path, resolution=n) as reduction:
                        mesh = _reduce_lod(args, mesh, previous, fraction, stats)
                        reduction.update(
                            **stats,
                            triangles=sum(len(part) for part in mesh.triangles()),
                            fraction=fraction,
                        )
                if progressive:
                    previous = mesh
                if atlas:
                    # The PLY has one color per vertex. Sample GLB and preview
                    # texels separately from the original atlas.
                    colors = atlas.sample(mesh.vertices(), oct_decode(mesh.normals), 2 * BOUND / n)
                    mesh = replace(mesh, rgb=colors)
                stats["color_source"] = "paint" if atlas else "voxel" if mesh.rgb is not None else "none"
                count = mesh.ply(work / (name + ".ply"))
                if not count:
                    row["status"] = "no_faces"
                    print(f"Skipping {path} at {n}, no triangles.")
                    continue
                stats.update(vertices=len(mesh.normals), triangles=count)
                if isinstance(mesh, ClusterMesh):
                    stats.update(
                        ambiguous_cells=mesh.ambiguous_cells,
                        problem_edges=mesh.problem_edges,
                        flipped_faces=mesh.flipped_faces,
                    )
                    if mesh.problem_edges or mesh.flipped_faces:
                        print(
                            f"Warning: {name} at {n} still has {mesh.problem_edges} open or non-manifold "
                            f"edges and {mesh.flipped_faces} reversed or degenerate faces.",
                            file=sys.stderr,
                        )
                elif ambiguous := ambiguous_cells(mesh.masks):
                    print(
                        f"Warning: {name} at {n} has {ambiguous} cells with ambiguous "
                        "faces. Check thin features or use a finer grid.",
                        file=sys.stderr,
                    )
                    stats["ambiguous_cells"] = ambiguous
                else:
                    stats["ambiguous_cells"] = 0
                if args.lod_previews and not atlas:
                    render(mesh, work / (name + ".png"))
                if size := settings["normal_map"]:
                    if baker is None:
                        from .normalmap import AtlasFull, NormalBaker

                        baker = NormalBaker(source)
                    while True:
                        try:
                            stats.update(
                                baker.export(
                                    mesh,
                                    work,
                                    name,
                                    size,
                                    atlas=atlas,
                                    optimize_uv=args.optimize_uv,
                                    preview_albedo=args.lod_previews,
                                )
                            )
                            break
                        except AtlasFull:
                            # Dense meshes need more texels. Grow instead of losing the asset.
                            if size >= 4096:
                                raise
                            size *= 2
                            print(f"Using a {size}px normal map for {name} at {n}, it has {count:,} triangles.")
                row.update(stats)
                sizes = {f: (work / f).stat().st_size for f in files}
                (work / manifest.name).write_text(
                    json.dumps(dict(settings=settings, mesh=stats, sizes=sizes), indent=2)
                )
                # Publish the manifest last. A failed bake leaves prior exports alone.
                for filename in [*files, manifest.name]:
                    (work / filename).replace(dest / filename)
                print(f"{dest / files[0]}  {len(mesh.normals):,} vertices, {count:,} triangles")


def geometry(args, files):
    if not args.texture and not args.lod:
        decode(args, files)
        return

    # End the decoder process (and its CUDA context) before painting or CPU LODs.
    targets, code = batch_worker(decode, args, files)
    unpainted = None
    if targets and args.texture:
        from .paint import paint_batch

        sources = {}
        if args.action == "run" and not args.references:
            sources = {p.name: p for p in inputs(args.inputs, IMAGES)}
        try:
            paint_batch(args, targets, sources)
        except RuntimeError as exc:
            # Other textures and every octree are intact. Still build their LODs.
            unpainted = exc
    if args.lod:
        largest = str(max(args.resolution))
        export_lods(args, [p for p in targets if p.parent.name == largest])
    if code:
        raise RuntimeError(f"Decode worker exited with {code}. Retained {len(targets)} targets.")
    if unpainted:
        raise unpainted


def execute(args):
    if getattr(args, "compression", "deflate") != "deflate":
        storage.zstd_module()
    if args.action == "examples":
        from .workflow import copy_examples

        copy_examples(args.output)
    elif args.action == "repack":
        repack(args)
    elif args.action == "setup":
        setup()
    elif args.action == "probe":
        with measure(args, "probe"):
            from .quant import probe

            probe(args.device, args.fused)
    elif args.action == "query":
        tree = Surface.load(
            args.tree, reconstruction=args.reconstruction if args.point is not None else "midpoint"
        )
        if args.cell is not None:
            print(("empty", "full", "surface")[int(tree.classify(args.cell))])
        else:
            print("inside" if tree.contains(args.point) else "outside")
    elif args.action == "upgrade":
        for path in inputs(args.inputs, OCTREE):
            upgrade(path)
    elif args.action == "export":
        for path in inputs(args.inputs, OCTREE):
            tree = Surface.load(path, reconstruction=args.reconstruction)
            if not len(tree.ids):
                print(f"Skipping {path} (uniform volume)")
                continue
            name = path.name.removesuffix(OCTREE)
            folder = args.output / tree_model(metadata(path)) / str(tree.n) if args.output else path.parent
            folder.mkdir(parents=True, exist_ok=True)
            tree.ply(folder / (name + ".ply"))
            render(tree, folder / (name + ".png"))
            print(f"Exported {folder / name}.ply and .png")
    elif args.action == "demo":
        path = decode_object(args, "vase", {"model": "demo"}, demo_field, resolutions(args))
        if args.lod:
            export_lods(args, [path])
    elif args.action == "lod":
        export_lods(args, inputs(args.inputs, OCTREE))
    elif args.action == "decode":
        geometry(args, inputs(args.inputs, LATENT))
    elif args.action == "paint":
        from .paint import paint_batch

        paint_batch(args, inputs(args.inputs, OCTREE))
    else:
        lost = []
        if args.remove_background:
            from .cutout import cut_out

            # Later stages, including paint, use the isolated subject as their reference.
            sources, folder = inputs(args.inputs, IMAGES), args.output / "cutouts"
            isolated(cut_out, args, folder)
            args.inputs = [p for s in sources if (p := folder / (s.stem + ".png")).is_file()]
            lost = [f"{s} (background)" for s in sources if not (folder / (s.stem + ".png")).is_file()]
            if not args.inputs:
                raise RuntimeError("Background removal failed for every image. See the errors above.")
        files, failures = generation_batch(args)
        failures.extend(lost)
        if args.action == "run" and files:
            geometry(args, files)
        if failures:
            error = ValueError if all(isinstance(exc, ValueError) for exc in failures) else RuntimeError
            raise error(f"Generation failed for {', '.join(map(str, failures))}. See worker errors above.")
