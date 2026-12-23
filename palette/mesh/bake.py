"""From voxels to models: at once with every triangle, or light with textures for a game."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ._native import Paint, reduce
from .finish import png, smooth_normals, texels
from .glb import Glb, linear, save, write_glb
from .normalmap import _tangents
from .surface import extract

REACH = 0.012  # how far the voxels are looked for around a fine mesh
SHARES = 1, 4, 16, 64, 250, 500, 1000  # the triangles of each model are the first one's divided by this
COARSE = 3000  # with fewer triangles than this only the outline of the shape counts
FINER = 0.25  # how much more each finer level of voxels counts when triangles are spent


def generated_paint(glb, voxels, cache):
    """The paint of a generated model without its painted shadows. Uses `cache` if it is there."""
    from .albedo import read_paint
    from .occlusion import lift_shadows

    cache = Path(cache)
    if not cache.is_file():
        data = Glb.read(glb)
        primitive = data.doc["meshes"][0]["primitives"][0]
        at = primitive["attributes"]
        points, uv = data.array(at["POSITION"]), data.array(at["TEXCOORD_0"])
        faces = data.array(primitive["indices"]).reshape(-1, 3).astype(np.int64)
        image = np.asarray(read_paint(glb)[2][..., :3], np.float32) / 255
        # A quarter of the size is enough for shadows.
        size, normals = len(image) // 4, smooth_normals(points, faces)
        openness, used = np.ones((size, size), np.float32), np.zeros((size, size), bool)
        for spot, f, w in texels(uv, faces, size):
            place, up = (np.einsum("ij,ijk->ik", w, v[faces[f]]).astype(np.float32) for v in (points, normals))
            openness[spot], used[spot] = voxels.tree.openness(place, up), True
        openness = Image.fromarray(extend(openness, used)).resize(image.shape[1::-1], Image.Resampling.BILINEAR)
        image = lift_shadows(image, np.asarray(openness), points, faces, uv)
        part = cache.with_name(cache.name + ".part")
        with part.open("wb") as file:
            np.savez(file, points=points, uv=uv, faces=faces.astype(np.uint32), image=_bytes(image))
        part.replace(cache)
    with np.load(cache) as data:
        return Paint(data["points"], data["uv"], data["faces"], data["image"])


def picture_paint(path, voxels):
    """The source picture projected through the model, for when there is no generated paint.

    Only the front is right. It is something to start from.
    """
    from scipy.ndimage import binary_erosion

    with Image.open(path) as image:
        image = image.convert("RGBA")
        image.thumbnail((2048, 2048))
    pixels = np.asarray(image)
    solid = pixels[..., 3] > 200
    if not solid.any():
        raise ValueError(f"{path} is empty")
    rows, columns = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
    points = voxels.mesh()[0]
    low, high = points.min(0), points.max(0)
    # One flat square in front of the model: the nearest place on it is straight ahead.
    scale = (high[:2] - low[:2]) / (np.ptp(columns) + 1, np.ptp(rows) + 1)
    x = low[0] - columns[0] * scale[0], low[0] + (image.width - columns[0]) * scale[0]
    y = high[1] + rows[0] * scale[1], high[1] - (image.height - rows[0]) * scale[1]
    corners = np.array([(x[a], y[b], 0) for b in (0, 1) for a in (0, 1)], np.float32)
    uv = np.array([(0, 0), (1, 0), (0, 1), (1, 1)], np.float32)
    faces = np.array([(0, 2, 1), (1, 2, 3)], np.uint32)
    # Drawn outlines and soft edges are no colors to continue with.
    inner = binary_erosion(solid, iterations=max(2, image.width // 200))
    colors = extend(pixels[..., :3], inner if inner.any() else solid)
    return Paint(corners, uv, faces, np.ascontiguousarray(colors))


def extend(image, used):
    from scipy.ndimage import distance_transform_edt

    return image[tuple(distance_transform_edt(~used, return_distances=False, return_indices=True))]


def _bytes(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def design(voxels, path):
    """Write every triangle, with colors in the points. Takes seconds. Returns the number of triangles."""
    points, normals, faces = voxels.tree.mesh(True, 400)
    rgb, metal, rough = voxels.colors(points)
    # Points hold no material, so each kind gets its own list of triangles.
    kind = np.where(metal > 0.5, 3, 0) + np.digitize(rough, (0.35, 0.65))
    kind = kind[faces[:, 0]]
    views, accessors, parts = [], [], []

    def add(array, component, shape, target, **extra):
        offset = sum(map(len, parts))
        parts.append(array.tobytes())
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(parts[-1]), target=target))
        if array.ndim > 1:
            views[-1]["byteStride"] = array.strides[0]
        at = len(views) - 1
        accessors.append(dict(bufferView=at, componentType=component, count=len(array), type=shape, **extra))
        return len(accessors) - 1

    four = np.zeros((len(points), 4), np.int8)
    four[:, :3] = np.rint(normals * 127)
    colors = np.full((len(points), 4), 65535, np.uint16)
    colors[:, :3] = np.rint(linear(rgb) * 65535)
    attributes = dict(
        POSITION=add(points, 5126, "VEC3", 34962, min=points.min(0).tolist(), max=points.max(0).tolist()),
        NORMAL=add(four, 5120, "VEC3", 34962, normalized=True),
        COLOR_0=add(colors, 5123, "VEC4", 34962, normalized=True),
    )
    primitives, materials = [], []
    for k in np.unique(kind):
        chosen = kind == k
        indices = add(faces[chosen].ravel(), 5125, "SCALAR", 34963)
        primitives.append(dict(attributes=attributes, indices=indices, material=len(materials)))
        roughness = float(rough[faces[chosen, 0]].mean())
        materials.append(dict(pbrMetallicRoughness=dict(metallicFactor=float(k >= 3), roughnessFactor=roughness)))
    scene = dict(
        asset=dict(version="2.0", generator="palette"),
        extensionsUsed=["KHR_mesh_quantization"],
        extensionsRequired=["KHR_mesh_quantization"],
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0)],
        meshes=[dict(primitives=primitives)],
        materials=materials,
        bufferViews=views,
        accessors=accessors,
    )
    save(path, scene, b"".join(parts))
    return len(faces)


def outline(voxels, gap=0.012, n=192, cells=256):
    """The shape without gaps narrower than about twice `gap`: points and triangles.

    Locks of hair, rings and cloth become one body with what is behind them. A mesh of a few hundred
    triangles then spends them on limbs, and not on layers that nobody can tell apart from far away.
    """
    from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, map_coordinates

    step = 2.2 / n
    axis = ((np.arange(n) + 0.5) * step - 1.1).astype(np.float32)
    layer = np.stack(np.meshgrid(axis[:1], axis, axis, indexing="ij"), -1).reshape(-1, 3)
    solid = np.empty((n, n, n), bool)
    for i, x in enumerate(axis):
        layer[:, 0] = x
        solid[i] = voxels.distance(layer.clip(-1, 1)).reshape(n, n) <= 0
    # Grow by the gap, fill what is enclosed, and shrink back.
    fat = binary_fill_holes(distance_transform_edt(~solid) * step < gap + step / 2)
    away = np.where(fat, 0.5 - distance_transform_edt(fat), distance_transform_edt(~fat) - 0.5) * step + gap
    away = gaussian_filter(away.astype(np.float32), 0.7)
    shape = extract(lambda p: -map_coordinates(away, ((p + 1.1) / step - 0.5).T, order=1), cells)
    return shape.vertices(), np.concatenate(list(shape.triangles())).astype(np.uint32)


def light_meshes(voxels, goals):
    """One smaller mesh for each of `goals`, a falling list of triangle counts: points, triangles and error.

    What costs least to lose goes first, wherever it is. Finer voxels count more, because someone asked for
    them. Below `COARSE` triangles the outline matters and detail does not: those start from `outline`.
    """
    # Long edges fold badly in motion. With few triangles they cannot be avoided.
    asked = [(goal, max(0.035, 12 / goal**0.5), True) for goal in goals]
    fine, coarse = [a for a in asked if a[0] >= COARSE], [a for a in asked if a[0] < COARSE]
    if fine:
        points, _, faces = voxels.tree.mesh(False, 400)
        yield from reduce(points, faces, 1 + FINER * voxels.tree.level(points).astype(np.float32), fine)
        del points, faces
    if coarse:
        points, faces = outline(voxels)
        yield from reduce(points, faces, np.ones(len(points), np.float32), coarse)


def unwrap(points, faces, size, cells=5):
    """Lay the triangles out flat. Returns the original point of each new one, the triangles and the UVs."""
    import xatlas

    # The time grows fast with the size of a piece: boxes take a tenth of it, for a few more seams.
    middle = points[faces].mean(1)
    box = ((middle - middle.min(0)) / (np.ptp(middle, axis=0).max() + 1e-6) * cells).astype(np.int64)
    box = np.unique(box @ (cells * cells, cells, 1), return_inverse=True)[1]
    atlas, parts = xatlas.Atlas(), []
    for i in range(box.max() + 1):
        ids, some = np.unique(faces[box == i], return_inverse=True)
        atlas.add_mesh(points[ids], some.reshape(-1, 3).astype(np.uint32))
        parts.append(ids)
    options = xatlas.PackOptions()
    options.resolution, options.padding = size, max(2, size // 1024)
    atlas.generate(pack_options=options)
    start, corners, triangles, uvs = 0, [], [], []
    for i, ids in enumerate(parts):
        origin, some, uv = atlas[i]
        corners.append(ids[origin])
        triangles.append(some + np.uint32(start))
        uvs.append(uv)
        start += len(origin)
    return np.concatenate(corners), np.concatenate(triangles), np.concatenate(uvs).astype(np.float32)


def bake(voxels, paths, count, size):
    """Write a game model of at most `count` triangles, and a lighter one for each further path: see `SHARES`.

    Each has its own textures, of half the size, and they are read from the voxels again. So the maps of a
    coarser model hold what its mesh has lost: the form in the normal map, its shade in the occlusion map.
    Yields the number of triangles, the error and the texture size of each.
    """
    goals = [max(count // share, 50) for share in SHARES[: len(paths)]]
    for k, (path, (points, faces, error)) in enumerate(zip(paths, light_meshes(voxels, goals))):
        wide = max(size >> k, min(size, 256))
        reach = min(max(REACH, 4 * error), 0.038)
        vertices, triangles, uv = unwrap(points, faces, wide)
        smooth = smooth_normals(points, faces.astype(np.int64)).astype(np.float32)
        # Fine meshes take the normals of the voxels. On coarse ones they would shade against the shape.
        normals = voxels.tree.onto(points, smooth, REACH)[1] if reach == REACH else smooth
        points, normals = points[vertices], normals[vertices]
        tangents = _tangents(points, normals, uv, triangles.astype(np.int64)).astype(np.float32)
        maps = voxels.tree.maps(points, normals, tangents, uv, triangles, wide, reach)
        with ThreadPoolExecutor() as pool:
            color, bumps, orm = pool.map(lambda image: png(Image.fromarray(image)), maps)
        handed = np.column_stack((tangents, np.ones(len(tangents), np.float32)))
        write_glb(path, points, normals, handed, uv, triangles, None, bumps, color, orm)
        yield len(triangles), error, wide
