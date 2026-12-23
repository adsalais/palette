"""From voxels to a game model: a light mesh for the large forms, textures for everything finer."""

import numpy as np
from PIL import Image

from .clean import Clean, vertex_normals
from .finish import pad, save_painted, texels
from .voxels import BOUND, UNIT


class Paint:
    """The paint of a finished GLB, to look up by place."""

    def __init__(self, positions, faces, uv, image):
        from scipy.spatial import cKDTree

        places, colors = [], []
        for at, f, w in texels(uv, faces, len(image)):
            places.append(np.einsum("ij,ijk->ik", w, positions[faces[f]]).astype(np.float32))
            colors.append(image[at])
        self.tree, self.colors = cKDTree(np.concatenate(places)), np.concatenate(colors)

    def __call__(self, points):
        return self.colors[self.tree.query(points, workers=-1)[1]]


def original_paint(glb, surface):
    """The generated paint without its painted shadows."""
    from .albedo import read_paint
    from .glb import Glb
    from .occlusion import lift_shadows, spread

    data = Glb.read(glb)
    primitive = data.doc["meshes"][0]["primitives"][0]
    at = primitive["attributes"]
    positions, uv = data.array(at["POSITION"]), data.array(at["TEXCOORD_0"])
    faces = data.array(primitive["indices"]).reshape(-1, 3).astype(np.int64)
    image = np.asarray(read_paint(glb)[2][..., :3], np.float32) / 255
    openness = spread(surface.openness, surface.points, positions, faces, uv, len(image))
    return Paint(positions, faces, uv, lift_shadows(image, openness, positions, faces, uv))


def dense(voxels, relief):
    """The full mesh with normals, without the crumbs that brushes can leave."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points, faces = voxels.mesh(relief)
    a, b, c = faces.T
    links = coo_matrix((np.ones(2 * len(a), bool), (np.r_[a, a], np.r_[b, c])), (len(points),) * 2)
    part = connected_components(links, directed=False)[1][a]
    keep = np.bincount(part)[part] >= 400
    used, remap = np.unique(faces[keep], return_inverse=True)
    points, faces = points[used].astype(np.float32), remap.reshape(-1, 3)
    return Clean(points, vertex_normals(points, faces), faces)


def surface_colors(voxels, points, paint):
    """Color of surface points: what was painted here, over the original paint."""
    rgb, edit = voxels.sample(points, "rgb", "edit")
    edit = edit[:, None]
    old = np.flatnonzero(edit[:, 0] < 0.99)
    result = rgb.copy()
    if len(old):
        result[old] += (1 - edit[old]) * (paint(points[old]) - rgb[old])
    return result


def split_long(points, faces, surface, longest):
    """Halve edges over `longest` and put the new points on the surface. Large triangles fold badly in motion."""
    from scipy.spatial import cKDTree

    tree = None
    while True:
        edges = np.sort(np.stack((faces, np.roll(faces, -1, 1)), -1), -1)
        keys, where = np.unique(edges[..., 0] * len(points) + edges[..., 1], return_inverse=True)
        where = where.reshape(-1, 3)
        a, b = points[keys // len(points)], points[keys % len(points)]
        long = np.linalg.norm(a - b, axis=1) > longest
        if not long.any():
            return points, faces
        tree = tree or cKDTree(surface.points)
        new = (a[long] + b[long]) / 2
        near = tree.query(new, workers=-1)[1]
        n = surface.normals[near]
        away = np.einsum("ij,ij->i", new - surface.points[near], n)[:, None]
        # Thin sheets have another side close by: never move far.
        new = new - np.clip(away, -longest / 8, longest / 8) * n
        middle = np.full(len(keys), -1)
        middle[long] = len(points) + np.arange(long.sum())
        points, m = np.concatenate((points, new.astype(points.dtype))), middle[where]
        # Turn each triangle so that its first edge is split, and its last one is not if any is whole.
        done = [faces[(m < 0).all(1)]]
        for turn in range(3):
            f, k = np.roll(faces, -turn, 1), np.roll(m, -turn, 1)
            one = (k[:, 0] >= 0) & (k[:, 1] < 0) & (k[:, 2] < 0)
            two = (k[:, 0] >= 0) & (k[:, 1] >= 0) & (k[:, 2] < 0)
            (a, b, c), p = f[one].T, k[one, 0]
            done += [np.column_stack((a, p, c)), np.column_stack((p, b, c))]
            (a, b, c), (p, q, _) = f[two].T, k[two].T
            done += [np.column_stack((p, b, q)), np.column_stack((a, p, q)), np.column_stack((a, q, c))]
        full = (m >= 0).all(1)
        (a, b, c), (p, q, r) = faces[full].T, m[full].T
        done += [np.column_stack(t) for t in ((a, p, r), (p, b, q), (r, q, c), (p, q, r))]
        faces = np.concatenate(done)


def light_mesh(surface, density, count, longest):
    """At most `count` triangles, more of them where density is 1, and no edges over `longest`.

    When that is too much for `count`, longer edges are allowed.
    """
    from scipy.spatial import cKDTree

    from ..refine import reduce

    light, goal = surface, count
    while True:
        mesh = reduce(light, density, goal)
        points, faces = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int64)
        result = split_long(points, faces, surface, longest)
        extra = len(result[1]) - count
        if extra <= 0:
            return result
        # Make room for the halves. Starting from the reduced mesh is quick.
        goal, longest = max(count // 2, len(faces) - round(1.2 * extra) - 2), longest * 1.1
        density = density[cKDTree(light.points).query(points, workers=-1)[1]]
        light = Clean(points, vertex_normals(points, faces), faces)


def bake(voxels, paint, path, count, size, tolerance=0.0006):
    """Write the GLB. Returns how far the mesh is from the voxels, and how many triangles it has."""
    import xatlas

    simple = voxels.simplified(tolerance)
    coarse = dense(simple, False)
    level = simple.locate(np.floor((coarse.points + BOUND) / UNIT))[2]
    del simple
    print(f"The octree keeps {len(coarse.faces):,} triangles for the mesh, the rest is texture", flush=True)
    points, faces = light_mesh(coarse, np.minimum(level / 2, 1.0).astype(float), count, 0.035)
    del coarse
    print(f"Reduced to {len(faces):,} triangles", flush=True)
    vertices, faces, uv = xatlas.parametrize(points, faces.astype(np.uint32))
    positions, faces = points[vertices], faces.astype(np.int64)
    uv = uv.astype(np.float32)
    full = dense(voxels, True)
    image, orm = np.zeros((size, size, 3), np.float32), np.zeros((size, size, 3), np.float32)
    from scipy.spatial import cKDTree

    tree, open_, worst = cKDTree(full.points), full.openness, []
    for at, f, w in texels(uv, faces, size):
        p = np.einsum("ij,ijk->ik", w, positions[faces[f]])
        far, near = tree.query(p, workers=-1)
        # Drop onto the voxel surface along its normal.
        n = full.normals[near]
        p = p - np.einsum("ij,ij->i", p - full.points[near], n)[:, None] * n
        image[at] = surface_colors(voxels, p, paint)
        metal, rough = voxels.sample(p, "metal", "rough")
        orm[at] = np.column_stack((open_[near], rough, metal))
        worst.append(np.percentile(far, 99))
    image, orm = pad(image, faces, uv), pad(orm, faces, uv)
    half = orm.reshape(size // 2, 2, size // 2, 2, 3).mean((1, 3))
    picture = Image.fromarray(np.rint(image.clip(0, 1) * 255).astype(np.uint8))
    save_painted(path, full, positions, faces, uv, picture, size=size, orm=half)
    return max(worst), len(faces)
