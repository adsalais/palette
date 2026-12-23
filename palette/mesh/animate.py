"""Give a painted model a skeleton and clips from a script. BoneDry binds the skin and makes the motion.

Its GLB has no texture, so the skin and the clips are put on the painted GLB, whose vertices keep
their order. Coordinates are those of the model: Y up, the subject faces +Z, its left arm is at +X.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .glb import Glb

FPS = 30
# BoneDry has Z up and its subjects face +X. In its GLB files that is Y up, facing +X.
TO_MODEL = np.array([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)


def ramp(low, high, value):
    t = np.clip((value - low) / max(high - low, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def shift(offset):
    result = np.eye(4)
    result[:3, 3] = offset
    return result


def turn_about(center, axis, degrees):
    from scipy.spatial.transform import Rotation

    turn = np.eye(4)
    turn[:3, :3] = Rotation.from_rotvec(np.eye(3)["xyz".index(axis)] * np.radians(degrees)).as_matrix()
    return shift(center) @ turn @ shift(-np.asarray(center))


class Rig:
    """What `rig(r)` in a workspace's rig.py fills in.

    A region is one weight from 0 to 1 per point: combine them with *, 1 - r and np.maximum.
    """

    def __init__(self, points, normals, paint):
        self.points, self.normals, self.paint = points, normals, paint
        # name: parent, head, tail, tag
        self.bones, self.clips, self.held = {}, [], []
        self.lowered, self.body = (0.0, 0.0), np.zeros(len(points))

    def ball(self, center, radii, soft=0.3):
        """1 inside an ellipsoid, fading to 0 at its border. `soft` is the share that fades."""
        q = (self.points - np.asarray(center, float)) / (np.ones(3) * radii)
        return 1 - ramp(1 - soft, 1, np.linalg.norm(q, axis=1))

    def between(self, axis, low, high, fade=0.03):
        """1 between two heights along "x", "y" or "z"."""
        value = self.points[:, "xyz".index(axis)]
        return ramp(low - fade, low, value) * (1 - ramp(high, high + fade, value))

    def facing(self, direction, limit=0.2):
        """1 where the surface looks toward `direction`, to keep a brush off the back side."""
        d = np.asarray(direction, float)
        return ramp(limit - 0.2, limit + 0.2, self.normals @ (d / np.linalg.norm(d)))

    def front(self, x, y, reach=0.008):
        """The frontmost surface point at (x, y)."""
        away = np.maximum(np.abs(self.points[:, 0] - x), np.abs(self.points[:, 1] - y))
        # Coarse meshes have no point that close. Look a little further before giving up.
        near = away < max(reach, away.min() * 1.5)
        if away.min() > 5 * reach:
            raise ValueError(f"No surface at x={x}, y={y}")
        return np.array([x, y, self.points[near, 2].max()])

    def like(self, rgb, tolerance=0.12):
        """1 where the original paint has this color (0-255), in light or in shadow.

        Multiply it by a `ball` or `between`: the same color may appear elsewhere.
        """
        wanted, paint = np.asarray(rgb, float) / 255, self.paint
        tint = paint / (paint.sum(1, keepdims=True) + 0.05) - wanted / (wanted.sum() + 0.05)
        light = np.abs(paint.max(1) - wanted.max())
        return 1 - ramp(tolerance * 0.7, tolerance * 1.3, np.hypot(np.linalg.norm(tint, axis=1), light * 0.2))

    def _smooth_paint(self):
        return self.paint

    def center(self, x, y, reach=0.05):
        """The point halfway between the front and the back of the body at (x, y)."""
        near = (np.abs(self.points[:, :2] - [x, y]) < reach).all(1)
        if not near.any():
            raise ValueError(f"No surface at x={x}, y={y}")
        z = self.points[near, 2]
        return np.array([x, y, (z.min() + z.max()) / 2])

    def bone(self, name, parent, head, tail, tag=None):
        """Add a bone. A place is (x, y), halfway through the body, or (x, y, z)."""
        if name in self.bones or (parent is not None and parent not in self.bones):
            raise ValueError(f"Bone {name}: the name is taken, or its parent {parent} does not exist yet")
        ends = [np.asarray(p, float) if len(p) == 3 else self.center(*p) for p in (head, tail)]
        self.bones[name] = parent, *ends, tag or name

    def biped(self, hips, spine, chest, neck, top, shoulder, elbow, wrist, hand, hip, knee, ankle, toe):
        """The skeleton BoneDry's clips expect. Limbs are given for the +X side and mirrored."""
        self.bone("pelvis", None, hips, spine)
        self.bone("spine", "pelvis", spine, chest)
        self.bone("chest", "spine", chest, neck)
        self.bone("head", "chest", neck, top)
        for side, sign in ("L", 1), ("R", -1):
            at = {
                key: (sign * place[0], *place[1:])
                for key, place in dict(
                    shoulder=shoulder, elbow=elbow, wrist=wrist, hand=hand, hip=hip, knee=knee, ankle=ankle, toe=toe
                ).items()
            }
            for name, parent, head, tail, tag in (
                ("thigh", None, "hip", "knee", "leg"),
                ("shin", "thigh", "knee", "ankle", "leg"),
                ("foot", "shin", "ankle", "toe", "foot"),
                ("upper_arm", None, "shoulder", "elbow", "arm"),
                ("forearm", "upper_arm", "elbow", "wrist", "arm"),
                ("hand", "forearm", "wrist", "hand", "arm"),
            ):
                parent = f"{parent}_{side}" if parent else "pelvis" if name == "thigh" else "chest"
                self.bone(f"{name}_{side}", parent, at[head], at[tail], f"{tag}_{side}")

    def arms(self, down=65, bend=15):
        """Lower the arms of a T-pose by `down` degrees and bend the elbows forward, in every clip."""
        self.lowered = down, bend

    def whole(self, region):
        """Close the gaps in a region picked by color, such as dark grooves in a beard, and drop its specks."""
        from scipy.spatial import cKDTree

        far, near = cKDTree(self.points).query(self.points, k=24, workers=-1)
        # Coarse and dense parts of the mesh count the same.
        share = np.exp(-((far / 0.012) ** 2))
        region = np.asarray(region, float)
        for _ in range(5):
            region = (region[near] * share).sum(1) / share.sum(1)
        return ramp(0.3, 0.6, region)

    def attach(self, region, bone):
        """Make a region follow one bone: hair and hats the head, a belt or a long beard the body."""
        if bone not in self.bones:
            raise ValueError(f"No bone named {bone}")
        self.held.append((np.asarray(region, float), bone))

    def torso(self, region):
        """Where `region` is 1 the skin does not follow the arms but the chest, so that ribs and pecs stay put."""
        self.body = np.maximum(self.body, np.asarray(region, float))

    def clip(self, name, motion, duration=1.0, loop=True, arms=None):
        """Add a clip. `motion` is BoneDry code such as "walk_cycle(speed=0.5, stride=0.3)".

        `arms` is (down, bend) for this clip only.
        """
        if name in [clip["name"] for clip in self.clips]:
            raise ValueError(f"There are two clips named {name}")
        self.clips.append(dict(name=name, motion=motion, duration=duration, loop=loop, arms=arms))

    def pose(self, arms):
        """The matrix that takes each bone from the rest pose to the pose the clips start from."""
        down, bend = arms or self.lowered
        poses = {name: np.eye(4) for name in self.bones}
        for side, sign in ("L", -1), ("R", 1):
            upper, lower = f"upper_arm_{side}", f"forearm_{side}"
            if upper in self.bones and lower in self.bones:
                poses[upper] = turn_about(self.bones[upper][1], "z", sign * down)
                elbow = (poses[upper] @ [*self.bones[lower][1], 1])[:3]
                poses[lower] = turn_about(elbow, "x", -bend) @ poses[upper]
                if f"hand_{side}" in poses:
                    poses[f"hand_{side}"] = poses[lower]
        return poses


def _program(rig, clip, floor):
    def place(p):
        return f"({p[2]:.5f},{p[0]:.5f},{p[1] - floor:.5f})"

    lines = ['body = load("body.glb")', 'rig = skeleton("rig")']
    for name, (parent, head, tail, tag) in rig.bones.items():
        parent = f'parent="{parent}", ' if parent else ""
        lines.append(f'  | bone("{name}", {parent}head={place(head)}, tail={place(tail)}, tag="{tag}")')
    lines.append('  | bind_skin(mesh="body", res=64, mode="lbs")')
    loop = str(clip["loop"]).lower()
    lines.append(f'clip = rig | animate(name="{clip["name"]}", duration={clip["duration"]}, fps={FPS}, loop={loop})')
    lines.append(f"  | {clip['motion']}")
    return "\n".join(lines) + "\n"


def _run(rig, clip, folder, number, floor):
    from ..tools import binary

    script, out = folder / f"{number}.bd", folder / f"{number}.glb"
    script.write_text(_program(rig, clip, floor), encoding="utf-8")
    command = [binary("bonedry").resolve(), "eval", script.name, "--out", out.name]
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    if done.returncode or not out.is_file():
        raise ValueError(f"BoneDry could not make the clip {clip['name']}:\n{(done.stderr or done.stdout)[-1500:]}")
    return Glb.read(out)


def _matrices(moves, turns):
    from scipy.spatial.transform import Rotation

    result = np.tile(np.eye(4), (len(moves), 1, 1))
    result[:, :3, :3] = Rotation.from_quat(turns).as_matrix()
    result[:, :3, 3] = moves
    return result


def _motion(glb, bones, floor):
    """Times, and for each bone the matrix per frame that moves the resting model."""
    skin, animation = glb.doc["skins"][0], glb.doc["animations"][0]
    rest = glb.array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    joints = {glb.doc["nodes"][node]["name"]: (node, i) for i, node in enumerate(skin["joints"])}
    tracks = {}
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        times = glb.array(sampler["input"]).ravel()
        tracks[channel["target"]["node"], channel["target"]["path"]] = glb.array(sampler["output"])
    if len({len(track) for track in tracks.values()} | {len(times)}) != 1:
        raise ValueError("BoneDry's clip has tracks of different lengths")
    to_model = shift([0, floor, 0]) @ TO_MODEL
    back = np.linalg.inv(to_model)
    return times, {
        name: to_model @ _matrices(tracks[node, "translation"], tracks[node, "rotation"]) @ rest[i] @ back
        for name, (node, i) in joints.items()
        if name in bones
    }


def _from_pose(rig, moves, poses):
    """Repeat the motion of each bone relative to its parent, starting from another pose."""
    chain, result = {}, {}
    for name, (parent, head, _, _) in rig.bones.items():
        local = moves[name] if parent is None else np.linalg.inv(moves[parent]) @ moves[name]
        start = (poses[name] @ [*head, 1])[:3]
        step = np.tile(np.eye(4), (len(local), 1, 1))
        step[:, :3, :3] = local[:, :3, :3]
        step[:, :3, 3] = start + (local @ [*head, 1])[:, :3] - head - local[:, :3, :3] @ start
        chain[name] = step if parent is None else chain[parent] @ step
        result[name] = chain[name] @ poses[name]
    return result


def _weights(rig, glb, points):
    mesh = next(p for m in glb.doc["meshes"] for p in m["primitives"] if "JOINTS_0" in p["attributes"])
    at = mesh["attributes"]
    bound = glb.array(at["POSITION"]) @ TO_MODEL[:3, :3].T
    if bound.shape != points.shape or np.abs(bound - points + [0, points[:, 1].min(), 0]).max() > 1e-4:
        raise ValueError("BoneDry changed the vertices, so its skin does not fit the painted model")
    skin, order = glb.doc["skins"][0], list(rig.bones)
    column = np.array([order.index(glb.doc["nodes"][node]["name"]) for node in skin["joints"]])
    share = glb.array(at["WEIGHTS_0"]).astype(float)
    full = np.zeros((len(points), len(order)))
    np.add.at(full, (np.arange(len(points))[:, None], column[glb.array(at["JOINTS_0"])]), share)
    if rig.body.any():
        arms = [i for i, name in enumerate(order) if name[:-2] in ("upper_arm", "forearm", "hand")]
        moved = full[:, arms] * rig.body[:, None]
        full[:, arms] -= moved
        full[:, order.index("chest")] += moved.sum(1)
    for region, bone in rig.held:
        full *= 1 - region[:, None]
        full[:, order.index(bone)] += region
    # The copies of a vertex along a texture seam must move together.
    _, same = np.unique(points, axis=0, return_inverse=True)
    same = same.ravel()
    total = np.column_stack([np.bincount(same, weights=column) for column in full.T])
    full = total[same]
    joints = np.argsort(-full, axis=1, kind="stable")[:, :4]
    share = np.take_along_axis(full, joints, 1)
    share /= share.sum(1, keepdims=True)
    return np.where(share > 0, joints, 0).astype(np.uint16), share.astype(np.float32)


def animate(rig, source, path, workspace):
    """Write `source`, a painted GLB, with the skeleton and clips of `rig` to `path`."""
    from scipy.spatial.transform import Rotation

    if not rig.bones or not rig.clips:
        raise ValueError("The rig needs bones and at least one clip")
    out = Glb.read(source)
    primitive = out.doc["meshes"][0]["primitives"][0]
    points = out.array(primitive["attributes"]["POSITION"])
    faces, floor = out.array(primitive["indices"]), float(points[:, 1].min())
    with tempfile.TemporaryDirectory(dir=workspace, prefix=".bonedry-") as folder:
        folder = Path(folder)
        plain = Glb()
        moved = (points - [0, floor, 0]) @ TO_MODEL[:3, :3]
        at = dict(POSITION=plain.add(moved, "VEC3", limits=True))
        plain.doc |= dict(
            scenes=[dict(nodes=[0])],
            nodes=[dict(mesh=0, name="body")],
            meshes=[dict(name="body", primitives=[dict(attributes=at, indices=plain.add(faces, "SCALAR", 5125))])],
        )
        plain.write(folder / "body.glb")
        results = [_run(rig, clip, folder, i, floor) for i, clip in enumerate(rig.clips)]
    joints, share = _weights(rig, results[0], points)
    primitive["attributes"]["JOINTS_0"] = out.add(joints, "VEC4", 5123)
    primitive["attributes"]["WEIGHTS_0"] = out.add(share, "VEC4")
    # Node 0 stays the mesh. The root puts the feet on the ground.
    order = list(rig.bones)
    node = {name: i + 2 for i, name in enumerate(order)}
    out.doc["nodes"] = [dict(name="body", mesh=0, skin=0), dict(name="root", translation=[0, -floor, 0], children=[])]
    for name, (parent, head, _, _) in rig.bones.items():
        base = rig.bones[parent][1] if parent else np.zeros(3)
        out.doc["nodes"].append(dict(name=name, translation=(head - base).tolist()))
        out.doc["nodes"][node[parent] if parent else 1].setdefault("children", []).append(node[name])
    out.doc["scenes"] = [dict(nodes=[0, 1])]
    # glTF stores matrices by column.
    rest = np.stack([shift(-bone[1]).T for bone in rig.bones.values()])
    out.doc["skins"] = [
        dict(joints=[node[n] for n in order], skeleton=1, inverseBindMatrices=out.add(rest.reshape(-1, 16), "MAT4"))
    ]
    out.doc["animations"] = []
    for clip, glb in zip(rig.clips, results):
        times, moves = _motion(glb, rig.bones, floor)
        moves = _from_pose(rig, moves, rig.pose(clip["arms"]))
        time = out.add(times[:, None], "SCALAR", limits=True)
        animation = dict(name=clip["name"], samplers=[], channels=[])

        def track(name, kind, values, shape):
            animation["channels"].append(
                dict(sampler=len(animation["samplers"]), target=dict(node=node[name], path=kind))
            )
            animation["samplers"].append(dict(input=time, output=out.add(values, shape), interpolation="LINEAR"))

        world = {name: moves[name] @ shift(bone[1]) for name, bone in rig.bones.items()}
        for name, (parent, head, _, _) in rig.bones.items():
            local = np.linalg.inv(world[parent]) @ world[name] if parent else world[name]
            turns = Rotation.from_matrix(local[:, :3, :3]).as_quat()
            # Opposite quaternions are the same turn, but blending between them spins the bone.
            flips = np.cumprod(np.r_[1, np.where((turns[1:] * turns[:-1]).sum(1) < 0, -1, 1)])
            track(name, "rotation", turns * flips[:, None], "VEC4")
            place = local[:, :3, 3]
            if np.abs(place - (head - (rig.bones[parent][1] if parent else 0))).max() > 1e-4:
                track(name, "translation", place, "VEC3")
        out.doc["animations"].append(animation)
    out.write(path)


def posed(glb, clip, moment):
    """The vertices of an animated GLB at `moment`, 0-1, of a clip. The feet rest at y=0."""
    doc = glb.doc
    names = [a["name"] for a in doc["animations"]]
    if clip not in names:
        raise ValueError(f"No clip named {clip}. There are: {', '.join(names)}")
    animation, skin = doc["animations"][names.index(clip)], doc["skins"][0]
    places = [dict(translation=n.get("translation", [0, 0, 0]), rotation=[0, 0, 0, 1]) for n in doc["nodes"]]
    for channel in animation["channels"]:
        values = glb.array(animation["samplers"][channel["sampler"]]["output"])
        places[channel["target"]["node"]][channel["target"]["path"]] = values[round(moment * (len(values) - 1))]
    world = {}

    def visit(i, above):
        world[i] = above @ _matrices([places[i]["translation"]], [places[i]["rotation"]])[0]
        for child in doc["nodes"][i].get("children", ()):
            visit(child, world[i])

    visit(skin["skeleton"], np.eye(4))
    rest = glb.array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    bones = np.stack([world[i] for i in skin["joints"]]) @ rest
    at = doc["meshes"][0]["primitives"][0]["attributes"]
    points, joints, share = (glb.array(at[key]) for key in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
    mixed = np.einsum("ij,ijkl->ikl", share, bones[joints])
    return np.einsum("ijk,ik->ij", mixed[:, :3, :3], points) + mixed[:, :3, 3]
