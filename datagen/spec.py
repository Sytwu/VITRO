"""Datagen spec `vitro-datagen/1`: load and validate a spec, derive the scene numbers and the camera poses.

Pure Python: `generate.py` and the tests import it as `datagen.spec`, Blender's Python as `spec`. Every constant
reproduces the engine that rendered the paper's synthetic scenes, so the 32 paper specs give the same cameras,
splits, container sizes and medium colours.
"""

import json
import math
import random
import struct
from dataclasses import dataclass
from pathlib import Path

FORMAT = "vitro-datagen/1"
HERE = Path(__file__).resolve().parent
CATALOGUE = json.loads((HERE / "assets.json").read_text())
PRESETS = json.loads((HERE / "media.json").read_text())

GEOMETRY = {"cube": {"size"}, "cylinder": {"radius", "height"}, "sphere": {"radius"}, "blob": {"bounds"}}
GLASS_IOR = 1.5
CURVED_SEGMENTS = 512  # cylinder sides and uv-sphere segments (rings = half)
BLOB_SUBDIVISIONS = 8  # icosphere subdivisions of the blob
BLOB_NOISE = ((2.2, 0.16), (1.1, 0.07))  # (Clouds noise_scale, strength as a fraction of the unit radius) per layer
COS_SEED = 0  # camera-on-sphere sampling seed
SPLIT_SEED, SPLIT_RATIO = 42, (8, 1, 1)  # train:val:test over the frames
VIDEO_FRAMES = 400  # 720 degree spiral, two turns, cameras only

TOP_KEYS = {"format", "name", "object", "object_fit", "medium", "glass", "environment", "camera_radius", "frames"}
MEDIUM_KEYS = {"shape", "preset", "ior", "absorption_distance"} | set().union(*GEOMETRY.values())
GLASS_KEYS = {"ior", "wall_ratio"}
OBJECT_SUFFIXES = (".glb", ".gltf", ".obj")


@dataclass(frozen=True)
class Spec:
    name: str
    object: str  # asset id or a mesh path relative to the spec
    medium: dict
    environment: str | list[float]  # HDRI asset id, an .exr path relative to the spec, or linear RGB
    camera_radius: float
    glass: dict | None = None  # absent: the medium surface is the container (no glass shell)
    object_fit: float = 0.9  # object's longest axis / the medium's inner extent
    frames: int = 200
    root: Path = Path(".")  # the spec's directory


def load(path) -> Spec:
    """Read and validate a spec file. Errors name the offending key."""
    path = Path(path)
    data = json.loads(path.read_text())

    def check(ok, message):
        if not ok:
            raise ValueError(f"{path}: {message}")

    check(data.get("format") == FORMAT, f'"format" must be "{FORMAT}"')
    check(not set(data) - TOP_KEYS, f"unknown keys {sorted(set(data) - TOP_KEYS)}")
    for key in ("name", "object", "medium", "environment", "camera_radius"):
        check(key in data, f'missing "{key}"')
    obj = data["object"]
    check(obj in CATALOGUE["objects"] or obj.endswith(OBJECT_SUFFIXES), f"object {obj!r}: not an asset id or mesh file")
    env = data["environment"]
    if isinstance(env, str):
        check(env in CATALOGUE["hdris"] or env.endswith(".exr"), f"environment {env!r}: not an HDRI id or .exr file")
    else:
        check(len(env) == 3 and min(env) >= 0, "environment colour must be 3 linear values >= 0")

    medium = data["medium"]
    check(not set(medium) - MEDIUM_KEYS, f"unknown medium keys {sorted(set(medium) - MEDIUM_KEYS)}")
    shape = medium.get("shape")
    check(shape in GEOMETRY, f"medium.shape must be one of {sorted(GEOMETRY)}")
    check(medium.get("preset") in PRESETS, f"medium.preset must be one of {sorted(PRESETS)}")
    sizes = set(medium) & set().union(*GEOMETRY.values())
    check(sizes == GEOMETRY[shape], f"a {shape} medium takes exactly {sorted(GEOMETRY[shape])}")
    for key in sizes:
        vector = key in ("size", "bounds")
        values = medium[key] if vector else [medium[key]]
        check(
            isinstance(values, list) and len(values) == (3 if vector else 1) and min(values) > 0,
            f"medium.{key} must be {'3 positive numbers' if vector else 'a positive number'} (metres)",
        )

    glass = data.get("glass")
    if glass is not None:
        check(shape != "blob", "a blob is a solid lump: it takes no glass")
        check(not set(glass) - GLASS_KEYS, f"unknown glass keys {sorted(set(glass) - GLASS_KEYS)}")
        check(glass.get("wall_ratio", 0) > 0, "glass.wall_ratio must be > 0")
    check(0 < data.get("object_fit", 0.9) <= 1, "object_fit must be in (0, 1]")
    check(data.get("frames", 200) >= 10, "frames must be >= 10")
    spec = Spec(root=path.parent, **{k: v for k, v in data.items() if k != "format"})
    derive(spec)  # a wall that eats the medium is a spec error
    return spec


def derive(spec: Spec) -> dict:
    """Container and medium sizes, IORs, medium material numbers and the object fit (metres)."""
    medium = spec.medium
    shape = medium["shape"]
    preset = PRESETS[medium["preset"]]
    medium_ior = medium.get("ior", preset["ior"])
    outer = {
        "cube": lambda: list(medium["size"]),
        "cylinder": lambda: [medium["radius"], medium["height"]],
        "sphere": lambda: [medium["radius"]],
        "blob": lambda: list(medium["bounds"]),
    }[shape]()
    inner, glass_ior, render_ior = outer, None, medium_ior
    if spec.glass:
        # One wall thickness on every face: a fraction of the shortest box edge or of the diameter.
        wall = spec.glass["wall_ratio"] * (min(outer) if shape == "cube" else 2.0 * outer[0])
        if shape == "cube":
            inner = [s - 2.0 * wall for s in outer]
        else:  # radius loses one wall, height two
            inner = [outer[0] - wall] + [h - 2.0 * wall for h in outer[1:]]
        if min(inner) <= 0:
            raise ValueError(f"{spec.name}: glass.wall_ratio leaves no room for the medium")
        glass_ior = spec.glass.get("ior", GLASS_IOR)
        # Cycles does not nest dielectrics: the medium surface, which always sees glass outside, gets the relative IOR.
        render_ior = medium_ior / glass_ior
    fit = spec.object_fit
    if shape == "blob":
        fit *= 1.0 - sum(strength for _, strength in BLOB_NOISE)  # stay clear of the deepest noise dent
    distance = medium.get("absorption_distance", preset.get("absorption_distance"))
    return {
        "shape": shape,
        "outer": outer,
        "inner": inner,
        "glass_ior": glass_ior,
        "medium_ior": medium_ior,
        "render_ior": render_ior,
        "object_fit": fit,
        "material": medium_material(preset, render_ior, distance, jitter_seed=spec.name),
    }


def medium_material(preset: dict, ior: float, absorption_distance, jitter_seed: str) -> dict:
    """Principled surface + volume numbers of a medium preset, with the per-scene colour jitter.

    Tinted media colour the surface transmission and keep only their scattering, absorbing media get a Beer-Lambert
    volume. The jitter (concentration, warmth, scattering) is drawn from the preset's `variation` amplitudes.
    """
    variation = preset.get("variation", {})
    rng = random.Random(jitter_seed)
    conc = 1.0 + rng.uniform(-1.0, 1.0) * variation.get("conc_jitter", 0.0)
    warm = rng.uniform(-1.0, 1.0) * variation.get("warm_jitter", 0.0)
    scat = 1.0 + rng.uniform(-1.0, 1.0) * variation.get("scatter_jitter", 0.0)
    warmth = (1.0 + warm, 1.0, 1.0 - warm)  # tilt toward red
    base, absorption = [1.0, 1.0, 1.0], None
    if "tint_srgb" in preset:
        tint = [srgb_to_linear(int(preset["tint_srgb"][i : i + 2], 16) / 255.0) for i in (1, 3, 5)]
        base = [max(0.0, min(1.0, (1.0 - conc * (1.0 - c)) * w)) for c, w in zip(tint, warmth)]
    elif any(preset.get("absorption_rgb", ())):
        absorption = {
            "color": [min(1.0, math.exp(-a) * w) for a, w in zip(preset["absorption_rgb"], warmth)],
            "density": conc / absorption_distance,
        }
    return {
        "base_color": base,
        "roughness": preset.get("roughness", 0.0),
        "ior": ior,
        "absorption": absorption,
        "scatter_density": scat * preset.get("scattering", 0.0),
    }


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def float32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def cos_position(frame: int, radius: float) -> list[float]:
    """Camera centre of camera-on-sphere frame `frame` (BlenderNeRF's hash-seeded uniform sampling of the sphere)."""
    rng = random.Random((2654435761 * (COS_SEED + 1)) ^ (805459861 * (frame + 1)))
    theta = rng.random() * 2 * math.pi
    phi = math.acos(1 - 2 * rng.random())
    unit = (math.cos(theta) * math.sin(phi), math.sin(theta) * math.sin(phi), math.cos(phi))
    return [float32(radius) * u for u in unit]  # Blender stored the radius as float32


def look_at_origin(eye) -> list[list[float]]:
    """Camera-to-world (OpenGL axes) of a camera at `eye` aimed at the origin with world up +z.

    This is what the Track To constraint of the rig that rendered the released scenes did (camera -Z to the
    origin, camera +Y up).
    """
    norm = math.sqrt(sum(e * e for e in eye))
    z = [e / norm for e in eye]
    x = [-z[1], z[0], 0.0]  # (0, 0, 1) x z
    xn = math.hypot(x[0], x[1])
    x = [x[0] / xn, x[1] / xn, 0.0]
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    return [[x[i], y[i], z[i], eye[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def split(frames: list[int]) -> dict[int, str]:
    """Fixed shuffle split of the frames into train/val/test."""
    order = list(frames)
    random.Random(SPLIT_SEED).shuffle(order)
    n_train = int(len(order) * SPLIT_RATIO[0] / sum(SPLIT_RATIO))
    n_val = int(len(order) * SPLIT_RATIO[1] / sum(SPLIT_RATIO))
    return {f: "train" if i < n_train else "val" if i < n_train + n_val else "test" for i, f in enumerate(order)}


def poses(spec: Spec) -> dict[str, list[tuple[str, list]]]:
    """(frame name, c2w) per split: train/val/test from frames 1..N, plus the `video` spiral."""
    frames = list(range(1, spec.frames + 1))
    assignment = split(frames)
    out = {name: [] for name in ("train", "val", "test")}
    for f in frames:
        out[assignment[f]].append((f"{f:04d}", look_at_origin(cos_position(f, spec.camera_radius))))
    r = float32(spec.camera_radius)
    out["video"] = []
    for i in range(VIDEO_FRAMES):  # two turns, height swinging +-0.8 r, over the 400 frames
        a, b = 4 * math.pi * i / (VIDEO_FRAMES - 1), 2 * math.pi * i / (VIDEO_FRAMES - 1)
        eye = [r * math.cos(a), r * math.sin(a), 0.8 * r * math.cos(b)]
        out["video"].append((f"video_{i:04d}", look_at_origin(eye)))
    return out


def asset_file(ref: str, kind: str, assets_dir, root) -> Path:
    """File of an object (`kind` "objects") or HDRI ("hdris"): asset id under `assets_dir`, else spec-relative."""
    entry = CATALOGUE[kind].get(ref)
    return Path(assets_dir) / entry["file"] if entry else Path(root) / ref
