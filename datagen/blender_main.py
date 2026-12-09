"""Build one synthetic scene in Blender and write it as a `vitro-scene/1` directory.

Run by datagen/generate.py, one scene per Blender process:

    blender -b --factory-startup --python-exit-code 1 -P datagen/blender_main.py -- \
        --spec SPEC --assets DIR --out DIR --samples N --res R --device gpu|cpu [--poses-only]

Nothing comes from a .blend file: RIG holds every setting of the rig that rendered the paper's synthetic scenes.
The scene is Blender's world (z up, metres) with the container, the medium and the object centred on the origin,
lit only by the environment. Cameras sit on a sphere around the origin (spec.poses).
"""

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
from itertools import product
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.geometry import convex_hull_2d

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender's Python does not see the repo: spec.py is here
import spec as datagen  # noqa: E402

RIG = {
    "camera": {
        "lens": 50.0,  # mm
        "sensor_width": 36.0,  # mm. With fit AUTO it spans the larger image side (fx = 50 / 36 * width)
        "sensor_fit": "AUTO",
        "clip_start": 0.1,  # m
        "clip_end": 1000.0,  # m
    },
    "cycles": {
        "max_bounces": 64,
        "transmission_bounces": 64,
        "transparent_max_bounces": 64,
        "diffuse_bounces": 24,
        "glossy_bounces": 24,
        "volume_bounces": 24,
        "min_light_bounces": 32,  # no Russian roulette before bounce 32
        "min_transparent_bounces": 32,
        "caustics_reflective": True,
        "caustics_refractive": True,
        "blur_glossy": 1.0,
        "sample_clamp_direct": 0.0,  # no clamping (Blender's default clamps indirect light at 10)
        "sample_clamp_indirect": 0.0,
        "use_adaptive_sampling": False,  # every pixel gets all samples
        "sampling_pattern": "AUTOMATIC",
        "seed": 0,  # one noise seed for every frame
        "use_animated_seed": False,
        "use_light_tree": True,
        "light_sampling_threshold": 0.01,
        "pixel_filter_type": "BLACKMAN_HARRIS",
        "filter_width": 1.5,  # px
        "film_exposure": 1.0,
        "use_denoising": True,
        "denoiser": "OPENIMAGEDENOISE",
        "denoising_input_passes": "RGB_ALBEDO_NORMAL",
        "denoising_prefilter": "ACCURATE",
        "denoising_quality": "HIGH",
        "denoising_use_gpu": True,
        "tile_size": 8192,
        "debug_use_spatial_splits": True,  # BVH build only
    },
    "render": {
        "resolution_percentage": 100,
        "pixel_aspect_x": 1.0,
        "pixel_aspect_y": 1.0,
        "film_transparent": False,  # the environment is the background
        "dither_intensity": 1.0,
        "use_persistent_data": True,  # keep the BVH between frames (speed only)
    },
    "image": {"file_format": "PNG", "color_depth": "8", "compression": 15},
    # The rig that rendered the released scenes said AgX, but its file output overrode it with Standard: the
    # images are plain sRGB.
    "view": {"view_transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0, "use_curve_mapping": False},
    "display_device": "sRGB",
    "world_strength": 1.0,  # Background node fed by the HDRI's Environment Texture (no mapping: Blender's z-up layout)
    "hdri": {"interpolation": "Linear", "projection": "EQUIRECTANGULAR", "colorspace": "Linear Rec.709"},
    "scatter_color": (0.8, 0.8, 0.8, 1.0),  # Volume Scatter colour of every medium
    "scan_roughness": 0.6,  # Principled BSDF that replaces an unlit scan material
    "scale_cube": (64, 0.5),  # a mesh part with <= 64 vertices and bbox ratio >= 0.5 is a scan's colour scale cube
    "matte_samples": 16,  # flat-emitter container silhouette: only edge anti-aliasing needs samples
    "coverage_floor": 0.067,  # minimum mean fraction of the frame the medium covers over ~24 probe views
}
CUBE_FACES = ((0, 1, 3, 2), (2, 3, 7, 6), (6, 7, 5, 4), (4, 5, 1, 0), (2, 6, 4, 0), (7, 3, 1, 5))  # rig cube topology


def configure(scene, samples: int, res: int, device: str) -> None:
    scene.render.engine = "CYCLES"
    for key, value in RIG["cycles"].items():
        setattr(scene.cycles, key, value)
    for key, value in RIG["render"].items():
        setattr(scene.render, key, value)
    for key, value in RIG["image"].items():
        setattr(scene.render.image_settings, key, value)
    for key, value in RIG["view"].items():
        setattr(scene.view_settings, key, value)
    scene.display_settings.display_device = RIG["display_device"]
    scene.cycles.samples = samples
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.cycles.device = "CPU"
    if device == "cpu":
        scene.cycles.denoising_use_gpu = False  # leave the GPU alone
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        prefs.compute_device_type = backend
        prefs.refresh_devices()
        gpus = [d.name for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            print(f"[device] {backend}: {gpus}")
            return
    print("[device] no OptiX or CUDA GPU: rendering on the CPU")


def build_world(scene, environment, hdri: Path | None) -> None:
    """Constant linear colour, or the HDRI as an equirectangular environment."""
    world = bpy.data.worlds.new("environment")
    scene.world = world
    nodes = world.node_tree.nodes
    background = nodes["Background"]
    background.inputs["Strength"].default_value = RIG["world_strength"]
    if hdri is None:
        background.inputs["Color"].default_value = (*environment, 1.0)
        return
    texture = nodes.new("ShaderNodeTexEnvironment")
    texture.image = bpy.data.images.load(str(hdri))
    texture.image.colorspace_settings.name = RIG["hdri"]["colorspace"]
    texture.interpolation = RIG["hdri"]["interpolation"]
    texture.projection = RIG["hdri"]["projection"]
    world.node_tree.links.new(texture.outputs["Color"], background.inputs["Color"])


def clear_material(name: str, ior: float, roughness=0.0, base=(1.0, 1.0, 1.0)):
    """A Principled BSDF with full transmission (glass and every medium). Other inputs keep Blender's defaults."""
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return material


def medium_material(numbers: dict):
    """Surface + participating volume from spec.medium_material numbers."""
    material = clear_material("medium", numbers["ior"], numbers["roughness"], numbers["base_color"])
    tree = material.node_tree
    volumes = []
    if numbers["absorption"]:
        node = tree.nodes.new("ShaderNodeVolumeAbsorption")
        node.inputs["Color"].default_value = (*numbers["absorption"]["color"], 1.0)
        node.inputs["Density"].default_value = numbers["absorption"]["density"]
        volumes.append(node.outputs["Volume"])
    if numbers["scatter_density"] > 0:
        node = tree.nodes.new("ShaderNodeVolumeScatter")
        node.inputs["Color"].default_value = RIG["scatter_color"]
        node.inputs["Density"].default_value = numbers["scatter_density"]
        node.inputs["Anisotropy"].default_value = 0.0
        volumes.append(node.outputs["Volume"])
    if len(volumes) == 2:
        add = tree.nodes.new("ShaderNodeAddShader")
        tree.links.new(volumes[0], add.inputs[0])
        tree.links.new(volumes[1], add.inputs[1])
        volumes = [add.outputs["Shader"]]
    if volumes:
        tree.links.new(volumes[0], tree.nodes["Material Output"].inputs["Volume"])
    return material


def blob(bm, bounds) -> None:
    """Amber lump: a unit icosphere displaced along its normals by Clouds noise layers, squashed to `bounds`."""
    bmesh.ops.create_icosphere(bm, subdivisions=datagen.BLOB_SUBDIVISIONS, radius=1.0)
    bm.normal_update()
    layers = []
    for i, (scale, strength) in enumerate(datagen.BLOB_NOISE):
        texture = bpy.data.textures.new(f"blob_clouds{i}", type="CLOUDS")
        texture.noise_scale = scale
        layers.append((texture, strength))
    for v in bm.verts:
        v.co += v.normal * sum(strength * (texture.evaluate(v.co)[3] - 0.5) * 2.0 for texture, strength in layers)
    for v in bm.verts:
        v.co.x *= bounds[0] / 2.0
        v.co.y *= bounds[1] / 2.0
        v.co.z *= bounds[2] / 2.0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for texture, _ in layers:
        bpy.data.textures.remove(texture)


def solid(name: str, shape: str, dims: list[float]):
    """Closed mesh object at the origin: box (dims = size), cylinder (radius, height, axis z), sphere or blob."""
    bm = bmesh.new()
    if shape == "cube":
        verts = [bm.verts.new([c * s / 2.0 for c, s in zip(corner, dims)]) for corner in product((-1.0, 1.0), repeat=3)]
        for face in CUBE_FACES:
            bm.faces.new([verts[i] for i in face])
    elif shape == "cylinder":
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=datagen.CURVED_SEGMENTS,
            radius1=dims[0],
            radius2=dims[0],
            depth=dims[1],
        )
    elif shape == "sphere":
        bmesh.ops.create_uvsphere(
            bm, u_segments=datagen.CURVED_SEGMENTS, v_segments=datagen.CURVED_SEGMENTS // 2, radius=dims[0]
        )
    else:
        blob(bm, dims)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if shape == "sphere":  # the tracer treats a sphere container as analytic
        mesh.shade_smooth()
    else:
        mesh.shade_flat()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def is_scale_cube(obj) -> bool:
    max_verts, min_ratio = RIG["scale_cube"]
    dims = sorted(obj.dimensions)
    return len(obj.data.vertices) <= max_verts and dims[2] > 0.0 and dims[0] / dims[2] >= min_ratio


def unlit_to_principled(obj) -> None:
    """Scan materials that are unlit (emission) vanish behind refraction: make them a lit Principled BSDF."""
    for slot in obj.material_slots:
        material = slot.material
        tree = material.node_tree if material else None
        output = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None) if tree else None
        if not output or not output.inputs["Surface"].is_linked:
            continue
        surface = output.inputs["Surface"].links[0].from_node
        if surface.type == "BSDF_PRINCIPLED":
            continue
        image = next((n for n in tree.nodes if n.type == "TEX_IMAGE" and n.image), None)
        bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = RIG["scan_roughness"]
        if image:
            tree.links.new(image.outputs["Color"], bsdf.inputs["Base Color"])
        elif surface.inputs and surface.inputs[0].type == "RGBA":
            bsdf.inputs["Base Color"].default_value = surface.inputs[0].default_value[:]
        tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])


def import_object(path: Path):
    """Import a .glb/.gltf/.obj as one mesh: parts joined, transforms baked, scale cube dropped, longest axis on z."""
    if not path.is_file():
        raise SystemExit(f"object mesh not found: {path}")
    before = set(bpy.data.objects)
    if path.suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    imported = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in imported if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"{path}: no mesh in the file")
    for o in meshes:  # keep each part's world pose (the glTF y-up fix rides on a parent) without the parent
        world = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = world
    for o in imported:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()
    if len(meshes) > 1:
        for o in [m for m in meshes if is_scale_cube(m)]:
            print(f"[object] dropped scale cube {o.name!r} ({len(o.data.vertices)} vertices)")
            meshes.remove(o)
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    unlit_to_principled(obj)
    bpy.context.view_layer.update()
    obj.rotation_mode = "XYZ"
    longest = max(range(3), key=lambda i: obj.dimensions[i])
    if longest < 2:  # stand the longest bbox axis upright
        obj.rotation_euler = Euler((0.0, math.radians(90.0), 0.0) if longest == 0 else (math.radians(90.0), 0.0, 0.0))
        bpy.ops.object.transform_apply(rotation=True)
    bpy.context.view_layer.update()
    return obj


def place_object(obj, medium, shape: str, fit: float) -> None:
    """Uniform scale so the object's bbox fits the medium (a curved medium bounds the bbox diagonal), centred."""
    box, dims = medium.dimensions, obj.dimensions
    if shape == "sphere":
        diagonal = math.hypot(*(dims[i] / box[i] for i in range(3)))
        scale = fit / diagonal
    elif shape == "cylinder":
        scale = fit * min(1.0 / math.hypot(dims[0] / box[0], dims[1] / box[1]), box[2] / dims[2])
    else:
        scale = fit * min(box[i] / dims[i] for i in range(3))
    obj.scale = (scale,) * 3
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    obj.location -= sum(corners, Vector()) / 8.0
    bpy.context.view_layer.update()
    obj.data.shade_flat()
    print(
        f"[object] {tuple(round(x, 3) for x in obj.dimensions)} m in a {shape} medium "
        f"{tuple(round(x, 3) for x in box)} m"
    )


def world_vertices(obj) -> np.ndarray:
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def check_inside(obj, medium, shape: str) -> None:
    """Every object vertex must lie inside the medium (exact for the primitives, bbox for a blob)."""
    med = world_vertices(medium)
    centre, half = (med.max(0) + med.min(0)) / 2, (med.max(0) - med.min(0)) / 2
    p = (world_vertices(obj) - centre) / half
    if shape == "sphere":
        over = np.linalg.norm(p, axis=1)
    elif shape == "cylinder":
        over = np.maximum(np.hypot(p[:, 0], p[:, 1]), np.abs(p[:, 2]))
    else:
        over = np.abs(p).max(1)
    if over.max() - 1.0 > 1e-4:
        raise SystemExit(f"the object sticks out of the medium by {100 * (over.max() - 1):.1f}%: lower object_fit")
    print("[check] object inside the medium")


def hull_area(points) -> float:
    """Area of the convex hull of 2D points (shoelace over Blender's hull)."""
    hull = [points[i] for i in convex_hull_2d(points)]
    return 0.5 * abs(sum(hull[i][0] * hull[i - 1][1] - hull[i][1] * hull[i - 1][0] for i in range(len(hull))))


def check_coverage(medium, spec, res: int) -> None:
    """The medium's silhouette must fill enough of the frame, so the refracting body is not a speck."""
    verts = world_vertices(medium)
    verts = verts[:: max(1, len(verts) // 2000)]
    fl = RIG["camera"]["lens"] / RIG["camera"]["sensor_width"] * res
    covers = []
    for frame in range(1, spec.frames + 1, max(1, spec.frames // 24)):
        c2w = np.array(datagen.look_at_origin(datagen.cos_position(frame, spec.camera_radius)))
        cam = (verts - c2w[:3, 3]) @ c2w[:3, :3]
        cam = cam[-cam[:, 2] > 1e-6]
        uv = zip(fl * cam[:, 0] / -cam[:, 2] + res / 2, -fl * cam[:, 1] / -cam[:, 2] + res / 2)
        covers.append(min(hull_area([tuple(map(float, p)) for p in uv]) / res**2, 1.0))
    mean, floor = sum(covers) / len(covers), RIG["coverage_floor"]
    print(f"[coverage] medium silhouette / frame: mean {mean:.3f}, min {min(covers):.3f}, max {max(covers):.3f}")
    if max(covers) > 0.6:
        print("[coverage] warning: the container may leave the frame: raise camera_radius")
    if mean < floor:
        raise SystemExit(
            f"medium coverage {mean:.3f} < {floor}: the medium is a speck in the frame, lower camera_radius "
            f"to about {spec.camera_radius * (mean / floor) ** 0.5:.2f}"
        )


def export_ply(obj, path: Path, **options) -> None:
    for o in bpy.context.scene.objects:
        o.select_set(o is obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.ply_export(
        filepath=str(path),
        export_selected_objects=True,
        apply_modifiers=True,
        forward_axis="Y",
        up_axis="Z",
        ascii_format=False,
        **options,
    )  # Blender world axes


def export_container(obj, path: Path) -> None:
    """Outer surface as a welded, triangulated, watertight PLY (no UVs, which would split vertices)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new("container_export")
    bm.to_mesh(mesh)
    bm.free()
    tmp = bpy.data.objects.new("container_export", mesh)
    bpy.context.scene.collection.objects.link(tmp)
    export_ply(tmp, path, export_uv=False)
    bpy.data.objects.remove(tmp, do_unlink=True)


@contextlib.contextmanager
def quiet():
    """Silence Cycles' per-sample progress on the C-level stdout."""
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(null)
        os.close(saved)


def render(scene, camera, frames, folder: Path, label: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, (name, c2w) in enumerate(frames, 1):
        camera.matrix_world = Matrix(c2w)
        scene.render.filepath = str(folder / name)
        with quiet():
            bpy.ops.render.render(write_still=True)
        print(f"[{label}] {i}/{len(frames)}", flush=True)


def matte_material():
    material = bpy.data.materials.new("matte")
    tree = material.node_tree
    tree.nodes.clear()
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    emission.inputs["Strength"].default_value = 1.0
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def main() -> None:
    parser = argparse.ArgumentParser(prog="blender_main.py", description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--res", type=int, default=800)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--poses-only", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    spec = datagen.load(args.spec)
    derived = datagen.derive(spec)
    args.out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure(scene, args.samples, args.res, "cpu" if args.poses_only else args.device)
    constant = not isinstance(spec.environment, str)
    hdri = None if constant else datagen.asset_file(spec.environment, "hdris", args.assets, spec.root)
    build_world(scene, spec.environment, hdri)

    shape = derived["shape"]
    glass = None
    if derived["glass_ior"]:
        glass = solid("glass", shape, derived["outer"])
        glass.data.materials.append(clear_material("glass", derived["glass_ior"]))
    medium = solid("medium", shape, derived["inner"])
    medium.data.materials.append(medium_material(derived["material"]))
    container = glass or medium
    bpy.context.view_layer.update()
    obj = import_object(datagen.asset_file(spec.object, "objects", args.assets, spec.root))
    place_object(obj, medium, shape, derived["object_fit"])
    check_inside(obj, medium, shape)
    check_coverage(medium, spec, args.res)

    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    for key, value in RIG["camera"].items():
        setattr(camera.data, key, value)
    scene.collection.objects.link(camera)
    scene.camera = camera
    fl = RIG["camera"]["lens"] / RIG["camera"]["sensor_width"] * args.res
    poses = datagen.poses(spec)
    record = {
        "format": "vitro-scene/1",
        "name": spec.name,
        "camera": {"width": args.res, "height": args.res, "fx": fl, "fy": fl, "cx": args.res / 2, "cy": args.res / 2},
        "splits": {
            split: {"frames": [{"name": name, "c2w": c2w} for name, c2w in frames]} for split, frames in poses.items()
        },
        "container_shape": "sphere" if shape == "sphere" else "mesh",
        "ior": derived["medium_ior"],  # the medium's own IOR: glass walls are not modelled by the tracer
    }
    if constant:  # what the Standard view transform writes for that radiance
        record["background_color"] = [min(1.0, datagen.linear_to_srgb(c)) for c in spec.environment]
    (args.out / "scene.json").write_text(json.dumps(record, indent=1) + "\n")
    export_container(container, args.out / "container.ply")
    export_ply(obj, args.out / "object.ply", export_triangulated_mesh=True)
    if args.poses_only:
        return
    if hdri:
        shutil.copyfile(hdri, args.out / "env.exr")

    # The passes only ever take things away, so they run in this order without restoring state.
    scene.render.image_settings.color_mode = "RGB"
    for split in ("train", "val", "test"):
        render(scene, camera, poses[split], args.out / "images", split)
    for o in (glass, medium):  # object alone, transparent film: alpha = object matte
        if o:
            o.hide_render = True
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    render(scene, camera, poses["test"], args.out / "clean", "clean")
    # Container silhouette: a flat white emitter alone, no denoising or dither. Under the Standard view transform a
    # pixel stores sRGB(coverage), as in the released data.
    for o in scene.objects:
        if o.type != "CAMERA":
            o.hide_render = o is not container
    scene.view_layers[0].material_override = matte_material()
    scene.render.image_settings.color_mode = "BW"
    scene.render.dither_intensity = 0.0
    scene.cycles.samples = RIG["matte_samples"]
    scene.cycles.use_denoising = False
    render(scene, camera, poses["test"], args.out / "masks" / "matte", "matte")


if __name__ == "__main__":
    main()
