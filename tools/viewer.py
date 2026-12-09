"""Shows a checkpoint in the browser: the scene ray traced from wherever the camera is, and its geometry.

    python tools/viewer.py <run>/ckpt.pt

then open http://localhost:8080 (--port). The side panel picks what to show:

    render     the scene ray traced in a render mode: full, object (the object's Gaussians alone, unrefracted),
               no_medium, medium_only or no_object
    mesh       object.ply beside the checkpoint. Picking it when there is none makes it (tools/extract_mesh.py)
    hull       the visual hull of the run's prior, or of the scene's training split
    container  the container's mesh
    true mesh  the scene's ground-truth object (synthetic scenes)

The camera can be put on any photo of the scene, which the panel then shows beside the render, or turn by itself
about the point it looks at (auto-rotate). The render is coarse while the camera moves and sharp once it rests.
"""

import argparse
import getpass
import math
import socket
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
import viser
from PIL import Image
from scipy.spatial import cKDTree

from vitro import HelpFormatter
from vitro.cameras import camera_batch, scene_up
from vitro.cleanup import object_gaussians
from vitro.environment import GREY
from vitro.mesh import extract_mesh
from vitro.model import MODES, load_model
from vitro.priors import resolve_hull
from vitro.scene import Camera

MAX_HEIGHT = 1080  # of a render, in pixels
MOVING = 4  # while the camera moves, the render is this many times smaller
SPIN = 20  # degrees a second, of auto-rotate
PHOTO_WIDTH = 480  # of the scene's photo in the side panel
NO_MESH = "mesh (not extracted yet: picking it takes about 10 s and writes object.ply)"


def to_c2w(camera) -> np.ndarray:
    """The 4x4 camera-to-world matrix (OpenGL axes: right, up, back) of a viser camera (right, down, forward)."""
    c2w = np.eye(4)
    c2w[:3, :3] = viser.transforms.SO3(camera.wxyz).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    c2w[:3, 3] = camera.position
    return c2w


@torch.no_grad()
def render(model, mode: str, c2w: np.ndarray, fov: float, height: int, width: int) -> np.ndarray:
    """[H, W, 3] uint8 image of render `mode` from the camera `c2w` of vertical field of view `fov`."""
    focal = 0.5 * height / math.tan(fov / 2)
    out = model(camera_batch(Camera(width, height, focal, focal, width / 2, height / 2), c2w, model.device), mode=mode)
    image = out["pred_features"][0]
    if not MODES[mode].refract:  # these modes see no background
        image = image + (1 - out["pred_opacity"][0]) * GREY
    return (image.clip(0, 1) * 255).round().byte().cpu().numpy()


def put_on_photo(client, pose: np.ndarray, fov: float, up: np.ndarray, centre: np.ndarray) -> None:
    """Move a client's camera to a photo's camera (3x4 `pose`), turning about a point beside the container."""
    forward = -pose[:, 2]
    client.camera.fov = fov
    client.camera.up_direction = up  # first: the browser moves the camera when its up changes
    client.camera.position = pose[:, 3]
    client.camera.look_at = pose[:, 3] + forward * max((centre - pose[:, 3]) @ forward, 1e-3)


def turn(client, up: np.ndarray, angle: float) -> None:
    """Turn a client's camera by `angle` (radians) about `up`, through the point it looks at (Rodrigues)."""
    target = client.camera.look_at
    arm = client.camera.position - target
    arm = arm * math.cos(angle) + np.cross(up, arm) * math.sin(angle) + up * (up @ arm) * (1 - math.cos(angle))
    with client.atomic():
        client.camera.position = target + arm
        client.camera.look_at = target  # setting the position moved it along


def send_render(client, model, mode: str, sent: dict) -> None:
    """Render what the client's camera sees: small while it moves, at full size once it rests.

    sent: by client, (what it was last sent, whether at full size).
    """
    c2w = to_c2w(client.camera)
    state = (mode, c2w.tobytes(), client.camera.fov, client.camera.aspect)
    was, sharp = sent.get(client.client_id, (None, False))
    if state == was and sharp:
        return
    height = min(client.camera.image_height, MAX_HEIGHT) // (1 if state == was else MOVING)
    width = round(height * client.camera.aspect)
    if height < 1 or width < 1:
        return
    image = render(model, mode, c2w, client.camera.fov, height, width)
    client.scene.set_background_image(image, format="png" if state == was else "jpeg")
    sent[client.client_id] = (state, state == was)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=8080, help="of the web page")
    parser.add_argument("--scene", help="the scene, if it is no longer where the checkpoint was trained")
    args = parser.parse_args()

    print("Loading the checkpoint (the first run on a machine compiles the tracer, a few minutes)...")
    model, conf, scene = load_model(args.checkpoint, scene=args.scene)
    model.keep = object_gaussians(model)
    mesh_path = args.checkpoint.parent / "object.ply"
    hull = resolve_hull(conf, scene)
    hull_path = hull[0] if hull else None
    container = trimesh.load(scene.container, force="mesh", process=False)
    centre = container.bounds.mean(0)
    splits = [name for name, split in scene.splits.items() if name != "video" and split.frames]
    up = scene_up(np.array([frame.c2w for name in splits for frame in scene.splits[name].frames]))

    def geometry(kind: str):
        if kind == "mesh":
            return server.scene.add_mesh_trimesh("mesh", trimesh.load(mesh_path, force="mesh"))
        if kind == "true mesh":
            true = trimesh.load(scene.object_mesh, force="mesh")
            return server.scene.add_mesh_simple("true_mesh", true.vertices, true.faces, color=(200, 200, 200))
        if kind == "hull":
            points = np.asarray(trimesh.load(hull_path).vertices)
            spacing = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
            return server.scene.add_point_cloud("hull", points, (230, 160, 60), point_size=spacing)
        if kind == "container":
            return server.scene.add_mesh_simple("container", container.vertices, container.faces, flat_shading=True)
        return server.scene.add_mesh_simple(  # the outline around the other geometry
            "outline", container.vertices, container.faces, color=(150, 200, 255), opacity=0.15, side="double"
        )

    server = viser.ViserServer(port=args.port, verbose=False)
    server.scene.set_up_direction(up)
    gui = server.gui
    shows = ["render", "mesh" if mesh_path.exists() else NO_MESH] + ["hull"] * bool(hull_path and hull_path.exists())
    shows += ["container"] + ["true mesh"] * bool(scene.object_mesh)
    show = gui.add_dropdown("show", shows, initial_value="render")
    mode = gui.add_dropdown("render mode", list(MODES), initial_value="full")
    outline = gui.add_checkbox("container outline", True, hint="around the mesh and the hull")
    status = gui.add_markdown("")
    with gui.add_folder("Camera"):
        split_choice = gui.add_dropdown("photos", splits)
        frame_choice = gui.add_slider("photo", 0, len(scene.splits[splits[0]].frames) - 1, 1, 0)
        spin = gui.add_checkbox("auto-rotate", False, hint=f"turn about the scene's up, {SPIN} degrees a second")
        photo = gui.add_image(np.zeros((1, 1, 3), dtype=np.uint8), label="the scene's photo")
    port = server.get_port()  # viser takes the next free port if the one asked for is taken
    print(f"Ready: open http://localhost:{port}")
    print(
        f"  from another computer, forward the port: ssh -L {port}:localhost:{port} {getpass.getuser()}@"
        f"{socket.getfqdn()}"
    )

    shown, camera, sent = {}, None, {}  # shown: geometry handles by kind, camera: (split, index) of the photo
    last = time.time()
    while True:
        time.sleep(0.01)
        if show.value == NO_MESH:
            status.content = "**Extracting the mesh...**"
            mesh = extract_mesh(model, model.keep)
            mesh.export(mesh_path)
            status.content = f"Wrote {mesh_path}: {len(mesh.faces)} faces."
            show.options = ["mesh" if kind == NO_MESH else kind for kind in shows]
            show.value = "mesh"
        kind = show.value
        for name in {kind, "outline"} - {"render"} - set(shown):
            shown[name] = geometry(name)
        outlined = outline.value and kind not in ("render", "container")
        for name, handle in shown.items():
            handle.visible = outlined if name == "outline" else name == kind

        if (split_choice.value, frame_choice.value) != camera:
            frames = scene.splits[split_choice.value].frames
            frame_choice.max = len(frames) - 1
            frame_choice.value = min(frame_choice.value, frame_choice.max)
            camera = (split_choice.value, frame_choice.value)
            frame, intrinsics = frames[camera[1]], scene.splits[camera[0]].camera
            image = Image.open(frame.image).convert("RGB")
            photo.image = np.array(image.resize((PHOTO_WIDTH, PHOTO_WIDTH * image.height // image.width)))
            pose, fov = np.asarray(frame.c2w)[:3], 2 * math.atan(0.5 * intrinsics.height / intrinsics.fy)
            sent = {}  # every client is put on this photo's camera

        now = time.time()
        angle = math.radians(SPIN) * (now - last) if spin.value else 0.0
        last = now
        for client in server.get_clients().values():
            if client.camera.update_timestamp == 0:  # has not said where it is yet
                continue
            if client.client_id not in sent:
                put_on_photo(client, pose, fov, up, centre)
            if angle:
                turn(client, up, angle)
            if kind == "render":
                send_render(client, model, mode.value, sent)
            elif sent.get(client.client_id) != (kind, True):
                client.scene.set_background_image(None)
                sent[client.client_id] = (kind, True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("stopped")
