"""The data-prep tools on the tiny scene (CPU, warp runs the container on the CPU)."""

import sys

import numpy as np
import pytest
import torch
import trimesh

from tools import camera_path, carve_hull, fit_container, reneus_to_scene, subset_scene
from vitro.cameras import camera_rays, look_at, project
from vitro.container import load_container
from vitro.scene import load_scene, write_mask


def run(tool, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [tool.__name__, *map(str, argv)])
    tool.main()


def test_spread_picks_far_apart_directions():
    angles = np.radians(np.arange(0, 360, 30))
    directions = np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1)
    assert subset_scene.spread(directions, 4) == [0, 3, 6, 9]
    assert subset_scene.spread(directions, 50) == list(range(12))


def test_subset_scene_adds_a_split(tiny_scene, monkeypatch):
    run(subset_scene, monkeypatch, tiny_scene, "--views", 4, "--blur", 0)
    scene = load_scene(tiny_scene)
    train = {f.name: f.c2w for f in scene.splits["train"].frames}
    subset = scene.splits["train_4"].frames
    assert len(subset) == 4 and all(np.array_equal(train[f.name], f.c2w) for f in subset)
    with pytest.raises(SystemExit, match="already"):
        run(subset_scene, monkeypatch, tiny_scene, "--views", 4)


def test_clean_keeps_the_object_and_drops_walls():
    object_ = np.zeros((40, 40), bool)
    object_[10:30, 10:30] = True
    with_specks = object_.copy()
    with_specks[0:3, 0:3] = True  # beside the object: a reflection
    with_specks[18:20, 18:20] = False
    hollow = object_.copy()
    hollow[15:25, 15:25] = False
    hollow[19:21, 19:21] = True  # an island centred in the object's box: part of it
    wall = np.ones((40, 40), bool)
    kept = carve_hull.clean({"a": object_, "b": with_specks, "c": hollow, "d": object_, "wall": wall})
    assert sorted(kept) == ["a", "b", "c", "d"]
    assert not kept["b"][0:3, 0:3].any() and kept["b"][10:30, 10:30].sum() == 400 - 4
    assert np.array_equal(kept["c"], hollow)


def refracted_ball_masks(scene, radius: float) -> None:
    """masks/object of the train frames: the pixels whose rays, bent into the container, pass a ball at the origin.
    At 4x the images' size, so that the rays are denser than the voxels."""
    container = load_container(scene, "cpu")
    camera = scene.camera.scaled(4 * scene.camera.width, 4 * scene.camera.height)
    for frame in scene.splits["train"].frames:
        origin, directions = camera_rays(camera, frame.c2w, "cpu")
        crosses, start, inside, length = carve_hull.chords(container, origin, directions, scene.ior)
        t = (-(start * inside).sum(-1)).clamp(min=0).minimum(length)  # closest point of the chord to the centre
        on_ball = torch.zeros(len(directions), dtype=torch.bool)
        on_ball[crosses] = (start + t[:, None] * inside).norm(dim=-1) < radius
        write_mask(scene.mask("object", frame.name), on_ball.view(camera.height, camera.width).numpy())


def test_carve_hull_recovers_a_ball(tiny_scene, monkeypatch):
    radius = 0.15
    refracted_ball_masks(load_scene(tiny_scene), radius)
    run(carve_hull, monkeypatch, tiny_scene, "--pitch", 0.02, "--downscale", 1, "--refine", 2)
    scene = load_scene(tiny_scene)
    points = np.asarray(trimesh.load(scene.splits["train"].hull).vertices)
    distance = np.linalg.norm(points, axis=1)
    assert np.linalg.norm(points.mean(0)) < 0.03
    assert distance.min() < 0.02 and np.percentile(distance, 90) < 1.5 * radius
    volume = len(points) * 0.02**3
    assert 4 / 3 * np.pi * (0.8 * radius) ** 3 < volume < 3 * 4 / 3 * np.pi * radius**3
    assert 0 < scene.splits["train"].hull_margin < 0.1


def test_fit_container_finds_a_cube(tiny_scene, monkeypatch):
    scene = load_scene(tiny_scene)
    cube = trimesh.creation.box(extents=(0.6, 0.5, 0.4))
    cube.apply_translation((0.05, 0.0, -0.02))
    camera = scene.camera.scaled(4 * scene.camera.width, 4 * scene.camera.height)  # masks larger than the images
    for frame in scene.splits["train"].frames:
        x, y, _ = project(camera, frame.c2w, np.asarray(cube.vertices))
        write_mask(
            tiny_scene / "masks" / "container" / f"{frame.name}.png",
            fit_container.convex(np.stack([x, y], axis=1), camera.height, camera.width),
        )
    with pytest.raises(SystemExit, match="exists"):
        run(fit_container, monkeypatch, tiny_scene, "--shape", "cube")
    run(fit_container, monkeypatch, tiny_scene, "--shape", "cube", "--ior", 1.4, "--force")
    scene = load_scene(tiny_scene)
    fitted = trimesh.load(scene.container, force="mesh")
    assert not scene.sphere and scene.ior == 1.4
    assert np.allclose(np.sort(fitted.extents), [0.4, 0.5, 0.6], atol=0.05)
    assert np.allclose(fitted.bounds.mean(0), (0.05, 0.0, -0.02), atol=0.03)

    run(fit_container, monkeypatch, tiny_scene, "--shape", "cube", "--water-level", 0.5, "--force")
    height = height_of(tiny_scene / "container_full.ply")
    assert np.isclose(height_of(scene.container), height / 2)
    run(fit_container, monkeypatch, tiny_scene, "--shape", "cube", "--water-level", 0.25)  # cuts the full box again
    assert np.isclose(height_of(scene.container), height / 4)


def height_of(box) -> float:
    """Mean z of a box's top face over its bottom face's."""
    z = np.sort(trimesh.load(box, force="mesh", process=False).vertices[:, 2])
    return z[4:].mean() - z[:4].mean()


def test_camera_path_writes_the_video_split(tiny_scene, monkeypatch):
    with pytest.raises(SystemExit, match="video split"):
        run(camera_path, monkeypatch, tiny_scene)
    for mode in ("arc", "spiral", "interpolate"):
        run(camera_path, monkeypatch, tiny_scene, "--mode", mode, "--frames", 10, "--force")
        video = load_scene(tiny_scene).splits["video"]
        assert len(video.frames) == 10 and video.frames[0].image is None
    run(camera_path, monkeypatch, tiny_scene, "--frames", 10, "--fit", 64, "--force")
    video = load_scene(tiny_scene).splits["video"]
    assert video.camera.width == 64
    for frame in video.frames:  # every camera looks at the container's centre
        forward, eye = -frame.c2w[:3, 2], frame.c2w[:3, 3]
        assert np.allclose(forward, -eye / np.linalg.norm(eye), atol=1e-6)


def test_reneus_input_check_names_what_is_missing(tmp_path):
    (tmp_path / "bbox.obj").write_text("")
    (tmp_path / "train").mkdir()
    with pytest.raises(SystemExit, match="sparse/cameras.bin, test, transforms_train.json, transforms_test.json"):
        reneus_to_scene.check_release(tmp_path)
    (tmp_path / "withbox").mkdir()
    with pytest.raises(SystemExit, match="synthetic"):
        reneus_to_scene.check_release(tmp_path)


def test_board_reads_back_its_markers():
    from tools import charuco_board

    for page in charuco_board.PAGES:
        assert charuco_board.read_back(charuco_board.draw(page), page) > 0


def test_capture_geometry():
    pytest.importorskip("pycolmap")
    from scipy.spatial.transform import Rotation

    from tools import capture_to_scene

    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 3))
    R, t = Rotation.from_euler("xyz", [0.3, -1.1, 2.0]).as_matrix(), np.array([1.0, -2.0, 0.5])
    s, R_found, t_found = capture_to_scene.similarity(a, 2.5 * a @ R.T + t)
    assert np.isclose(s, 2.5) and np.allclose(R_found, R) and np.allclose(t_found, t)

    point = np.array([0.2, -0.1, 0.3])
    views = []
    for eye in ([0.5, 0, 3], [2, 0, 2], [0, -2, 2]):
        from_world = np.linalg.inv(look_at(eye, np.zeros(3), [0, 0, 1]))[:3]  # OpenGL camera: looks along -z
        from_world[1:] *= -1  # to OpenCV axes, as COLMAP's cameras
        seen = from_world @ np.append(point, 1)
        views.append((from_world, seen[:2] / seen[2]))
    found, off = capture_to_scene.triangulate(views)
    assert np.allclose(found, point) and off.max() < 1e-9


def test_recover_env_finds_the_background(tiny_scene, monkeypatch):
    pytest.importorskip("OpenEXR")
    from tools import recover_env
    from vitro.environment import read_exr, srgb_to_linear

    background = load_scene(tiny_scene).env_color
    run(recover_env, monkeypatch, tiny_scene, "--height", 16)
    scene = load_scene(tiny_scene)
    assert scene.env_map is not None and scene.env_color is None
    expected = srgb_to_linear(torch.tensor(background)).numpy()
    assert np.allclose(np.median(read_exr(scene.env_map).reshape(-1, 3), axis=0), expected, atol=0.01)


def test_check_scene_says_what_is_missing(tiny_scene, monkeypatch, capsys):
    from tools import check_scene

    run(check_scene, monkeypatch, tiny_scene)
    assert "container.ply" in capsys.readouterr().out
    (tiny_scene / "container.ply").unlink()
    run(check_scene, monkeypatch, tiny_scene)
    assert "fit_container" in capsys.readouterr().out
