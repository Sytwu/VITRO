import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch
import trimesh

from vitro import refidu, sam
from vitro.cameras import angles, look_at, project, unit
from vitro.refidu import GRID, HELD, haze, keep_inside, pick
from vitro.scene import Camera, write_mask


def test_grids():
    assert len(GRID) == 150 and len(HELD) == 120 and not set(GRID) & set(HELD)


def test_pick_spreads_from_done():
    first = [(0, 0), (0, 180)]
    chosen = pick([1.0 if g == (60, 0) else 0.5 for g in GRID], first, 4)
    assert len(chosen) == 4 and not {(0, 0), (0, 180), (60, 0)} & set(chosen)
    assert pick([1.0 if g == (15, 12) else 0.0 for g in GRID], first, 1) == [(15, 12)]
    photographs = [(45, a) for a in range(0, 360, 24)]  # the haziest next to them, not the haziest of all
    assert pick([1.0 if g == (0, 0) else 0.9 if g == (60, 12) else 0.0 for g in GRID], photographs, 1) == [(60, 12)]


def test_angles_and_haze():
    assert np.allclose(angles(unit(30, -150)), (30, -150))
    assert haze(torch.tensor([0.0, 0.5, 1.0])) == 0.5
    assert haze(torch.zeros(4)) == 0.0


def fake_scene(tmp_path, centre, radius, elevation):
    """A ring of 12 photographs at `elevation` around `centre`, z up, and a hull ply around the centre."""
    frames = []
    for i, azimuth in enumerate(range(0, 360, 30)):
        eye = centre + radius * unit(elevation, azimuth)
        frames.append(SimpleNamespace(name=f"{i:02d}", c2w=look_at(eye, centre, np.array([0.0, 0, 1]))))
    hull = tmp_path / "hull.ply"
    corners = centre + np.array([[x, y, z] for x in (-0.3, 0.3) for y in (-0.2, 0.2) for z in (-0.4, 0.4)])
    trimesh.PointCloud(corners).export(hull)
    scene = SimpleNamespace(root=tmp_path, splits={"train": SimpleNamespace(frames=frames)}, mask=lambda *_: None)
    return scene, hull, corners


def test_rig_frames_the_hull(tmp_path):
    centre = np.array([1.0, 2.0, 0.5])
    scene, hull, corners = fake_scene(tmp_path, centre, 3.0, 20)
    rig = refidu.Rig(scene, "train", hull)
    assert np.allclose(rig.centre, centre) and np.isclose(rig.radius, 3.0)
    assert np.allclose([e for e, _ in rig.photographs()], 20)
    for direction in [(0, 0), (60, 96), (45, -132)]:
        c2w = rig.frame(*direction)
        assert np.allclose(c2w[:3, 3], centre + 3.0 * rig.direction(*direction))
        x, y, in_front = project(rig.camera, c2w, corners)
        assert np.all(in_front)
        assert np.all((x > 0) & (x < refidu.SIZE) & (y > 0) & (y < refidu.SIZE))
        # the hull's diagonal spans about FILL of the image
        assert 0.4 * refidu.SIZE < max(np.ptp(x), np.ptp(y)) < refidu.FILL * refidu.SIZE * 1.2


def disc(size, centre, radius):
    ys, xs = np.mgrid[:size, :size]
    return (ys - centre[0]) ** 2 + (xs - centre[1]) ** 2 <= radius**2


def test_keep_inside(tmp_path):
    size = 64
    camera = Camera(size, size, 50.0, 50.0, 32.0, 32.0)
    render = disc(size, (32, 32), 12)
    edits = {"000": disc(size, (32, 32), 10), "001": np.zeros((size, size), bool), "002": disc(size, (32, 50), 12)}
    frames, views = [], []
    for name, mask in edits.items():
        c2w = look_at(np.array([0.0, -3, 0]), np.zeros(3), np.array([0.0, 0, 1]))
        frames.append({"name": name, "c2w": c2w.tolist()})
        (tmp_path / name).mkdir()
        write_mask(tmp_path / name / "opacity.png", render)
        write_mask(tmp_path / name / "edit_mask.png", mask)
        if mask.any():
            image = np.full((size, size, 3), 128, np.uint8)
            views.append(sam.pack(image, mask, camera, c2w))
    (tmp_path / "transforms.json").write_text(json.dumps({"camera": asdict(camera), "frames": frames}))
    torch.save(views, tmp_path / "edit_masks.pt")

    assert views[0]["mask"].shape == (size // sam.STEP, size // sam.STEP)
    assert views[0]["directions"].shape == (16, 16, 3) and views[0]["origins"].shape == (16, 16, 3)
    kept, log = keep_inside(tmp_path, 0.95)
    assert len(kept) == 1 and torch.equal(kept[0]["mask"], views[0]["mask"])
    assert log[0] == ("000", 1.0) and log[1] == ("001", None) and log[2][1] < 0.95
    assert len(keep_inside(tmp_path, 0)[0]) == 2


def test_segment_crops_and_drops_the_container():
    class Processor:  # SAM3 stand-in: one small instance and one covering the whole crop
        def set_image(self, image):
            self.shape = image.size[1], image.size[0]
            return None

        def set_text_prompt(self, prompt, state):
            small = np.zeros(self.shape, bool)
            small[5:7, 5:7] = True
            return {"masks": torch.from_numpy(np.stack([small, np.ones(self.shape, bool)])[:, None]).float()}

    region = np.zeros((40, 40), bool)
    region[10:30, 10:30] = True
    mask = sam.segment(Processor(), np.zeros((40, 40, 3), np.uint8), region, "thing")
    assert mask.sum() == 4 and mask[12:14, 12:14].all()  # the crop starts 3 px (pad 0.2 of 19) before the region
    assert not sam.segment(Processor(), np.zeros((40, 40, 3), np.uint8), np.zeros((40, 40), bool), "thing").any()
