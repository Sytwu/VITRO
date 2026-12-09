import json

import numpy as np
import pytest
import torch
from threedgrut.datasets.dataset_nerf import NeRFDataset

from vitro.scene import FORMAT, SceneDataset, load_scene, read_mask, save_scene, update_scene, write_mask


def edit(root, change):
    data = json.loads((root / "scene.json").read_text())
    change(data)
    save_scene(data, root)


def test_round_trip(tiny_scene):
    scene = load_scene(tiny_scene)
    assert scene.name == "tiny" and scene.sphere and scene.ior == 1.333 and scene.env_map is None
    assert scene.env_color == (0.4, 0.45, 0.5) and scene.object_prompt == "blob"
    assert [len(s.frames) for s in scene.splits.values()] == [8, 2, 4]
    assert scene.splits["train"].hull == tiny_scene / "hull_train.ply" and scene.splits["train"].hull_margin == 0.02
    assert scene.splits["video"].frames[0].image is None and scene.splits["video"].camera == scene.camera
    data = json.loads((tiny_scene / "scene.json").read_text())
    assert next(iter(data)) == "format" and data["format"] == FORMAT
    save_scene(data, tiny_scene)
    again = load_scene(tiny_scene)
    for a, b in zip(scene.splits["train"].frames, again.splits["train"].frames):
        assert a.name == b.name and np.array_equal(a.c2w, b.c2w)
    assert scene.camera.scaled(16, 8).fx == scene.camera.fx / 2 and scene.camera.scaled(16, 8).cy == 4


def test_frame_names(tiny_scene):
    load_scene(tiny_scene)

    def share(data, shift=0.0):
        frame = dict(data["splits"]["train"]["frames"][0])
        frame["c2w"] = (np.array(frame["c2w"]) + shift).tolist()
        data["splits"]["val"] = {"frames": [frame]}

    edit(tiny_scene, share)  # the same photo in two splits, same pose: fine
    assert load_scene(tiny_scene).splits["val"].frames[0].name == "000"
    edit(tiny_scene, lambda d: share(d, 0.1))
    with pytest.raises(ValueError, match="different poses"):
        load_scene(tiny_scene)
    edit(tiny_scene, lambda d: d["splits"].pop("val"))
    edit(tiny_scene, lambda d: d["splits"]["train"]["frames"].extend(d["splits"]["test"]["frames"]))
    with pytest.raises(ValueError, match="test frames"):
        load_scene(tiny_scene)


def test_errors(tiny_scene, old_tiny_scene):
    with pytest.raises(ValueError, match="convert_scene"):
        load_scene(old_tiny_scene)
    with pytest.raises(FileNotFoundError):
        load_scene(tiny_scene / "nowhere")
    edit(tiny_scene, lambda d: d.update(background_colour=[0, 0, 0]))
    with pytest.raises(ValueError, match="unknown keys"):
        load_scene(tiny_scene)
    update_scene(tiny_scene, {"background_colour": None, "background_color": None})  # None deletes
    with pytest.raises(ValueError, match="env.exr"):
        load_scene(tiny_scene)
    update_scene(tiny_scene, {"background_color": [0, 0, 0], "splits": {"train": {"hull_margin": None}}})
    with pytest.raises(ValueError, match="hull_margin"):
        load_scene(tiny_scene)
    update_scene(tiny_scene, {"splits": {"train": {"hull_margin": 0.03}}})
    assert load_scene(tiny_scene).splits["train"].hull_margin == 0.03  # merged into the split, frames kept
    (tiny_scene / "images" / "003.png").unlink()
    with pytest.raises(ValueError, match="003.png"):
        load_scene(tiny_scene)


def test_writers_replace_symlinks(tiny_scene, tmp_path):
    source = tmp_path / "read_only.json"
    source.write_text((tiny_scene / "scene.json").read_text())
    (tiny_scene / "scene.json").unlink()
    (tiny_scene / "scene.json").symlink_to(source)
    update_scene(tiny_scene, {"ior": 1.5})
    assert not (tiny_scene / "scene.json").is_symlink() and json.loads(source.read_text())["ior"] == 1.333
    (tmp_path / "mask.png").write_bytes((tiny_scene / "masks" / "valid" / "000.png").read_bytes())
    (tiny_scene / "masks" / "valid" / "000.png").unlink()
    (tiny_scene / "masks" / "valid" / "000.png").symlink_to(tmp_path / "mask.png")
    write_mask(tiny_scene / "masks" / "valid" / "000.png", np.ones((32, 32), bool))
    assert not read_mask(tmp_path / "mask.png").all()


def test_masks(tiny_scene, tmp_path):
    scene = load_scene(tiny_scene)
    assert scene.mask("valid", "000") is not None and scene.mask("valid", "001") is None
    assert scene.mask("matte", "008") is not None and scene.clean_image("008") is None
    mask = np.zeros((4, 5), bool)
    mask[1:3, 2:] = True
    write_mask(tmp_path / "m" / "a.png", mask)
    assert np.array_equal(read_mask(tmp_path / "m" / "a.png"), mask)


@pytest.mark.parametrize("split", ["train", "test"])
def test_dataset_equals_upstream(tiny_scene, old_tiny_scene, split):
    ours = SceneDataset(load_scene(tiny_scene), split, device="cpu")
    upstream = NeRFDataset(str(old_tiny_scene), device="cpu", split=split)
    for key in ("img_wh", "intrinsics", "cameras_extent", "length_scale"):
        assert getattr(ours, key) == getattr(upstream, key), key
    for key in ("K", "poses", "camera_centers"):
        assert np.array_equal(getattr(ours, key), getattr(upstream, key)), key
        assert getattr(ours, key).dtype == getattr(upstream, key).dtype, key
    assert torch.equal(ours.center, upstream.center)
    assert all(torch.equal(a, b) for a, b in zip(ours.scene_bbox, upstream.scene_bbox))
    for i in range(len(upstream)):
        a, b = ours[i], upstream[i]
        assert a.keys() == b.keys()
        for key in a:
            assert torch.equal(torch.as_tensor(a[key]), torch.as_tensor(b[key])), key
        collate = torch.utils.data.default_collate
        batch_a = ours.get_gpu_batch_with_intrinsics(collate([a]))
        batch_b = upstream.get_gpu_batch_with_intrinsics(collate([b]))
        for key in ("rgb_gt", "rays_ori", "rays_dir", "T_to_world"):
            assert torch.equal(getattr(batch_a, key), getattr(batch_b, key)), key


def test_video_dataset(tiny_scene):
    video = SceneDataset(load_scene(tiny_scene), "video", device="cpu")
    item = video[2]
    assert item["data"].shape == (1, 32, 32, 3) and item["data"].dtype == torch.uint8 and item["frame_idx"] == 2
    assert torch.equal(item["pose"][0], torch.tensor(video.poses[2]))
