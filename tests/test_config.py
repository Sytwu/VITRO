import importlib.util
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from vitro import config
from vitro.config import from_upstream, load_config, lost_in_upgrade, rename_scene, to_upstream, upgrade, validate
from vitro.scene import load_scene, update_scene

# The configs the Hydra-era vitro.yaml composed for each recipe (scene=/data/s out=/runs/r), resolved.
HYDRA_RECIPES = json.loads((Path(__file__).parent / "hydra_recipes.json").read_text())


def load(*overrides):
    return load_config(["data=/data", "scene=s", "out=/runs/r", *overrides])


def flat(tree: dict, prefix="") -> dict:
    out = {}
    for key, value in tree.items():
        out |= flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {prefix + key: value}
    return out


def test_defaults():
    conf = load_config([])
    assert conf.out == "runs/synthetic/Cube-GrassPuffer/system" and conf.seed == 0
    assert load_config(["recipe=full"]).out == "runs/synthetic/Cube-GrassPuffer/full"
    assert conf.refraction.ior == "scene" and conf.hull.weight == 0 and conf.refidu.rounds == []
    assert conf.output.report and not conf.output.video
    upstream = to_upstream(load())
    assert upstream.path == "/data/s" and upstream.model.background.name == "skip-background"
    assert from_upstream(upstream) == load()
    with pytest.raises(Exception, match="refraction.lr"):
        load("refraction.lr=1")  # unknown keys fail
    with pytest.raises(ValueError, match="recipe"):
        load("recipe=nope")


@pytest.mark.parametrize("recipe", sorted(HYDRA_RECIPES))
def test_recipes_equal_the_hydra_composition(recipe):
    """Key by key: the upstream config of each recipe, and the old keys upgraded to today's."""
    old = HYDRA_RECIPES[recipe]
    new = load(f"recipe={recipe}")
    upstream = OmegaConf.to_container(to_upstream(new), resolve=True)
    ours = flat({k: v for k, v in upstream.items() if k not in config.KEYS})
    theirs = flat({k: v for k, v in old.items() if k not in config.OLD_KEYS})
    assert ours == theirs
    upgraded = upgrade(old | {"scene": "/data/cat/s"})
    assert upgraded.recipe == recipe and (upgraded.data, upgraded.scene) == ("/data", "cat/s")  # as in vitro/2
    upgraded.data, upgraded.scene = new.data, new.scene
    assert OmegaConf.to_container(upgraded, resolve=True) == OmegaConf.to_container(new, resolve=True)
    assert lost_in_upgrade(old) == [] and lost_in_upgrade(old | {"render": old["render"] | {"splat": {"k": 9}}}) == ["render.splat.k"]
    for name, new_name in [("lab/X", "controlled/X"), ("lab_clean/X", "controlled/X/clean"), ("reneus_real/s", "wild_reneus/s"),
                           ("reneus_overlay/s", "wild_reneus/s"), ("wild/X", "wild/X"), (None, None)]:
        assert rename_scene(name) == new_name
    assert upgrade(old | {"scene": "/d/lab/X"}).scene == "controlled/X"
    portable = upgrade(old | {"scene": None, "out": None})  # a checkpoint shipped without its paths
    assert portable.data is None and portable.scene is None
    assert lost_in_upgrade(old | {"scene": None, "out": None}) == []


def test_recipes():
    full = load("recipe=full")
    assert (full.hull.weight, full.refidu.mask_weight, full.refidu.color_weight) == (0.03, 0.02, 0.05)
    assert list(full.refidu.rounds) == [10000, 15000, 20000, 25000]
    pgt = to_upstream(load("recipe=pgt"))
    assert pgt.initialization.fused_point_cloud_path == "/data/s/points3d.ply"
    rvh_color = to_upstream(load("recipe=rvh_color"))
    assert rvh_color.initialization.method == "point_cloud" and rvh_color.path == "/runs/r"
    assert not rvh_color.model.optimize_position and rvh_color.model.optimize_features_albedo
    assert load("recipe=full", "hull.weight=0.05").hull.weight == 0.05  # the command line wins


def test_validate(tiny_scene):
    scene = load_scene(tiny_scene)
    validate(load("recipe=rvh"), scene)
    for override, key in [
        ("train.split=train_60", "train.split"),
        ("refraction.ior=-1", "refraction.ior"),
        ("gaussians.init=box", "gaussians.init"),
        ("gaussians.optimize=[colour]", "gaussians.optimize"),
        ("refidu.mask_weight=0", "refidu.rounds"),
        ("train.steps=5000", "refidu.rounds"),  # a schedule that no longer fits the run
    ]:
        with pytest.raises(ValueError, match=key):
            validate(load("recipe=full", override), scene)
    with pytest.raises(ValueError, match="hull.warmup"):
        validate(load("recipe=rvh", "train.steps=5000"), scene)
    update_scene(tiny_scene, {"prompts": None})
    with pytest.raises(ValueError, match="prompts"):
        validate(load("recipe=full"), load_scene(tiny_scene))
    (tiny_scene / "hull_train.ply").unlink()
    update_scene(tiny_scene, {"splits": {"train": {"hull_margin": None}}})
    with pytest.raises(ValueError, match="hull.weight"):
        validate(load("recipe=rvh"), load_scene(tiny_scene))
    validate(load("recipe=rvh", f"hull.path={tiny_scene / 'container.ply'}"), load_scene(tiny_scene))
    (tiny_scene / "container.ply").unlink()  # a fresh capture loads, but does not train
    with pytest.raises(ValueError, match="fit_container"):
        validate(load(), load_scene(tiny_scene))


def test_preflight(tiny_scene, monkeypatch):
    scene = load_scene(tiny_scene)
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    conf = load("output.video=true")
    with pytest.warns(UserWarning, match="ffmpeg"):
        validate(conf, scene)
    assert conf.output.video is False
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="install.sh --idu"):
        validate(load("recipe=full"), scene)
