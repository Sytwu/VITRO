import json
import sys

import pytest
import torch

pytestmark = pytest.mark.gpu


@pytest.fixture
def fast(monkeypatch):
    """Upstream's loader without worker processes, for a quick run."""
    from vitro import config

    to_upstream = config.to_upstream

    def no_workers(conf):
        upstream = to_upstream(conf)
        upstream.num_workers = 0
        return upstream

    monkeypatch.setattr("train.to_upstream", no_workers)
    return ["gaussians.count=5000"]


def test_train_render_reload(tiny_scene, tmp_path, monkeypatch, fast):
    import render
    import train
    from vitro import trainer
    from vitro.model import load_model

    def no_hull(*args, **kwargs):
        raise AssertionError("the system recipe must not build a hull")

    monkeypatch.setattr(trainer, "Hull", no_hull)
    out = tmp_path / "run"
    scene = [f"data={tiny_scene.parent}", f"scene={tiny_scene.name}", f"out={out}"]
    densify = ["gaussians.densify.start=10", "gaussians.densify.stop=100", "gaussians.densify.every=20",
               "gaussians.prune.start=10", "gaussians.prune.stop=100", "gaussians.sh_degree_every=50"]  # fmt: skip
    train.main([*scene, "train.steps=200", "train.checkpoints=[100,200]", *densify, *fast])

    for name in ("config.yaml", "ckpt.pt", "metrics.json", "report.html", "history/step_100/ckpt.pt",
                 "history/step_100/metrics.json", "tensorboard"):  # fmt: skip
        assert (out / name).exists(), name
    assert sorted(p.stem for p in (out / "renders" / "in_container").glob("*.png")) == ["008", "009"]
    metrics = json.loads((out / "metrics.json").read_text())
    for key in ("mean_psnr", "mean_psnr_container", "num_gaussians", "num_gaussians_kept", "fps_extracted"):
        assert key in metrics, key
    assert sorted(metrics["views"]) == ["008", "009"] and "psnr_container" in metrics["views"]["008"]

    checkpoint = torch.load(out / "ckpt.pt", weights_only=True)
    assert checkpoint["format"] == "vitro/2" and checkpoint["global_step"] == 200
    assert checkpoint["config"]["data"] == str(tiny_scene.parent.resolve())
    with pytest.raises(SystemExit):  # never overwrites a trained run
        train.main([*scene, "train.steps=200", *fast])

    # a checkpoint saved on the CPU loads onto the GPU
    torch.save(torch.load(out / "ckpt.pt", map_location="cpu", weights_only=True), tmp_path / "cpu.pt")
    model, _, _ = load_model(tmp_path / "cpu.pt")
    assert model.positions.is_cuda and model.ior.is_cuda

    monkeypatch.setattr(sys, "argv", ["render.py", str(out / "ckpt.pt")])
    render.main()
    assert json.loads((out / "metrics.json").read_text()) == metrics  # the default is rerender/, not the run
    again = json.loads((out / "rerender" / "metrics.json").read_text())
    for key, value in metrics.items():
        if key != "views" and not key.startswith(("mean_inference_time_ms", "fps")):
            assert again[key] == pytest.approx(value, rel=1e-4, abs=1e-5), key


def test_train_with_hull_and_learned_ior(tiny_scene, tmp_path, fast):
    import train

    out = tmp_path / "rvh"
    overrides = ["recipe=rvh", "refraction.learn_ior=true", "train.steps=60", "hull.warmup=[0,30]",
                 "output.report=false", *fast]  # fmt: skip
    train.main([f"data={tiny_scene.parent}", f"scene={tiny_scene.name}", f"out={out}", *overrides])
    checkpoint = torch.load(out / "ckpt.pt", weights_only=True)
    assert checkpoint["config"]["hull"]["weight"] == 0.03
    assert checkpoint["ior"] != pytest.approx(1.333, abs=1e-6)  # the IOR moved
