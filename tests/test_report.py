import json
import re

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from vitro import report
from vitro.config import load_config
from vitro.scene import load_scene


def test_build(tiny_scene, tmp_path):
    """The page from a run's files alone: the views, tabs and cards of the no-GT and pseudo-GT cases, as plain JSON."""
    scene = load_scene(tiny_scene)
    run = tmp_path / "run"
    conf = load_config([f"data={tiny_scene.parent}", f"scene={tiny_scene.name}", "recipe=rvh"])
    names = [f.name for f in scene.splits["test"].frames]
    for folder in ("in_container", "extracted"):
        (run / "renders" / folder).mkdir(parents=True)
        for name in names:
            Image.open(tiny_scene / "images" / f"{name}.png").convert("RGB").save(
                run / "renders" / folder / f"{name}.png"
            )
    views = {name: {"psnr": 20.0, "psnr_container": 21.0 + i, "psnr_clean_object": float("nan")} for i, name in
             enumerate(names)}  # fmt: skip
    metrics = {
        "mean_psnr_container": 21.5,
        "mean_ssim_container": 0.9,
        "mean_lpips_container": 0.1,
        "num_gaussians": 5000,
        "num_gaussians_kept": 1200,
        "fps": 50.0,
        "fps_extracted": 80.0,
        "views": views,
    }
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "report").mkdir()
    config = OmegaConf.to_container(conf, resolve=True)
    (run / "report" / "run.json").write_text(json.dumps({"config": config, "ior": 1.33}))

    page = report.build(run).read_text()
    assert not re.search("[⺀-鿿가-힯＀-￯]", page)  # no CJK text
    data = json.loads(re.search(r"const D=(.*?),\$=id", page).group(1))
    assert [v["name"] for v in data["views"]] == names and data["views"][0]["xpsnr"] is None  # NaN is no JSON
    assert [t[0] for t in data["tabs"]] == ["Compare", "Layers", "Extracted", "3D"]  # no video, no Ref-IDU rounds
    assert data["tables"][0][1][0][0] == ["PSNR_refr", "21.50", data["tables"][0][1][0][0][2]]
    assert data["tables"][2][1][0][2][1] == "50 / 80"  # FPS all / extracted
    assert "loss/hull" in data["missing"] and data["title"] == f"{tiny_scene.name} / rvh / seed 0"
    for name in names:
        for key in ("photo", "full", "error", "object"):
            assert (run / "report" / f"{name}_{key}.jpg").exists()
    assert np.isfinite(data["d0"])
    assert data["tables"][1][0] == "Geometry" and data["tables"][0][1][1][0][1] is None  # no GT at all

    pgt = {"chamfer": 0.0152, "accuracy": 0.01, "completeness": 0.0204, "fscore@0.05": 0.9, "iou_alpha": 0.8,
           "mean_psnr_obj_gain": 30.0, "mean_ssim_obj_gain": 0.95, "mean_lpips_obj_gain": 0.05}  # fmt: skip
    (run / "pseudo_gt").mkdir()
    (run / "pseudo_gt" / "metrics.json").write_text(json.dumps(pgt))
    page = report.build(run).read_text()
    tables = dict(json.loads(re.search(r"const D=(.*?),\$=id", page).group(1))["tables"])
    assert tables["Geometry (pseudo GT)"][0][0][:2] == ["CD (mm)", "1.52"]  # scene units are dm
    assert tables["Geometry (pseudo GT)"][1][0][:2] == ["Comp (mm)", "2.04"]
    assert tables["Appearance"][1][0][:2] == ["PSNR_obj", "30.00"]
