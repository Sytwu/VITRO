"""Gather the metrics of a runs tree written by scripts/paper/reproduce.sh into one of the paper's tables.

    python scripts/paper/collect.py RUNS_ROOT --table {2,3,4,5,E1,G} [--out table.md]

A run lives in RUNS_ROOT/<dataset>/<variant>/<scene>/. Each cell is the mean over the scenes that have the value.
When some scenes lack it, the count follows in brackets (n of N, N = the scenes of that dataset found in any
variant, or the fixed scene list of the table).
Sources per run: metrics.json of the last evaluation, scores.json (score_renders.py), pseudo_gt/metrics.json
(pseudo_gt.py), haze_held/haze.json (haze.py), and the wall time from config.yaml to ckpt.pt ("min": the training
itself with its mid-run evaluation and Ref-IDU rounds, without the tracer build and the final evaluation).
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from vitro import HelpFormatter

SYNTHETIC = [  # header, source, key, scale, decimals
    ("CD-L1", "metrics", "surface_chamfer", 1, 4),  # the sum of the two mean distances (vitro.metrics.chamfer)
    ("F1", "metrics", "surface_chamfer_f1", 1, 3),
]
OBJECT_GAIN = ("PSNR_obj", "scores", "psnr_objgain_container", 1, 2)
CONTROLLED = [
    ("CD (mm)", "pseudo_gt", "chamfer", 100, 2),  # their mean (pseudo_gt.py), controlled scenes are in decimetres
    ("F1@5mm", "pseudo_gt", "fscore@0.05", 1, 3),
]
HAZE = ("haze", "haze", None, 1, 3)
# fmt: off
TWO_PER_SHAPE = ["Blob-BlueHeadCentipede", "Blob-FishingSpider", "Cube-AmurCatfish", "Cube-GrassPuffer",
                 "Cylinder-AlaskanPinkShrimp", "Cylinder-BiwaMasuSalmon", "Sphere-AppleMoss", "Sphere-CamelliaSasanqua"]

ALL_SYNTHETIC = sorted(p.stem for p in (Path(__file__).parents[2] / "datagen/specs/synthetic").glob("*.json"))

# table: (groups: [(title, dataset, columns[, scenes])], rows: [(label, variant per group)])
TABLES = {
    "2": (
        [("Synthetic", "synthetic", SYNTHETIC + [
            ("PSNR_refr", "scores", "mean_psnr_container", 1, 2),
            ("SSIM_refr", "scores", "mean_ssim_container", 1, 4),
            ("LPIPS_refr", "scores", "mean_lpips_container", 1, 4),
            OBJECT_GAIN,
            ("SSIM_obj", "scores", "ssim_objgain_container", 1, 4),
            ("LPIPS_obj", "scores", "lpips_objgain_container", 1, 4),
            ("min", "minutes", None, 1, 0),
            ("FPS", "metrics", "fps", 1, 1),
        ], ALL_SYNTHETIC)],
        [("RVH + color", ["rvh_color"]), ("VITRO", ["system"])],
    ),
    "3": (
        [("Controlled", "controlled", CONTROLLED + [
            ("PSNR_obj", "pseudo_gt", "mean_psnr_obj_gain", 1, 2),
            ("SSIM_obj", "pseudo_gt", "mean_ssim_obj_gain", 1, 3),
            ("LPIPS_obj", "pseudo_gt", "mean_lpips_obj_gain", 1, 3),
            HAZE,
        ])],
        [("3DGRT", ["3dgrt"]), ("RVH + color", ["rvh_color"]), ("VITRO w/o priors", ["system"]),
         ("+RVH", ["rvh"]), ("VITRO", ["full"])],
    ),
    "4": (
        [(title, dataset, [("PSNR_refr", "metrics", "mean_psnr_container", 1, 2), HAZE])
         for title, dataset in (("ReNeuS-Real", "wild_reneus"), ("Specimen jars", "wild"))],
        [("VITRO w/o priors", ["system", "system"]), ("VITRO", ["full", "full"])],
    ),
    "5": (
        [("Synthetic, upper 60 views", "synthetic_up60", SYNTHETIC + [OBJECT_GAIN, HAZE])],
        [("3DGRT", ["3dgrt"]), ("+ refraction system", ["system"]), ("+ RVH", ["rvh"]), ("+ Ref-IDU", ["full"])],
    ),
    "E1": (
        [("Synthetic", "synthetic", SYNTHETIC + [
            ("PSNR_refr", "scores", "mean_psnr_container", 1, 2),
            ("PSNR_obj gain", "scores", "psnr_objgain_container", 1, 2),
            ("PSNR_obj none", "scores", "psnr_obj_container", 1, 2),
        ], TWO_PER_SHAPE)],
        [("Nothing removed", ["system"]), ("Medium", ["no_medium"]), ("Fresnel reflection", ["no_fresnel"]),
         ("Total internal reflection", ["no_tir"])],
    ),
    "G": (
        [("Synthetic", "synthetic_up60", SYNTHETIC + [OBJECT_GAIN, HAZE]),
         ("Controlled", "controlled", CONTROLLED + [("PSNR_obj", "pseudo_gt", "mean_psnr_obj_gain", 1, 2), HAZE])],
        [("+RVH", ["rvh", "rvh"]), ("VITRO", ["full", "full"]),
         ("Ref-IDU without rejection", ["full_noreject", "full_noreject"]),
         ("Ref-IDU without references", ["full_noref", "full_noref"])],
    ),
}
# fmt: on


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def value(run: Path, source: str, key: str | None) -> float | None:
    if source == "metrics":
        data = read_json(run / "metrics.json")
    elif source == "scores":
        data = read_json(run / "scores.json")
    elif source == "pseudo_gt":
        data = read_json(run / "pseudo_gt" / "metrics.json")
    elif source == "haze":
        scores = read_json(run / "haze_held" / "haze.json")
        return mean(scores) if scores else None
    else:  # minutes
        start, end = run / "config.yaml", run / "ckpt.pt"
        return (end.stat().st_mtime - start.stat().st_mtime) / 60 if start.exists() and end.exists() else None
    v = (data or {}).get(key)
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


def table(runs_root: Path, name: str) -> str:
    groups, rows = TABLES[name]
    header = ["Method"] + [f"{g[0]} {c[0]}" if len(groups) > 1 else c[0] for g in groups for c in g[2]]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for label, variants in rows:
        cells = [label]
        for (_, dataset, columns, *only), variant in zip(groups, variants):
            scenes = only[0] if only else sorted({p.name for p in (runs_root / dataset).glob("*/*") if p.is_dir()})
            for _, source, key, scale, decimals in columns:
                values = [v for s in scenes if (v := value(runs_root / dataset / variant / s, source, key)) is not None]
                text = f"{mean(values) * scale:.{decimals}f}" if values else "--"
                cells.append(text + (f" ({len(values)}/{len(scenes)})" if values and len(values) < len(scenes) else ""))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("runs_root", type=Path)
    parser.add_argument("--table", choices=list(TABLES), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = table(args.runs_root, args.table)
    print(text, end="")
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
