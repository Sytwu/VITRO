"""Render synthetic vitro scenes from datagen specs with Blender.

    python datagen/generate.py datagen/specs/example.json --out data/my_synthetic --samples 128 --res 400

Each spec becomes OUT/<name>/, a `vitro-scene/1` scene: 200 renders split train/val/test 8:1:1, object-only renders
and container mattes of the test views, container.ply, object.ply, env.exr (background_color for a constant
environment) and 400 video cameras. One Blender 5.1 process per scene renders with Cycles on OptiX, else CUDA, else
the CPU. Objects and HDRIs named by asset id come from
`bash download.sh datagen_assets`. An existing OUT/<name> is skipped, never replaced.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import spec as datagen
from vitro import HelpFormatter
from vitro.scene import update_scene

HERE = Path(__file__).resolve().parent
PAPER_BLENDER = (5, 1, 2)  # rendered the released synthetic scenes


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def asset_problems(spec: datagen.Spec, assets: Path) -> list[str]:
    """Missing or altered asset files of a spec, each with what to do about it."""
    problems = []
    for ref, kind in ((spec.object, "objects"), (spec.environment, "hdris")):
        if not isinstance(ref, str):
            continue  # constant colour environment
        path = datagen.asset_file(ref, kind, assets, spec.root)
        entry = datagen.CATALOGUE[kind].get(ref)
        if not path.is_file():
            fix = f"bash download.sh datagen_assets/{Path(entry['file']).with_suffix('')}" if entry else "fix the path"
            problems.append(f"{spec.name}: missing {path}: {fix}")
        elif entry and sha256(path) != entry["sha256"]:
            problems.append(f"{spec.name}: {path} differs from datagen/assets.json (sha256): download it again")
    return problems


def blender_env() -> dict:
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)  # host libraries (TBB) break Blender's bundled ones
    return env


def find_blender(binary: str | None) -> str:
    binary = binary or os.environ.get("BLENDER") or shutil.which("blender")
    if not binary:
        raise SystemExit("Blender not found: pass --blender, set $BLENDER or put blender on PATH (Blender 5.1.2)")
    if not shutil.which(binary):
        raise SystemExit(f"{binary}: no such program (--blender or $BLENDER must name the blender binary)")
    out = subprocess.run([binary, "--version"], env=blender_env(), capture_output=True, text=True).stdout
    found = re.search(r"Blender (\d+)\.(\d+)\.(\d+)", out)
    version = tuple(int(x) for x in found.groups()) if found else None
    if not version or version[:2] != PAPER_BLENDER[:2]:
        raise SystemExit(
            f"{binary}: need Blender 5.1.x, found {'.'.join(map(str, version)) if version else 'no version'}"
        )
    if version != PAPER_BLENDER:
        print(f"warning: Blender {'.'.join(map(str, version))}, but the released scenes were rendered with 5.1.2")
    return binary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("specs", nargs="+", type=Path, help="datagen spec files (vitro-datagen/1)")
    parser.add_argument("--out", type=Path, required=True, help="directory that receives one scene per spec")
    parser.add_argument(
        "--assets",
        type=Path,
        default=HERE.parent / "data" / "datagen_assets",
        help="downloaded datagen assets (default: data/datagen_assets of the repo)",
    )
    parser.add_argument("--samples", type=int, default=512, help="Cycles samples per pixel")
    parser.add_argument("--res", type=int, default=800, help="square image size in pixels")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu", help="what Cycles renders on")
    parser.add_argument(
        "--poses-only",
        action="store_true",
        help="write scene.json and the meshes, render nothing (delete the scene before a full render)",
    )
    parser.add_argument("--blender", help="Blender binary (default: $BLENDER, else blender on PATH)")
    args = parser.parse_args()

    specs = [(path, datagen.load(path)) for path in args.specs]
    problems = [p for _, spec in specs for p in asset_problems(spec, args.assets)]
    if problems:
        raise SystemExit("\n".join(problems))
    blender = find_blender(args.blender)
    for path, spec in specs:
        final, tmp = args.out / spec.name, args.out / f"{spec.name}.tmp"
        if final.exists():
            print(f"{final} exists: skipped")
            continue
        shutil.rmtree(tmp, ignore_errors=True)
        command = [
            blender,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            str(HERE / "blender_main.py"),
            "--",
            "--spec",
            str(path.resolve()),
            "--assets",
            str(args.assets.resolve()),
            "--out",
            str(tmp),
            "--samples",
            str(args.samples),
            "--res",
            str(args.res),
            "--device",
            args.device,
        ]
        if args.poses_only:
            command.append("--poses-only")
        print(f"[{spec.name}] {' '.join(command)}", flush=True)
        if subprocess.run(command, env=blender_env()).returncode != 0:
            raise SystemExit(f"{spec.name}: Blender failed, partial output in {tmp}")
        update_scene(tmp, {})  # written by Blender's Python, which cannot import vitro: saved again in its layout
        tmp.rename(final)
        print(f"[{spec.name}] -> {final}")


if __name__ == "__main__":
    main()
