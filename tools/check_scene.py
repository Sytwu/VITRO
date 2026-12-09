"""Show what a scene has of what training and evaluation read, and the command that makes what is missing.

    python tools/check_scene.py SCENE

prints one line per part of the scene.
"""

import argparse

from vitro import HelpFormatter
from vitro.scene import CONTAINER_MISSING, load_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("scene", help="scene directory")
    root = parser.parse_args().scene
    try:
        scene = load_scene(root)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"not a usable scene yet: {error}") from None

    def frames(split: str) -> list:
        return scene.splits[split].frames if split in scene.splits else []

    train = frames("train")
    hulls = [f"hull_{name}.ply (margin {s.hull_margin})" for name, s in scene.splits.items() if s.hull]
    hulls += ["hull_capture.ply"] if scene.capture_hull else []
    object_masks = sum(scene.mask("object", f.name) is not None for f in train)
    rows = [  # (what, present, detail if present, how to make it if not)
        ("splits", True, ", ".join(f"{name} {len(s.frames)}" for name, s in scene.splits.items()), ""),
        (
            "container",
            scene.container.exists(),
            f"container.ply ({'sphere' if scene.sphere else 'mesh'}), IOR {scene.ior}",
            CONTAINER_MISSING.format(root=root),
        ),
        ("background", True, "env.exr" if scene.env_map else f"colour {list(scene.env_color)}", ""),
        (
            "object masks",
            object_masks > 0,
            f"{object_masks} of {len(train)} train frames",
            f'python tools/sam_masks.py {root} --prompt "<the object>"',
        ),
        ("visual hull", bool(hulls), ", ".join(hulls), f"python tools/carve_hull.py {root}  (recipe=rvh|full)"),
        (
            "prompts",
            bool(scene.object_prompt and scene.container_prompt),
            f"{scene.object_prompt} / {scene.container_prompt}",
            'python tools/sam_masks.py SCENE --prompt "<object>" and --name container --prompt "<container>"',
        ),
        (
            "video cameras",
            "video" in scene.splits,
            f"{len(frames('video'))} frames",
            f"python tools/camera_path.py {root}",
        ),
        ("object mesh", scene.object_mesh is not None, "object.ply", "the chamfer metrics are skipped"),
        (
            "clean images",
            any(scene.clean_image(f.name) for f in frames("test")),
            "clean/",
            "the clean_* metrics are skipped",
        ),
        (
            "container matte",
            any(scene.mask("matte", f.name) for f in frames("test")),
            "masks/matte/",
            "the container region is the traced container",
        ),
        ("sparse points", (scene.root / "points3d.ply").exists(), "points3d.ply", "only recipe=pgt needs them"),
    ]
    for what, present, detail, missing in rows:
        print(f"{what:18s}{'ok' if present else '-':4s}{detail if present else missing}")


if __name__ == "__main__":
    main()
