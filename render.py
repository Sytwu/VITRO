"""Render and score the test frames of a checkpoint, and write its report (and video).

    python render.py <ckpt> [--out DIR] [--scene DIR] [key=value ...]

Writes the run layout into --out (default: <checkpoint folder>/rerender, never the run itself): metrics.json,
renders/{in_container,extracted}/, report.html (output.report) and renders/video/ (output.video). The key=value pairs override the checkpoint's
config, e.g. output.video=true or refraction.ior=1.5.
"""

import argparse
import shutil
import warnings
from pathlib import Path

from vitro import HelpFormatter, report
from vitro.evaluate import evaluate, render_videos
from vitro.model import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("overrides", nargs="*", help="key=value over the checkpoint's config")
    parser.add_argument("--out", help="output directory (default: <checkpoint folder>/rerender)")
    parser.add_argument("--scene", help="scene directory, in place of the one stored in the checkpoint")
    args = parser.parse_intermixed_args()

    model, conf, _ = load_model(args.checkpoint, args.overrides, scene=args.scene)
    out = Path(args.out or Path(args.checkpoint).parent / "rerender")
    results = evaluate(model, out)
    for name, value in results.items():
        print(f"{name:32s} {value:.4f}")
    if conf.output.video:
        if shutil.which("ffmpeg"):
            render_videos(model, out)
        else:
            warnings.warn("ffmpeg not found: no video rendered")
    if conf.output.report:
        report.write(model, out)


if __name__ == "__main__":
    main()
