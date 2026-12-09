#!/bin/bash
# Score a run trained on a Controlled scene against its pseudo ground truth (the object captured without container):
# extract the object mesh, compare geometry and images with scripts/paper/pseudo_gt.py, and rebuild report.html.
#
#   bash scripts/eval_pseudo_gt.sh RUN [CLEAN_SCENE]
#                                   RUN: a run directory (ckpt.pt, config.yaml). CLEAN_SCENE: default <data>/<scene>/clean
#
# Writes RUN/object.ply and RUN/pseudo_gt/metrics.json. A step whose output exists is skipped.
set -euo pipefail

usage() { sed -n '2,8s/^# \{0,1\}//p' "$0"; exit "${1:-0}"; }
case ${1:-} in -h | --help) usage ;; "") usage 2 ;; esac
RUN=${1%/}
[ -f "$RUN/ckpt.pt" ] && [ -f "$RUN/config.yaml" ] || { echo "$RUN has no ckpt.pt and config.yaml" >&2; exit 1; }
CLEAN=${2:-$(python -c "
import sys
from omegaconf import OmegaConf
from vitro.config import rename_scene
c = OmegaConf.load(sys.argv[1] + '/config.yaml')
print(f'{c.data}/{rename_scene(c.scene)}/clean')" "$RUN")}
[ -f "$CLEAN/scene.json" ] || { echo "$CLEAN has no scene.json: not a Controlled scene with clean/ (bash download.sh controlled)" >&2; exit 1; }

[ -f "$RUN/object.ply" ] || python tools/extract_mesh.py "$RUN/ckpt.pt"
[ -f "$RUN/pseudo_gt/metrics.json" ] || python scripts/paper/pseudo_gt.py "$RUN/ckpt.pt" "$CLEAN" --out "$RUN/pseudo_gt"
python -m vitro.report "$RUN"
