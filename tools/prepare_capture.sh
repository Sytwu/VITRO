#!/bin/bash
# Make a scene of your own photos, ready to train on: COLMAP, SAM3 masks, container, hull, video cameras.
#
#   bash tools/prepare_capture.sh PHOTOS SCENE --container "clear glass jar" --object "seahorse" --ior 1.36
#                                  [--preset jar] [--shape mesh] [--downscale 2] [--from STEP]
#   steps: scene container_masks fit object_masks hull video check
#
# A step whose output already exists is skipped, so a repeated call continues where it stopped. The masks need a
# human look: after the run, check the overlays and delete the wrong masks, then repeat with --from fit (or
# --from hull): that step and all after it run again. Needs bash install.sh --prep. Walkthrough: docs/capture.md
set -euo pipefail

usage() { sed -n '2,9s/^# \{0,1\}//p' "$0"; exit "${1:-0}"; }
PRESET=controlled SHAPE=mesh DOWNSCALE=2 FROM="" PHOTOS="" SCENE="" CONTAINER="" OBJECT="" IOR=""
while [ $# -gt 0 ]; do
  case $1 in
    --container) CONTAINER=${2:?--container needs a prompt}; shift ;;
    --object) OBJECT=${2:?--object needs a prompt}; shift ;;
    --ior) IOR=${2:?--ior needs a number}; shift ;;
    --preset) PRESET=${2:?--preset needs a name}; shift ;;
    --shape) SHAPE=${2:?--shape needs a name}; shift ;;
    --downscale) DOWNSCALE=${2:?--downscale needs a number}; shift ;;
    --from) FROM=${2:?--from needs a step}; shift ;;
    -h | --help) usage ;;
    -*) echo "unknown option $1" >&2; usage 2 ;;
    *) if [ -z "$PHOTOS" ]; then PHOTOS=$1; else SCENE=$1; fi ;;
  esac
  shift
done
[ -n "$SCENE" ] && [ -n "$CONTAINER" ] && [ -n "$OBJECT" ] && [ -n "$IOR" ] || { echo "PHOTOS, SCENE, --container, --object and --ior are needed" >&2; usage 2; }
STEPS=(scene container_masks fit object_masks hull video check)
[ -z "$FROM" ] || [[ " ${STEPS[*]} " == *" $FROM "* ]] || { echo "unknown step $FROM (${STEPS[*]})" >&2; exit 2; }

REDO=1 && [ -z "$FROM" ] || REDO=0  # with --from: the steps before it count as done, the others run again
step() {  # name done-test command...: skip if the test holds (not from --from on)
  local name=$1 test=$2; shift 2
  [ "$name" != "$FROM" ] || REDO=1
  [ $REDO = 1 ] || return 0
  if [ -z "$FROM" ] && eval "$test"; then echo "== $name: done"; return 0; fi
  echo "== $name: $*"; "$@"
}

step scene '[ -e "$SCENE/scene.json" ]' python tools/capture_to_scene.py "$PHOTOS" "$SCENE" --downscale "$DOWNSCALE"
step container_masks '[ -d "$SCENE/masks/container" ]' python tools/sam_masks.py "$SCENE" --prompt "$CONTAINER" --name container --overlays
step fit '[ -e "$SCENE/container.ply" ]' python tools/fit_container.py "$SCENE" --shape "$SHAPE" --ior "$IOR" ${FROM:+--force}
step object_masks '[ -d "$SCENE/masks/object" ]' python tools/sam_masks.py "$SCENE" --prompt "$OBJECT" --overlays
step hull '[ -e "$SCENE/hull_train.ply" ]' python tools/carve_hull.py "$SCENE" --preset "$PRESET"
step video 'grep -q "\"video\"" "$SCENE/scene.json"' python tools/camera_path.py "$SCENE" --fit 800 ${FROM:+--force}
step check false python tools/check_scene.py "$SCENE"

echo "Look at $SCENE/masks/container_overlay/ and $SCENE/masks/object_overlay/. If masks are wrong, delete them in"
echo "$SCENE/masks/container/ or masks/object/ and run again with --from fit (container) or --from hull (object)."
