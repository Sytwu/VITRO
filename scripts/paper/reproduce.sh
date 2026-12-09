#!/bin/bash
# Reproduce one table of the paper from the released data: train every run it needs, score the runs, print the table.
#
#   bash scripts/paper/reproduce.sh {table2|table3|table4|table5|suppE1|suppG} [--data DIR] [--runs DIR] [--partial]
#                                    defaults: --data data, --runs runs/paper. --partial: table2 over the scenes present
#
# Runs go to RUNS/<dataset>/<variant>/<scene>/ and are shared between tables. A finished step is skipped, so an
# interrupted call can simply be repeated (a run cut short trains again from scratch). Data needed (bash download.sh):
#   table2, suppE1: synthetic          table3: controlled          table5: synthetic
#   table4: wild wild_reneus, plus the ReNeuS release converted into the same DATA/wild_reneus folders
#   suppG: synthetic controlled
# Rows of recipe=full (table3, table4, table5, suppG) need bash install.sh --idu and the FLUX.2 / SAM3 licences.
# Everything runs one after the other on the visible GPU: a whole table takes from hours to days.
set -euo pipefail

usage() { sed -n '2,14s/^# \{0,1\}//p' "$0"; exit "${1:-0}"; }
TABLE="" DATA=data RUNS=runs/paper PARTIAL=0
while [ $# -gt 0 ]; do
  case $1 in
    --data) DATA=${2:?--data needs a directory}; shift ;;
    --runs) RUNS=${2:?--runs needs a directory}; shift ;;
    --partial) PARTIAL=1 ;;
    -h | --help) usage ;;
    -*) echo "unknown option $1" >&2; usage 2 ;;
    *) TABLE=$1 ;;
  esac
  shift
done
[ -n "$TABLE" ] || usage 2
DATA=$(realpath -m "$DATA") RUNS=$(realpath -m "$RUNS")  # given from the caller's directory
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

CONTROLLED=(Burj-Al-Arab Eiffel-Tower Elizabeth-Tower House-Z61692 Leaning-Tower-of-Pisa Pirate-Ship Statue-of-Liberty)
WILD=(AcipenserSinensis HippocampusTrimaculatus MetanephropsThomsoni)
RENEUS=(sample01 sample03 sample04 sample05 sample06 sample07 sample08 sample09)
UP60=(Blob-BlueHeadCentipede Cube-AmurCatfish Cylinder-AlaskanPinkShrimp Sphere-AppleMoss)
TWO_PER_SHAPE=(Blob-BlueHeadCentipede Blob-FishingSpider Cube-AmurCatfish Cube-GrassPuffer
               Cylinder-AlaskanPinkShrimp Cylinder-BiwaMasuSalmon Sphere-AppleMoss Sphere-CamelliaSasanqua)

scene_dir() {  # dataset scene: the scene a run of that dataset trains on
  echo "$DATA/${1%_up60}/$2"
}

need() {  # subset scenes...: stop before any training if a scene is missing, saying how to get it
  local subset=$1 scene absent=()
  shift
  for scene in "$@"; do
    [ -f "$DATA/$subset/$scene/scene.json" ] && { [ "$subset" != controlled ] || [ -f "$DATA/$subset/$scene/clean/scene.json" ]; } ||
      absent+=("$scene")
  done
  [ ${#absent[@]} -gt 0 ] || return 0
  if [ "$subset" = wild_reneus ]; then
    echo "missing ${absent[*]} in $DATA/wild_reneus: bash download.sh wild_reneus --dir $DATA, then python tools/reneus_to_scene.py" \
      "<ReNeuS release>/real $DATA/wild_reneus" >&2
  elif [ ${#absent[@]} -eq $# ]; then
    echo "missing $subset: bash download.sh $subset --dir $DATA" >&2
  else
    for scene in "${absent[@]}"; do echo "missing $DATA/$subset/$scene: bash download.sh $subset/$scene --dir $DATA" >&2; done
  fi
  exit 1
}

train() {  # dataset variant scene [key=value ...]
  local dataset=$1 variant=$2 scene=$3 dir out
  shift 3
  dir=$(scene_dir "$dataset" "$scene")
  out=$RUNS/$dataset/$variant/$scene
  [ "${dataset#*_}" = up60 ] && set -- train.split=train_up60 "$@"
  if [ "$variant" = rvh_color ] && [ ! -f "$out/point_cloud.ply" ]; then
    python scripts/paper/rvh_color.py "$dir/hull_train.ply" "$out"
  fi
  [ -f "$out/ckpt.pt" ] || python train.py data="$DATA" scene="${dataset%_up60}/$scene" out="$out" "$@"
}

score() {  # dataset variant scene: refracted view and extracted object of a synthetic run
  local out=$RUNS/$1/$2/$3
  [ -f "$out/scores.json" ] || python scripts/paper/score_renders.py "$(scene_dir "$1" "$3")" --run "$out"
}

haze() {  # dataset variant scene [--hull PATH]
  local out=$RUNS/$1/$2/$3
  shift 3
  [ -f "$out/haze_held/haze.json" ] || python scripts/paper/haze.py "$out/ckpt.pt" "$@"
}

pseudo_gt() {  # variant scene: geometry and extracted object of a controlled run against the pseudo ground truth
  local out=$RUNS/controlled/$1/$2
  bash scripts/eval_pseudo_gt.sh "$out" "$DATA/controlled/$2/clean"
}

recipe() {  # variant: the recipe and overrides behind it
  case $1 in
    no_medium) echo recipe=system medium.enabled=false ;;
    no_fresnel) echo recipe=system refraction.reflection=false ;;
    no_tir) echo recipe=system refraction.total_internal_reflection=false ;;
    full_noref) echo recipe=full refidu.ref_photos=0 ;;
    full_noreject) echo recipe=full refidu.keep_inside=0 ;;
    *) echo "recipe=$1" ;;
  esac
}

synthetic() {  # dataset "variants" scenes...: train, score, and (with haze) measure the haze
  local dataset=$1 variants=$2 with_haze=$3 variant scene
  shift 3
  for scene in "$@"; do
    for variant in $variants; do
      # shellcheck disable=SC2046
      train "$dataset" "$variant" "$scene" $(recipe "$variant")
      score "$dataset" "$variant" "$scene"
      [ "$with_haze" = no ] || haze "$dataset" "$variant" "$scene"
    done
  done
}

controlled() {  # "variants"
  local variant scene
  for scene in "${CONTROLLED[@]}"; do
    for variant in $1; do
      # shellcheck disable=SC2046
      train controlled "$variant" "$scene" $(recipe "$variant")
      pseudo_gt "$variant" "$scene"
      case $variant in
        system | 3dgrt) haze controlled "$variant" "$scene" --hull "$DATA/controlled/$scene/hull_capture.ply" ;;
        rvh_color) ;;
        *) haze controlled "$variant" "$scene" ;;
      esac
    done
  done
}

case $TABLE in
  table2)
    SYNTHETIC=($(basename -a -s .json datagen/specs/synthetic/*.json))
    if [ $PARTIAL = 1 ]; then
      SYNTHETIC=($(for s in "${SYNTHETIC[@]}"; do [ ! -f "$DATA/synthetic/$s/scene.json" ] || echo "$s"; done))  # not &&: set -e
      [ ${#SYNTHETIC[@]} -gt 0 ] || { echo "no synthetic scene in $DATA" >&2; exit 1; }
    else
      need synthetic "${SYNTHETIC[@]}"  # Table 2 is the mean over all 32 scenes
    fi
    synthetic synthetic "system rvh_color" no "${SYNTHETIC[@]}"
    python scripts/paper/collect.py "$RUNS" --table 2 ;;
  table3)
    need controlled "${CONTROLLED[@]}"
    controlled "3dgrt system rvh full rvh_color"
    python scripts/paper/collect.py "$RUNS" --table 3 ;;
  table4)
    need wild "${WILD[@]}"
    need wild_reneus "${RENEUS[@]}"
    for scene in "${WILD[@]}"; do for variant in system full; do
      train wild $variant "$scene" recipe=$variant
      haze wild $variant "$scene"
    done; done
    for scene in "${RENEUS[@]}"; do for variant in system full; do
      train wild_reneus $variant "$scene" recipe=$variant
      haze wild_reneus $variant "$scene"
    done; done
    python scripts/paper/collect.py "$RUNS" --table 4 ;;
  table5)
    need synthetic "${UP60[@]}"
    synthetic synthetic_up60 "3dgrt system rvh full" yes "${UP60[@]}"
    python scripts/paper/collect.py "$RUNS" --table 5 ;;
  suppE1)
    need synthetic "${TWO_PER_SHAPE[@]}"
    synthetic synthetic "system no_medium no_fresnel no_tir" no "${TWO_PER_SHAPE[@]}"
    python scripts/paper/collect.py "$RUNS" --table E1 ;;
  suppG)
    need synthetic "${UP60[@]}"
    need controlled "${CONTROLLED[@]}"
    synthetic synthetic_up60 "rvh full full_noreject full_noref" yes "${UP60[@]}"
    controlled "rvh full full_noreject full_noref"
    python scripts/paper/collect.py "$RUNS" --table G ;;
  *) echo "unknown table $TABLE" >&2; usage 2 ;;
esac
