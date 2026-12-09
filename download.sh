#!/bin/bash
# Download the VITRO dataset, whole or in parts. Every scene (and every datagen asset) is one tar archive.
#
#   bash download.sh                       synthetic, controlled and wild
#   bash download.sh controlled synthetic/Cube-GrassPuffer datagen_assets/objects/fish/grass_puffer
#   bash download.sh all                   every subset, capture_example and datagen_assets too
#   bash download.sh --list                subsets, their sizes and scenes
#   options: --dir DIR (default ./data), --keep (keep the archives in DIR/.download), -j N (N archives at once, default 4)
#
# Each archive is checked against SHA256SUMS. Interrupted downloads resume, and units already extracted are skipped,
# so the command can simply be repeated. Extracted data is never deleted.
# Access: if the dataset is gated or mirrored privately, log in with `hf auth login` or export HF_TOKEN.
set -euo pipefail

# The dataset lives in a Hugging Face dataset repo (export VITRO_HF_REPO to use another).
REPO=${VITRO_HF_REPO:-Sytwu/VITRO}
BASE_URL=${VITRO_BASE_URL:-https://huggingface.co/datasets/$REPO/resolve/main}  # VITRO_BASE_URL: a mirror

SUBSETS="synthetic         32 scenes  6.7 GB  Blender renders with ground-truth meshes
controlled         7 scenes  2.6 GB  LEGO models in glass tanks and jars, each with clean/ (without container, the pseudo ground truth)
wild               3 scenes  0.2 GB  specimen jars
wild_reneus        8 scenes   42 MB  our additions to the real scenes of ReNeuS (ReNeuS's non-commercial terms)
datagen_assets    40 assets  1.6 GB  objects and HDRIs of the synthetic data engine
capture_example    1 scene   36 MB  80 raw photos of the seahorse jar, the example of tools/prepare_capture.sh"

usage() { sed -n '2,12s/^# \{0,1\}//p' "$0"; exit "${1:-0}"; }

DIR=data KEEP=0 LIST=0 JOBS=4 UNITS=()
while [ $# -gt 0 ]; do
  case $1 in
    --dir) DIR=${2:?--dir needs a directory}; shift ;;
    --keep) KEEP=1 ;;
    -j) JOBS=${2:?-j needs a number}; [[ $JOBS =~ ^[1-9][0-9]*$ ]] || usage 2; shift ;;
    --list) LIST=1 ;;
    -h | --help) usage ;;
    -*) echo "unknown option $1" >&2; usage 2 ;;
    *) UNITS+=("${1%/}") ;;
  esac
  shift
done
[ ${#UNITS[@]} -gt 0 ] || UNITS=(synthetic controlled wild)
[ "${UNITS[*]}" != all ] || UNITS=(synthetic controlled wild wild_reneus capture_example datagen_assets)

TOKEN=${HF_TOKEN:-}
TOKEN_FILE=${HF_TOKEN_PATH:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/token}
[ -n "$TOKEN" ] || { [ -r "$TOKEN_FILE" ] && TOKEN=$(tr -d '[:space:]' < "$TOKEN_FILE") || true; }
# the token goes to curl through stdin, not the command line, so other users cannot read it with ps
# (curl drops the header when redirected to another host), and only to huggingface.co, not to a custom VITRO_BASE_URL
hf_curl() {
  if [ -n "$TOKEN" ] && [[ $BASE_URL == https://huggingface.co/* ]]; then printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" | curl -K - "$@"; else curl "$@"; fi
}

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

mkdir -p "$DIR/.download"
SUMS=$DIR/.download/SHA256SUMS
code=$(hf_curl -sSL -w '%{http_code}' -o "$SUMS" "$BASE_URL/SHA256SUMS") || code=fail
if [ $LIST = 1 ] && [ "$code" != 200 ] && [ "$code" != 000 ]; then echo "$SUBSETS"; exit 0; fi  # offline or no access
case $code in
  200 | 000) ;;  # 000: a file:// mirror
  401 | 403 | 404)
    echo "Cannot read $BASE_URL (HTTP $code). If the dataset is gated, run \`hf auth login\` (or export HF_TOKEN)," >&2
    echo "make sure your account has accepted its terms on $REPO, and that VITRO_HF_REPO names the right repo." >&2
    exit 1 ;;
  *) echo "cannot fetch $BASE_URL/SHA256SUMS ($code)" >&2; exit 1 ;;
esac

if [ $LIST = 1 ]; then
  while read -r subset rest; do
    echo "$subset  $rest"
    awk -v s="$subset/" 'index($2, s) == 1 { n = substr($2, length(s) + 1); sub(/\.tar$/, "", n); line = line n " " }
      END { if (line) print line }' "$SUMS" | fold -s -w 100 | sed 's/^/    /'
  done <<< "$SUBSETS"
  exit 0
fi

extracted() {  # unit: true if its content is already in DIR
  local unit=$DIR/$1 file
  [ -e "$unit/scene.json" ] || [ -e "$unit/overlay.json" ] || [ -d "$unit/photos" ] && return 0
  for file in "$unit".*; do [ -f "$file" ] && return 0; done
  return 1
}

fetch() {  # sha path: download (resuming), verify, retry once from scratch
  local sha=$1 path=$2 archive=$DIR/.download/$2
  mkdir -p "$(dirname "$archive")"
  [ -f "$archive" ] && [ "$(sha256 "$archive")" = "$sha" ] && return 0
  hf_curl -fsSL -C - -o "$archive" "$BASE_URL/$path" || true
  [ -f "$archive" ] && [ "$(sha256 "$archive")" = "$sha" ] && return 0
  echo "$path: incomplete or damaged, downloading again" >&2
  rm -f "$archive"
  hf_curl -fsSL -o "$archive" "$BASE_URL/$path" || { echo "$path: download failed" >&2; return 1; }
  [ "$(sha256 "$archive")" = "$sha" ] || { echo "$path: checksum mismatch" >&2; return 1; }
}

unit_get() {  # sha path: fetch, unpack aside, then move into place whole (an interrupted unpacking leaves no half unit)
  local sha=$1 path=$2 unit=${2%.tar} stage item
  if extracted "$unit"; then echo "$unit: already there"; return 0; fi
  fetch "$sha" "$path" || return 1
  stage=$DIR/.download/unpacking/${unit//\//_}
  rm -rf "$stage" && mkdir -p "$stage" "$(dirname "$DIR/$unit")"
  [ ! -e "$DIR/$unit" ] || { echo "$DIR/$unit exists but is incomplete: delete it and run again" >&2; return 1; }
  tar -xf "$DIR/.download/$path" -C "$stage"
  for item in "$stage/$unit" "$stage/$unit".*; do [ -e "$item" ] && mv "$item" "$(dirname "$DIR/$unit")/"; done
  # what is left: ATTRIBUTION.md and the licences. Moved file by file (rename is atomic): parallel units share them
  (cd "$stage" && find . -type f) | while read -r item; do
    mkdir -p "$DIR/$(dirname "$item")" && mv -f "$stage/$item" "$DIR/$item"
  done
  rm -rf "$stage"
  [ $KEEP = 1 ] || rm -f "$DIR/.download/$path"
  echo "$unit"
}

todo=
for want in "${UNITS[@]}"; do
  lines=$(awk -v u="$want" '$2 == u ".tar" || index($2, u "/") == 1' "$SUMS")
  [ -n "$lines" ] || { echo "unknown subset or scene: $want (see bash download.sh --list)" >&2; exit 1; }
  todo+=$lines$'\n'
done

todo=$(printf '%s' "$todo" | awk 'NF && !seen[$2]++')  # a unit named twice (synthetic synthetic/A) runs once
trap 'trap - INT TERM; kill 0' INT TERM  # Ctrl-C also stops the background downloads
# JOBS archives at a time: on a network disk, downloading, checking and unpacking one by one leaves it mostly idle
running=0 failed=0
while read -r sha path; do
  [ -n "$path" ] || continue
  unit_get "$sha" "$path" &
  running=$((running + 1))
  if [ $running -ge "$JOBS" ]; then wait -n || failed=1; running=$((running - 1)); fi
done <<< "$todo"
while [ $running -gt 0 ]; do wait -n || failed=1; running=$((running - 1)); done
find "$DIR/.download" -mindepth 1 -type d -empty -delete 2>/dev/null || true
[ $failed = 0 ] || { echo "some archives failed: run the same command again to retry them" >&2; exit 1; }

for want in "${UNITS[@]}"; do
  if [ "${want%%/*}" = wild_reneus ]; then
    echo "wild_reneus holds only our additions. Download the ReNeuS dataset (real scenes) from"
    echo "  https://github.com/hirotong/ReNeuS, then add its images to the same folders with"
    echo "  python tools/reneus_to_scene.py <release>/real $DIR/wild_reneus"
    break
  fi
done
