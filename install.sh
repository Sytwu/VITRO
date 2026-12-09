#!/bin/bash
# Create the conda environment for VITRO: 3DGRUT's environment (CUDA toolkit, PyTorch, Kaolin, Slang) plus VITRO.
#
#   bash install.sh [ENV] [--prep] [--idu] [--all]        ENV defaults to vitro
#     --prep  data preparation from your own photos: COLMAP (pycolmap) and SAM3 masks
#     --idu   Ref-IDU, needed by recipe=full: FLUX.2 (diffusers) and SAM3
#     --all   both
#   CUDA_VERSION=12.4 bash install.sh                      default 12.8 (see 3DGRUT's README for the choices)
#
# Needs conda, uv (curl -LsSf https://astral.sh/uv/install.sh | sh), git, curl and wget on PATH. Running it again on
# an existing environment only installs what is missing.
set -eo pipefail  # no -u: conda's activation scripts read unset variables

ENV=vitro PREP=0 IDU=0
for arg in "$@"; do
  case $arg in
    --prep) PREP=1 ;;
    --idu) IDU=1 ;;
    --all) PREP=1 IDU=1 ;;
    -h | --help) sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 0 ;;
    -*) echo "unknown option $arg" >&2; exit 2 ;;
    *) [[ $arg =~ ^[A-Za-z0-9_.-]+$ ]] && { ENV=$arg; continue; }
       echo "not an environment name: $arg (usage: bash install.sh [ENV] [--prep] [--idu] [--all])" >&2; exit 2 ;;
  esac
done
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

command -v conda >/dev/null || { echo "conda not found on PATH" >&2; exit 1; }
command -v uv >/dev/null || { echo "uv not found on PATH: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
for tool in git curl wget; do
  command -v $tool >/dev/null || { echo "$tool not found on PATH (Ubuntu: sudo apt install git curl wget)" >&2; exit 1; }
done
# the tracer's PTX needs a driver at least as new as the toolkit; nvidia-smi prints the newest CUDA the driver runs
WANT=${CUDA_VERSION:-12.8}; case $WANT in 11) WANT=11.8 ;; 12) WANT=12.8 ;; 13) WANT=13.0 ;; esac; WANT=$(echo "$WANT" | cut -d. -f1,2)
case $WANT in 11.8 | 12.4 | 12.6 | 12.8 | 13.0) ;; *) echo "CUDA_VERSION=$CUDA_VERSION (from your environment?) is not one of 11.8 12.4 12.6 12.8 13.0: unset it or pick one" >&2; exit 2 ;; esac
case "$ROOT$(conda info --base)" in *' '*) echo "the VITRO checkout and conda must be in paths without spaces" >&2; exit 1 ;; esac
echo "Installing for CUDA $WANT"
HAVE=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1 || true)
if [ -n "$HAVE" ] && [ "$(printf '%s\n' "$WANT" "$HAVE" | sort -V | head -1)" != "$WANT" ]; then
  echo "WARNING: this driver runs CUDA $HAVE at most, older than CUDA $WANT: training would fail to load the tracer." >&2
  echo "  Update the driver, or install for an older CUDA, e.g. CUDA_VERSION=12.4 bash install.sh (driver 550+)." >&2
fi
UV_DIR=$(dirname "$(command -v uv)")  # kept on PATH below: activating the environment can drop it (uv in conda base)
git -C "$ROOT" submodule update --init --recursive

# conda-forge in place of Anaconda's default channels (as Miniforge has it): no channel terms of service to accept
export CONDA_DEFAULT_CHANNELS=https://conda.anaconda.org/conda-forge
eval "$(conda shell.bash hook)"
conda env list | awk -v e="$ENV" '$1 == e' | grep -q . || conda create --name "$ENV" -y python=3.11
# 3DGRUT installs gcc_linux-64 from conda-forge: add that channel for this environment only
conda activate "$ENV"
[ -z "${CUDA_FULL_VERSION:-}" ] || [ "${CUDA_FULL_VERSION%.*}" = "$WANT" ] || { echo "env $ENV was made for CUDA $CUDA_FULL_VERSION: use another name for CUDA $WANT" >&2; exit 1; }
printf 'channels:\n  - conda-forge\n' > "$CONDA_PREFIX/.condarc"
# the environment's CUDA toolkit, also when a shell profile exports CUDA_HOME for another one (builds and the tracer)
conda env config vars set "CUDA_HOME=$CONDA_PREFIX" >/dev/null
# a gcc the toolkit supports, inside the environment: 3DGRUT's script takes the gcc on PATH and would otherwise need the
# system's (or sudo apt for one, when the system's is too new for CUDA)
case $WANT in 11.*) GCC=11 ;; *) GCC=13 ;; esac
conda install -y "gcc=$GCC" "gxx=$GCC" "gcc_linux-64=$GCC" "gxx_linux-64=$GCC"  # the last two: an older run pinned them

cd "$ROOT/third_party/3dgrut"
# with the environment's bin first on PATH, for its gcc (activation leaves entries that came before conda's in front).
# Upstream's script runs under set -u, but conda reactivates the environment after each `conda install`, and the
# activation scripts of the compiler packages it installs read unset variables: run it without -u (the cuda_helper.sh
# it sources sets -u again, hence the set +u after that)
grep -qx 'set -euo pipefail' scripts/create_conda.sh || { echo "3DGRUT's create_conda.sh changed: update install.sh" >&2; exit 1; }
PATH=$CONDA_PREFIX/bin:$PATH bash -c "$(sed -e 's/^set -euo pipefail$/set -eo pipefail/' -e 's|^source $SCRIPT_DIR/cuda_helper.sh$|&; set +u|' \
  scripts/create_conda.sh)" scripts/create_conda.sh "$ENV"
conda deactivate  # and activate again, for the variables the script set in the environment (activating it while it
conda activate "$ENV"  # is active does not load them)
export PATH=$PATH:$UV_DIR
./install_env_uv.sh
cd "$ROOT"
python -m pip install -e ".[viewer,test]"

if [ $PREP = 1 ] || [ $IDU = 1 ]; then
  # SAM3 without its dependencies, which ask for an older numpy than 3DGRUT's. What it needs beyond them:
  python -m pip install --no-deps sam3==0.1.4 timm==1.0.30 ftfy==6.3.1 regex==2026.9.29 iopath==0.1.10 \
    portalocker==4.4.0 pycocotools==2.0.11 safetensors==0.8.0 psutil==7.2.2 huggingface_hub==1.33.0 \
    hf-xet==1.7.0 httpx==0.28.1 httpcore==1.0.9 h11==0.16.0 anyio==4.14.2
  # the package looks for its tokenizer's vocabulary next to itself but does not ship it
  ASSETS=$(python -c "import sam3, os; print(os.path.join(os.path.dirname(sam3.__path__[0]), 'assets'))")
  mkdir -p "$ASSETS"
  curl -fsSL -o "$ASSETS/bpe_simple_vocab_16e6.txt.gz" \
    https://raw.githubusercontent.com/facebookresearch/sam3/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/assets/bpe_simple_vocab_16e6.txt.gz
fi
if [ $PREP = 1 ]; then
  [[ ${CUDA_VERSION:-12} == 12* ]] || { echo "--prep needs CUDA 12" >&2; exit 1; }
  # COLMAP with CUDA 12. The toolkit pin keeps the CUDA runtime PyTorch was built for
  python -m pip install pycolmap-cuda12==4.2.1 "cuda-toolkit[cudart,curand]==${CUDA_VERSION:-12.8}.*"
fi
if [ $IDU = 1 ]; then
  python -m pip install diffusers==0.40.0 transformers==5.17.0 bitsandbytes==0.50.2 accelerate==1.15.0
fi

python -c "import vitro, threedgrut, warp, OpenEXR; print('vitro', vitro.__version__, 'ready')"
echo
echo "Done. Activate with: conda activate $ENV"
if [ $PREP = 1 ] || [ $IDU = 1 ]; then
  echo "SAM3 and FLUX.2 weights are gated on Hugging Face. Accept the licences on"
  echo "  https://huggingface.co/facebook/sam3    (masks, Ref-IDU)"
  [ $IDU = 0 ] || echo "  https://huggingface.co/black-forest-labs/FLUX.2-dev    (Ref-IDU)"
  echo "then run: hf auth login && hf download facebook/sam3"
  [ $IDU = 0 ] || echo "          hf download diffusers/FLUX.2-dev-bnb-4bit"
  echo "Set HF_HOME to a disk with ~40 GB free first if your home directory is small."
fi
