# Configuration, recipes and outputs

```bash
python train.py [scene=PATH] [recipe=system|rvh|full|3dgrt|pgt|rvh_color] [key=value ...] [--print]
python render.py RUN/ckpt.pt [--out DIR] [key=value ...]   # into RUN/rerender/, never over the run
python tools/extract_mesh.py RUN/ckpt.pt            # RUN/object.ply
python tools/viewer.py RUN/ckpt.pt [--port 8080]
python -m vitro.report RUN                          # RUN/report.html again, e.g. after scripts/paper/pseudo_gt.py
```

The config is `vitro/configs/vitro.yaml`, then the recipe's file `vitro/configs/recipe/<name>.yaml`, then the
command line. `--print` prints the result and exits. `scene` is a folder inside `data` (the dataset folder,
default `data/`), and the run goes to `out`, by default `runs/<scene>/<recipe>`.

| recipe | what it trains | paper row |
|---|---|---|
| `system` (default) | the refraction model alone: container, medium, Fresnel reflection, total internal reflection | VITRO in Table 2, "w/o priors" in Tables 3 to 5 |
| `rvh` | + the hull prior: Gaussians outside the refracted visual hull are pushed to transparency | "+RVH" |
| `full` | + Ref-IDU (needs `--idu`, `prompts` in scene.json and 24 GB) | VITRO in Tables 3 to 5 |
| `3dgrt` | plain 3DGRT inside the container | 3DGRT |
| `pgt` | 3DGRT of a capture without container | the pseudo ground truth of `controlled/SCENE/clean` |
| `rvh_color` | Gaussians fixed on the hull, only their colours trained (`scripts/paper/rvh_color.py` first) | "RVH + color" |

| group | keys |
|---|---|
| top | `data`, `scene`, `recipe`, `out`, `seed` (`null`: unseeded) |
| `train` | `steps`, `split` (of scene.json), `checkpoints` (steps that save and evaluate), `photo_loss` (`l1`, `ssim` weights) |
| `gaussians` | `init` (`container`: random inside it, `points`: points3d.ply, `hull`: `<out>/point_cloud.ply`), `count`, `sh_degree`, `sh_degree_every`, `optimize` (of position, rotation, scale, opacity, color), `lr`, `densify`, `prune`, `opacity_reset` (plain step numbers, as in 3DGS) |
| `medium` | `enabled`, `lr`, `lr_final` |
| `refraction` | `ior` (`scene` or a number), `learn_ior`, `reflection` (Fresnel, off the container's front), `total_internal_reflection` |
| `hull` | `path` (`scene`: `hull_<split>.ply`), `margin` (`scene` or scene units), `weight` of the hull loss, `warmup` (the weight rises over these steps) |
| `refidu` | `rounds` (their steps), `views` per round, `ref_photos` shown to FLUX.2, `keep_inside` (share of a repair's silhouette that must lie inside the render's), `mask_weight`, `color_weight`, `warmup` |
| `output` | `report` (report.html), `video` (along the scene's video cameras, needs ffmpeg) |

Examples: `train.steps=10000`, `refraction.learn_ior=true`, `hull.weight=0.05`. A shorter run changes the
schedule keys too (`gaussians.densify.stop`, `train.checkpoints` ...). Training always starts from scratch and never
writes into an `out` that holds a trained model. A controlled scene with everything (about 6 hours on an RTX 4090,
`system` about 45 minutes):

```bash
python train.py scene=controlled/Burj-Al-Arab recipe=full
```

## Run outputs and metrics

A run directory holds `config.yaml` (the merged config), `ckpt.pt`, `metrics.json`, `report.html` with its images
in `report/`, `renders/in_container/` and `renders/extracted/` (the test views with the container and medium, and
the object alone on black), `renders/video/` (with `output.video`), `history/step_<N>/` (the earlier checkpoints
and their metrics), `tensorboard/` and, for `recipe=full`, `refidu/` (the repair rounds). Checkpoints of the
previous config format still load: their keys are mapped when they are read (`output.video` becomes false).
`render.py` writes the same layout into `RUN/rerender/` (or `--out`), so an exploratory re-render, say with
`refraction.ior=1.5`, never replaces the run's own numbers.

`metrics.json` holds the means below and, under `views`, the scores of each test view:

| key | what | paper column |
|---|---|---|
| `mean_psnr`, `mean_ssim`, `mean_lpips` | in_container against the photos, over the valid pixels | |
| `mean_psnr_container` (and `_ssim_`, `_lpips_`) | the same inside the container's matte | PSNR_refr of Table 4 |
| `mean_psnr_clean_overall`, `mean_psnr_clean_object` | extracted against the clean images (synthetic) | |
| `surface_chamfer`, `surface_chamfer_f1` | the surface extracted shows against the true mesh (synthetic) | CD-L1, F1 of Tables 2 and 5 |
| `chamfer*` | the object's Gaussian centres against the true mesh | |
| `fps`, `fps_extracted`, `num_gaussians`, `num_gaussians_kept` | speed of both renders, Gaussians in all and in the object | FPS |

The geometry of the controlled scenes against the pseudo ground truth is a manual step: `python tools/extract_mesh.py
RUN/ckpt.pt`, then `python scripts/paper/pseudo_gt.py RUN/ckpt.pt DATA/controlled/SCENE/clean --out RUN/pseudo_gt`, then
`python -m vitro.report RUN` to put it on the page. The other columns come from `scripts/paper/`: the refracted view and the object of Tables 2 and 5
(`score_renders.py`, into `scores.json`), the controlled scenes against their pseudo ground truth (`pseudo_gt.py`, Table 3)
and the haze (`haze.py`).

## Installation notes

Needs Linux on x86-64, an NVIDIA GPU of compute capability 7.5 or higher (RTX cards trace fastest) with a driver for
CUDA 12.8 (570 or newer), conda ([Miniforge](https://github.com/conda-forge/miniforge) or any other),
[uv](https://docs.astral.sh/uv/), git, curl and wget. The environment brings its own CUDA toolkit and gcc, so no root
access, system compiler or system CUDA is needed. Training takes 12 GB of GPU memory, `recipe=full` 24 GB (FLUX.2 runs
during training). Disk: about 25 GB, 14 GB for the environment and 11 GB of download caches (`uv cache clean` and
`conda clean -a` free them after the install), the data you download, and 40 GB more for the FLUX.2 and SAM3 weights
of `--idu`. The install takes about 15 minutes.

```bash
bash install.sh [ENV] [--prep] [--idu] [--all]     # ENV defaults to vitro
bash install.sh my_env --all                       # e.g. env "my_env" with both extras
CUDA_VERSION=12.4 bash install.sh                  # another CUDA than 12.8 (the choices are in 3DGRUT's README)
```

It runs 3DGRUT's own install scripts into a conda environment (Python 3.11, PyTorch 2.8, CUDA 12.8, Kaolin, conda
packages from conda-forge) and then `pip install -e ".[viewer,test]"`. `--prep` adds COLMAP and SAM3 for your own
captures, `--idu` adds FLUX.2 and SAM3 for `recipe=full`, `--all` both. A first word without dashes is another env
name. SAM3 and FLUX.2 are gated on Hugging Face: accept their licences and download them as the script prints at the
end. Videos need `ffmpeg` on PATH.

Good to know:
- Any conda works: Miniforge, Miniconda or Anaconda (install.sh uses conda-forge in place of Anaconda's channels, so no
  terms of service prompt). A mamba-only or micromamba setup is not supported.
- The VITRO checkout and conda must be in paths without spaces (3DGRUT's scripts do not quote them).
- A small home directory: `export XDG_CACHE_HOME=/a/larger/disk` before installing and before training moves the uv,
  pip, Hugging Face and PyTorch caches (and the compiled tracer) there. Conda keeps the environment itself in its own
  folder (`conda config --add envs_dirs DIR` for another).
- An older driver: install.sh warns when the driver cannot run CUDA 12.8. Update the driver, or try
  `CUDA_VERSION=12.4 bash install.sh vitro124` (a new environment name: an existing one keeps its CUDA; driver 550 or
  newer, PyTorch 2.6), which we have not tested.
- A `CUDA_HOME` or `LD_LIBRARY_PATH` for another CUDA in your shell profile: the environment sets its own `CUDA_HOME`
  when activated. If imports fail with CUDA symbol errors, unset `LD_LIBRARY_PATH`.
- Running install.sh again on the same environment resumes or repairs it. If it stops at "Installing slangc" with a
  tar error, an interrupted download left `/tmp/slang-*-linux-x86_64.tar.gz` behind: delete it and run again.
- `recipe=full` needs the GPU to itself: between training phases FLUX.2 runs as a separate process and takes
  about 22 GB, so a job of someone else that starts on the same GPU during the run makes it fail with CUDA out of
  memory (`vitro.flux failed 3 times`). On a shared machine, give the run a GPU no one else is scheduled on.
- The first run compiles the ray tracer (2 to 5 minutes). Slang writes into `third_party/3dgrut`, so the checkout
  must be writable. A crashed build can leave a `lock` file in `$TORCH_EXTENSIONS_DIR` (default
  `~/.cache/torch_extensions`) that makes the next build wait forever: delete it.
- The first training fetches the LPIPS weights into `~/.cache/torch/hub`. For a machine without internet, run
  `python -c "from vitro.metrics import Scores; Scores('cpu')"` once on one that has it.
- The tracer is compiled for one render configuration per process. Tools that load checkpoints with different
  render settings must run in separate processes.
- `pytest` runs the CPU tests. The GPU tests run one file at a time:
  `for f in tests/test_{tracer,container,medium,renderer,train}.py; do pytest -m gpu $f; done`.
