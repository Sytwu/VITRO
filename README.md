<p align="center">
  <h1 align="center">VITRO: Extracting Objects Sealed in Refractive Containers with Gaussian Ray Tracing</h1>
  <p align="center">
    <a href="https://sytwu.github.io/"><strong>Li-Zhong Szu-Tu</strong></a><sup>1</sup> ·
    <a href="https://morris0401.github.io/"><strong>Ting-Lin Wu</strong></a><sup>1</sup> ·
    <a href="https://louischang0126.github.io/"><strong>Chia-Jui Chang</strong></a><sup>1</sup> ·
    <a href="https://github.com/syu-he"><strong>He Syu</strong></a><sup>1</sup> ·
    <a href="https://shigon255.github.io/"><strong>Yi-Ruei Liu</strong></a><sup>1</sup> ·
    <a href="https://sites.google.com/view/wei-lun-harry-chao"><strong>Wei-Lun Chao</strong></a><sup>2</sup> ·
    <a href="https://yulunalexliu.github.io/"><strong>Yu-Lun Liu</strong></a><sup>1</sup>
    <br>
    <sup>1</sup>National Yang Ming Chiao Tung University · <sup>2</sup>Boston University
  </p>
  <p align="center">
    <a href="https://arxiv.org/abs/2612.17345"><img src="https://img.shields.io/badge/arXiv-2612.17345-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
    <a href="https://sytwu.github.io/VITRO/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?logo=googlechrome&logoColor=white" alt="Project Page"></a>
    <a href="https://huggingface.co/datasets/Sytwu/VITRO"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-ffcc4d" alt="Dataset"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="License"></a>
  </p>
</p>
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/teaser_loop_1x4_dark.webp">
    <img src="assets/teaser_loop_1x4.webp" alt="Four scenes, one per dataset subset: through the glass, container removed, object alone" width="100%">
  </picture>
</div>

<div align="center">
  <img src="assets/teaser.jpg" alt="VITRO extracts an object sealed in a refractive container from photos taken through it" width="90%">
</div>

<br>

**TL;DR** VITRO reconstructs an object sealed in a refractive container, such as a museum specimen jar or a resin block, from photos taken through it. It returns the object alone as 3D Gaussians, free of the container and the medium inside it.

- Gaussian ray tracing that bends every ray through the closed container and fills it with a learned medium.
- Two priors, a Refracted Visual Hull and Ref-IDU, clear the haze that real captures leave around the object.
- The extracted object renders at 394 FPS, over 4,000× faster than implicit methods, and halves the Chamfer distance of the best baseline on real captures.

<details>
<summary>Abstract</summary>

> Museum specimens sealed in jars of preserving fluid or embedded in resin can only be photographed through their containers, where straight-ray methods bake the refraction into the object. Implicit methods trace refracted rays through a closed container but render at less than one frame per second, while fast Gaussian methods handle only one open water surface or thin glass that does not bend light. We present VITRO, a Gaussian ray tracing method that refracts each ray through a closed container and confines a medium to its interior. With the container, medium, and object kept separate, the object renders alone at 394 FPS, over 4,000× faster than implicit methods. In real captures, however, occluders and reflections leave some directions poorly observed, wrapping the extracted object in a semi-transparent haze that the medium hides until the container is removed. We suppress this haze by adapting two priors to refracted rays: a Refracted Visual Hull (RVH) that marks empty space during training, and a Referenced Iterative Dataset Update (Ref-IDU) that repairs object-only renders with a diffusion model guided by the distorted photographs. On seven objects captured in water-filled containers with pseudo ground truth, VITRO halves the Chamfer distance of the best implicit, Gaussian, or coding-agent baseline (1.96 vs. 3.86 mm). On real specimens, including three jars we imaged, adding RVH and Ref-IDU reduces haze magnitude by about two-thirds, particularly in novel views.
</details>

## 📑 Table of Contents
- [News](#-news)
- [Installation](#-installation)
- [Dataset](#-dataset)
  - [Your own captures](#your-own-captures)
  - [Synthetic data engine](#synthetic-data-engine)
- [Quick Start](#-quick-start)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [Reproducing the Paper](#-reproducing-the-paper)
- [Citation](#-citation)
- [Acknowledgement](#-acknowledgement)
- [License](#-license)

## 📢 News
- **[2026-12]** Code and dataset released.

## 🔧 Installation
Needs Linux, an NVIDIA GPU with 12 GB (24 GB for recipe=full) and a driver for CUDA 12.8, conda and [uv](https://docs.astral.sh/uv/).

```bash
git clone --single-branch https://github.com/Sytwu/VITRO && cd VITRO
bash install.sh            # conda env "vitro", about 15 minutes
conda activate vitro
```

Options (--prep, --idu, --all), disk space, small home directories and troubleshooting are in [docs/config.md](docs/config.md#installation-notes).

## 📦 Dataset
```bash
bash download.sh --list                          # subsets, sizes and scenes
bash download.sh synthetic/Cube-GrassPuffer      # one scene, 250 MB
bash download.sh controlled wild --dir path/to/your/data
bash download.sh all                             # everything, about 11 GB
bash download.sh all -j 8                        # 8 archives at once (default 4)
```

The data is on [Hugging Face](https://huggingface.co/datasets/Sytwu/VITRO). Downloads resume and are checked against SHA256SUMS. The scene format is in [docs/capture.md](docs/capture.md#scene-format).

```
data/
├── synthetic/        32 Blender scenes (4 containers × 8 objects) with true mesh and clean images
├── controlled/       7 LEGO models in glass tanks and jars
│   └── <scene>/clean/    the same model without container: the pseudo ground truth
├── wild/             3 specimen jars: sturgeon, seahorse, lobster
├── wild_reneus/      our containers, hulls and masks for the 8 real scenes of ReNeuS
├── capture_example/  80 raw photos of the seahorse jar, to try tools/prepare_capture.sh
└── datagen_assets/   CC0 objects and HDRIs of the synthetic data engine
```

wild_reneus does not include the ReNeuS photos: get [their release](https://github.com/hirotong/ReNeuS), then `python tools/reneus_to_scene.py RELEASE/real data/wild_reneus` adds them to each sample.

### Your own captures
Stand the container on a printed ChArUco board, take 60 to 100 photos around it, and `tools/prepare_capture.sh` turns them into a scene (COLMAP, SAM3 masks, container fit, Refracted Visual Hull). It needs `bash install.sh --prep`. [docs/capture.md](docs/capture.md) walks through it on the 80 example photos of the seahorse jar.

### Synthetic data engine
datagen/ turns a JSON spec (object, container shape, medium, environment) into a scene rendered with Blender Cycles. The spec format, an example and how to install Blender are in [docs/datagen.md](docs/datagen.md).

## 🚀 Quick Start
A run writes everything into runs/SCENE/RECIPE/. Open **report.html** there to browse the renders, the extracted object in 3D and the metrics.

### Synthetic
```bash
bash download.sh synthetic/Cube-GrassPuffer
python train.py scene=synthetic/Cube-GrassPuffer output.video=true   # about 40 minutes on an RTX 4090
```

Scored against the true images and mesh. Expect a container PSNR of about 21.5 dB and about 40 FPS.

### Controlled
```bash
bash download.sh controlled/Burj-Al-Arab
python train.py scene=controlled/Burj-Al-Arab recipe=full          # about 6 hours, needs --idu and 24 GB
bash scripts/eval_pseudo_gt.sh runs/controlled/Burj-Al-Arab/full   # score against the pseudo ground truth
```

The last step adds the scores to report.html: Chamfer distance and F1 in mm, and PSNR of the object. recipe=rvh skips Ref-IDU: 12 GB and no --idu needed.

### Wild
```bash
bash download.sh wild/HippocampusTrimaculatus
python train.py scene=wild/HippocampusTrimaculatus recipe=full
```

No ground truth exists here, so the report shows the renders and the speed only.

## 🔥 Training
`python train.py scene=PATH recipe=NAME [key=value ...]`, with PATH a folder inside data/. Any key of vitro/configs/vitro.yaml can be set on the command line. `--print` shows the merged config. All keys are in [docs/config.md](docs/config.md).

| recipe | what it trains |
|---|---|
| system (default) | the refraction model: container, medium, Fresnel reflection, total internal reflection |
| rvh | + the Refracted Visual Hull prior |
| full | + Ref-IDU, the diffusion-based repair rounds (24 GB, needs --idu) |
| 3dgrt | plain 3DGRT inside the container |
| pgt | 3DGRT of a capture without container, the pseudo ground truth |
| rvh_color | Gaussians fixed on the hull, only their colours trained |

## 📊 Evaluation
train.py writes metrics.json and report.html into the run. `python render.py CKPT` renders a checkpoint again into the run's rerender/ folder. The metrics and the run layout are in [docs/config.md](docs/config.md#run-outputs-and-metrics).

## 🔁 Reproducing the Paper
```bash
bash scripts/paper/reproduce.sh table2   # or table3, table4, table5, suppE1, suppG
```

Trains every run of a table, scores it and prints the table. A system run takes about 40 minutes on an RTX 4090, a full run about 6 hours. Real scenes vary by a few dB between runs. Data per table and seeds are in [docs/reproduce.md](docs/reproduce.md).

## 📝 Citation
```bibtex
@article{szutu2026vitro,
  title   = {VITRO: Extracting Objects Sealed in Refractive Containers with Gaussian Ray Tracing},
  author  = {Szu-Tu, Li-Zhong and Wu, Ting-Lin and Chang, Chia-Jui and Syu, He and Liu, Yi-Ruei and Chao, Wei-Lun and Liu, Yu-Lun},
  journal = {arXiv preprint arXiv:2612.17345},
  year    = {2026}
}
```

## 🙏 Acknowledgement
VITRO builds on [3DGRUT](https://github.com/nv-tlabs/3dgrut) and uses [FLUX.2](https://github.com/black-forest-labs/flux2) and [SAM3](https://github.com/facebookresearch/sam3). The real scenes of [ReNeuS](https://github.com/hirotong/ReNeuS) come from Tong et al. The synthetic objects are by ffish.asia and floraZia.com and the HDRIs by [Poly Haven](https://polyhaven.com/). Third-party terms are in [ATTRIBUTION.md](ATTRIBUTION.md).

## 📄 License
Code: Apache-2.0 ([LICENSE](LICENSE)). Data: CC BY 4.0, except wild_reneus, which follows ReNeuS's non-commercial terms. FLUX.2 [dev] and SAM3 come under their own licences.
