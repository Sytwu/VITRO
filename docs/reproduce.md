# Reproducing the paper

`scripts/paper/` reproduces the tables from the released data. Each call trains every run of a table one after the
other, skips what is already done, scores the runs and prints the table. On one RTX 4090 a `system` run takes about
40 minutes and a `full` run about 6 hours, so a table takes from hours to days. The data each table needs:
`table2`, `table5` and `suppE1` need `synthetic`. `table3` needs `controlled`, `suppG` these and `synthetic`.
`table4` needs `wild wild_reneus` and the ReNeuS release converted into the same `data/wild_reneus` folders (`python tools/reneus_to_scene.py <release>/real data/wild_reneus`).

```bash
bash scripts/paper/reproduce.sh table2      # synthetic, 32 scenes
bash scripts/paper/reproduce.sh table3      # Controlled (controlled, with its clean/), pseudo-ground-truth CD and F1
bash scripts/paper/reproduce.sh table4      # wild jars and ReNeuS-Real
bash scripts/paper/reproduce.sh table5      # ablation, synthetic upper 60 views
bash scripts/paper/reproduce.sh suppE1      # removing parts of the refraction model
bash scripts/paper/reproduce.sh suppG       # Ref-IDU without references or rejection
bash scripts/paper/reproduce.sh table3 --data /big/disk/data --runs /big/disk/runs
python scripts/paper/collect.py runs/paper --table 3   # the table again, from finished runs
```

Runs made before the run layout of `ckpt.pt`, `metrics.json` and `renders/` (they hold `ckpt_last.pt` and
`ours_<n>/`) are not read by `reproduce.sh`, `collect.py` or `score_renders.py`. Convert each once:
`mv RUN/ckpt_last.pt RUN/ckpt.pt && python render.py RUN/ckpt.pt --out RUN output.video=false`, which writes the new
layout into the run folder.

The paper's runs were not seeded. Synthetic runs differ by about 0.1 dB. On the real scenes `mean_psnr` can differ
by several dB between runs (R1: 23 to 28 dB), almost all of it in the background outside the container, and
`mean_psnr_container` by 1 to 2 dB. An interrupted run trains again from scratch.
Baseline rows come from other codebases. `scripts/paper/baselines.py` makes the camera and mask sets a baseline
needs to be scored the same way, `score_renders.py` scores any method's renders of a synthetic scene. Not
reproducible from the release: the wall-thickness studies (supp E2 and F4, their object is a BlenderKit model we
cannot redistribute), the analytic cylinder fits (F2), the IOR study scenes (F3) and the entropy prior (G.6, removed
from the code).
