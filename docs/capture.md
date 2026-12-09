# Capturing your own data

1. Print a board, `python tools/charuco_board.py A4 board.pdf`, at 100% scale, and stand the container on its blank
   part.
2. Take 60 to 100 photos in 2 or 3 rings at different heights, all around the container, so that the board is
   visible in every photo.
3. Keep focus, zoom, exposure and white balance fixed (manual mode). Avoid reflections of lamps on the glass. A
   polarising filter helps.
4. Copy the photos into one directory and run the steps below.

The walkthrough uses the 80 seahorse photos of `capture_example` (`bash download.sh capture_example`) and needs
`bash install.sh --prep`. One script runs all the steps:

```bash
P=data/capture_example/HippocampusTrimaculatus/photos S=data/my_seahorse
bash tools/prepare_capture.sh $P $S --container "clear glass jar" --object "seahorse" --ior 1.36 --preset jar
python train.py scene=my_seahorse recipe=rvh                     # runs/my_seahorse/rvh
```

A step whose output exists is skipped, so a repeated call continues where it stopped. The masks need a look: check
`$S/masks/container_overlay/` and `$S/masks/object_overlay/`, delete the wrong masks in `masks/container/` or
`masks/object/`, and run again with `--from fit` (container masks) or `--from hull` (object masks). That step and all
after it run again. The steps are `scene`, `container_masks`, `fit`, `object_masks`, `hull`, `video` and `check`. They
call, in this order, and each can be run alone:

```bash
python tools/capture_to_scene.py $P $S --downscale 2             # scene: COLMAP, board scale, z up, decimetres
python tools/sam_masks.py $S --prompt "clear glass jar" --name container --overlays   # container_masks
python tools/fit_container.py $S --shape mesh --ior 1.36         # fit: convex hull of the silhouettes
python tools/sam_masks.py $S --prompt "seahorse" --overlays      # object_masks
python tools/carve_hull.py $S --preset jar                       # hull
python tools/camera_path.py $S --fit 800                         # video: the cameras of the video
python tools/check_scene.py $S                                   # check: what the scene has, what is missing
```

`--ior` is that of the liquid: water 1.333, 70% ethanol 1.36, glycerin 1.47. If unsure, train with
`refraction.learn_ior=true`. `fit_container.py` also fits `cube`, `cylinder` and `sphere`, and `--water-level` cuts a box
at the water surface. Without a uniform background, `tools/recover_env.py` estimates `env.exr` from the photos.
`sam_masks.py` keeps its prompts in `scene.json`, where `recipe=full` reads them. `carve_hull.py --preset` sets the
hull options the paper used for each kind of data: `controlled` (tanks on a board, the default), `jar` (jars and
ReNeuS-Real), `synthetic60` and `synthetic`.

`tools/subset_scene.py SCENE --views 60` adds a split `train_60` of 60 well spread, sharp training views. Then run
`tools/carve_hull.py SCENE --split train_60` and train with `train.split=train_60`.

## Scene format

A scene is a directory with a `scene.json` (format `vitro-scene/1`) and files whose names are fixed:

```
scene.json            name, pinhole camera, splits (train, test, val, video, ...) with camera-to-world poses,
                      ior of the medium, background_color or env.exr, optional prompts and meters_per_unit
images/<frame>.png    the photos (RGB)
container.ply         the container's outer surface, a closed mesh
env.exr               background as a linear equirectangular map (z up), unless background_color is given
hull_<split>.ply      refracted visual hull of a training split (tools/carve_hull.py), for the hull prior
masks/object/         object silhouettes (SAM3), for the hull and Ref-IDU
masks/matte/          container matte of test frames, the region refracted-view metrics count
masks/valid/          pixels that count at all (padded images)
object.ply, clean/    ground-truth mesh and object-only test images (synthetic scenes)
```

Poses use OpenGL axes (x right, y up, camera looking along -z). `python tools/check_scene.py SCENE` lists what a
scene has and the command that makes what it lacks. `tools/convert_scene.py` converts scenes of our pre-release
format (`transforms_*.json` + `refraction.json`).
