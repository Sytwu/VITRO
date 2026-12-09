# Synthetic data engine

`datagen/` turns a JSON spec into a rendered scene with
[Blender 5.1.2](https://download.blender.org/release/Blender5.1/) (Cycles). A spec names an object, the container
shape, the medium and the environment (`datagen/specs/example.json`, the 32 paper scenes in
`datagen/specs/synthetic/`):

```bash
bash download.sh datagen_assets/objects/fish/grass_puffer
python datagen/generate.py datagen/specs/example.json --out data/my_synthetic --samples 128 --res 400   # Blender: $BLENDER, see below
python train.py scene=my_synthetic/Example-Cube      # runs/my_synthetic/Example-Cube/system
```

`generate.py` without `--samples` and `--res` renders the example in about 7 minutes on an RTX 4090.

## Installing Blender

The engine needs Blender 5.1.2, which runs without installation. `generate.py` takes it from `--blender`, `$BLENDER` or `blender` on PATH:

```bash
wget https://download.blender.org/release/Blender5.1/blender-5.1.2-linux-x64.tar.xz
tar xf blender-5.1.2-linux-x64.tar.xz
export BLENDER=$PWD/blender-5.1.2-linux-x64/blender
```

## Spec format

| key | meaning | default |
|---|---|---|
| `format` | `vitro-datagen/1` | required |
| `name` | the scene's directory name | required |
| `object` | an asset id of `datagen/assets.json`, or a `.glb`, `.gltf` or `.obj` path relative to the spec | required |
| `object_fit` | the object's longest side over the medium's inner size | 0.9 |
| `medium.shape` | `cube`, `cylinder`, `sphere` or `blob` (a solid lump, no glass) | required |
| `medium.size`, `.radius` + `.height`, `.radius`, `.bounds` | outer size in metres of a cube, cylinder, sphere, blob | required |
| `medium.preset` | `water`, `formalin`, `formalin_green`, `glycerin` or `amber` (`datagen/media.json`) | required |
| `medium.ior` | the medium's IOR | the preset's |
| `medium.absorption_distance` | length scale in metres of an absorbing preset's colour | the preset's |
| `glass.wall_ratio` | wall thickness, a share of the shortest side (cube) or of the diameter | no glass |
| `glass.ior` | the glass's IOR | 1.5 |
| `environment` | an HDRI id, an `.exr` path, or a constant linear RGB colour | required |
| `camera_radius` | distance of the cameras from the centre, in metres | required |
| `frames` | renders, split train/val/test 8:1:1 | 200 |

With glass, the medium's size is the outer size of the glass. The output is a `vitro-scene/1` scene with 8-bit sRGB
images, clean object images, container mattes and the ground-truth mesh.
