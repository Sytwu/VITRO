# Tools

| tool | what it does | GPU |
|---|---|---|
| `charuco_board.py` | the board to stand a container on, as a PDF | |
| `capture_to_scene.py` | photos on the board to a scene: COLMAP, scale, up, undistortion | optional |
| `sam_masks.py` | SAM3 masks of the container or the object | yes |
| `fit_container.py` | the container's mesh from its masks (cube, cylinder, sphere or convex) | optional |
| `recover_env.py` | `env.exr` from the background of the photos | optional |
| `carve_hull.py` | the refracted visual hull of a training split | optional |
| `camera_path.py` | the cameras of the video (spiral, arc or along the photos) | |
| `subset_scene.py` | a split of fewer, well spread training views | |
| `check_scene.py` | what a scene has and what is missing | |
| `extract_mesh.py` | the object of a checkpoint as a coloured mesh | yes |
| `viewer.py` | a checkpoint in the browser | yes |
| `reneus_to_scene.py` | the real scenes of ReNeuS as scenes | |
| `convert_scene.py` | scenes of our pre-release format | |

Limitations: one closed container, whose glass walls are not modelled (only the medium's IOR is). The IOR must be
known or learned (`refraction.learn_ior=true`). Own captures need the printed board. Runs are not bit-reproducible.
