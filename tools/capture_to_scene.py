"""Turns photographs of a container standing on the board of tools/charuco_board.py into a vitro scene.

    python tools/capture_to_scene.py <photos> <scene>

<photos> is a directory of photographs (PNG or JPEG), all from one camera at one zoom. Writes <scene>/scene.json,
images/, points3d.ply and the COLMAP workspace <scene>/capture/. The container is not looked for: run
tools/sam_masks.py and tools/fit_container.py next (tools/check_scene.py lists what is missing).

    1. capture/images   the photographs turned upright (EXIF) and shrunk by --downscale
    2. capture/sparse   COLMAP's cameras and points: one camera with lens distortion. Slow, so it is kept:
                        delete it to run COLMAP again. Of several models, the largest is used
    3. the board        its markers are found in the images and triangulated with COLMAP's cameras. Matching
                        them to the printed board gives the scale and the up direction. The world has its origin
                        at the centre of the board's blank part, z up, and its unit is the decimetre
    4. the scene        the photographs without lens distortion, as a centred pinhole camera. Every tenth photo
                        is a test view, up to 20 others are validation views. COLMAP's points go to points3d.ply
                        (recipe=pgt starts from them)

The IOR is set to 1.333 (water): `tools/fit_container.py --ior` sets another.
"""

import argparse
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from charuco_board import PAGES, blank_rows, board, marker_ids
from PIL import Image, ImageOps
from plyfile import PlyData, PlyElement
from tqdm import tqdm

from vitro import HelpFormatter
from vitro.scene import save_scene

UNIT = 10.0  # world units per metre: in decimetres a tank is about as large as the synthetic containers
IOR = 1.333
# pycolmap's Device.auto fails where it sees no GPU instead of using the CPU: CUDA_VISIBLE_DEVICES= asks for the CPU
DEVICE = pycolmap.Device.cpu if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else pycolmap.Device.auto
TABLES = {}  # the undistortion maps of a worker process (make_tables)


def upright(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def shrink(job) -> None:
    source, target, factor = job
    image = upright(source)
    image.resize((image.width // factor, image.height // factor), Image.Resampling.LANCZOS).save(target)


def make_tables(K, distortion, pinhole, full_size, size) -> None:
    """Undistortion maps from the photograph (full_size) to the pinhole camera, then the scene's image size."""
    TABLES["x"], TABLES["y"] = cv2.initUndistortRectifyMap(K, distortion, None, pinhole, full_size, cv2.CV_32FC1)
    TABLES["size"] = size


def undistort(job) -> np.ndarray:
    """Write the photograph as the pinhole camera sees it. Returns its mean colour."""
    source, target = job
    image = cv2.remap(np.asarray(upright(source)), TABLES["x"], TABLES["y"], cv2.INTER_LANCZOS4)
    image = cv2.resize(image, TABLES["size"], interpolation=cv2.INTER_AREA)
    Image.fromarray(image).save(target)
    return image.reshape(-1, 3).mean(0)


def in_parallel(function, jobs: list, workers: int, what: str, initializer=None, initargs=()) -> list:
    # spawned, not forked: a fork after COLMAP's and OpenCV's threads can inherit a held lock and hang
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=initializer, initargs=initargs) as pool:
        return list(tqdm(pool.map(function, jobs), total=len(jobs), desc=what))


def run_colmap(work: Path, threads: int) -> pycolmap.Reconstruction:
    """COLMAP's largest model of capture/images, computed once and kept in capture/sparse."""
    images, sparse = work / "images", work / "sparse"
    if (sparse / "0" / "cameras.bin").exists():
        print(f"Using the cameras of {sparse}")
    else:
        # SQLite on a network file system can crash during matching: the database lives on local disk
        database = os.path.join(tempfile.mkdtemp(), "database.db")
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.sift.max_num_features = 16384
        pycolmap.extract_features(
            database,
            images,
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=pycolmap.ImageReaderOptions(camera_model="OPENCV"),
            extraction_options=extraction,
            device=DEVICE,
        )
        pycolmap.match_exhaustive(database, device=DEVICE)
        sparse.mkdir(parents=True, exist_ok=True)
        # all cores by default, each calling a multi-threaded BLAS, can crash or hang on a large machine
        mapping = pycolmap.IncrementalPipelineOptions(num_threads=threads)
        pycolmap.incremental_mapping(database, images, sparse, mapping)
    # COLMAP may also leave small models of a few photographs it could not join to the rest
    models = [pycolmap.Reconstruction(path) for path in sorted(sparse.iterdir())]
    if not models:
        raise SystemExit("COLMAP found no model: are the photographs sharp, and do they overlap?")
    return max(models, key=lambda model: model.num_reg_images())


def triangulate(views):
    """The point seen at the normalised (x, y) of each (3x4 camera, (x, y)), and how far each view is off it."""
    rows = np.concatenate([[xy[0] * P[2] - P[0], xy[1] * P[2] - P[1]] for P, xy in views])
    point = np.linalg.svd(rows)[2][-1]
    point = point[:3] / point[3]
    seen = [P @ np.append(point, 1) for P, _ in views]
    return point, np.array([np.linalg.norm(s[:2] / s[2] - xy) for s, (_, xy) in zip(seen, views)])


def similarity(a: np.ndarray, b: np.ndarray):
    """The scale s, rotation R and shift t that bring the points a closest to b, as s R a + t (Umeyama)."""
    mean_a, mean_b = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mean_b).T @ (a - mean_a) / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((a - mean_a) ** 2).sum(1).mean()
    return s, R, mean_b - s * R @ mean_a


def find_board(images, image_dir: Path, K: np.ndarray, distortion: np.ndarray):
    """COLMAP's frame to the board's as (s, R, t), and the centre of the board's blank part. In metres."""
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(board("A4").getDictionary(), parameters)
    views = {}  # (marker, corner) -> the views of it
    for image in tqdm(images, desc="Finding the board"):
        corners, ids, _ = detector.detectMarkers(cv2.imread(str(image_dir / image.name), cv2.IMREAD_GRAYSCALE))
        for marker, quad in zip([] if ids is None else ids.flatten(), corners):
            # + 0.5: OpenCV has the centre of a pixel at a whole number, COLMAP half a pixel further
            normalised = cv2.undistortPoints(quad.reshape(-1, 1, 2) + 0.5, K, distortion).reshape(4, 2)
            for corner in range(4):
                views.setdefault((int(marker), corner), []).append(
                    (image.cam_from_world().matrix(), normalised[corner])
                )

    page = max(PAGES, key=lambda page: len({marker for marker, _ in views} & set(marker_ids(page).tolist())))
    printed = board(page, unit=0.001)
    where = {int(i): np.asarray(p).reshape(4, 3) for i, p in zip(printed.getIds().flatten(), printed.getObjPoints())}
    seen, known = [], []
    for (marker, corner), of_corner in sorted(views.items()):
        if marker not in where or len(of_corner) < 2:
            continue
        for _ in range(5):  # a marker beside the container is sometimes seen through it. Drop the views that disagree
            point, off = triangulate(of_corner)
            agree = off * K[0, 0] < max(1.5, 2.5 * np.median(off * K[0, 0]))
            if agree.all():
                break
            of_corner = [view for view, keep in zip(of_corner, agree) if keep]
        seen.append(point)
        known.append(where[marker][corner])
    if len(seen) < 12:
        raise SystemExit(
            f"Only {len(seen)} corners of the board's markers were found: is it a board of "
            "tools/charuco_board.py, and is it in the photographs?"
        )
    seen, known = np.array(seen), np.array(known)
    s, R, t = similarity(seen, known)
    off = np.linalg.norm(s * seen @ R.T + t - known, axis=1) * 1000
    print(f"The {page} board: {len(seen)} corners, {off.mean():.2f} mm off on average, {off.max():.2f} mm at most")
    square, columns, blank = PAGES[page][2] / 1000, PAGES[page][4], blank_rows(page)
    return (s, R, t), np.array([columns * square / 2, (blank.start + blank.stop) * square / 2, 0])


def pinhole_focal(K: np.ndarray, distortion: np.ndarray, width: int, height: int) -> float:
    """The shortest focal length of a centred pinhole camera that sees nothing outside the photograph."""
    xs, ys = np.arange(width), np.arange(height)
    border = [np.stack([xs, 0 * xs], 1), np.stack([xs, 0 * xs + height - 1], 1)]
    border += [np.stack([0 * ys, ys], 1), np.stack([0 * ys + width - 1, ys], 1)]
    border = np.concatenate(border) + 0.5 - [width / 2, height / 2]

    def inside(focal):
        rays = np.c_[border / focal, np.ones(len(border))]
        at = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, distortion)[0].reshape(-1, 2)
        return ((at >= 0) & (at <= [width, height])).all()

    low, high = 0.5 * K[0, 0], 2 * K[0, 0]
    while high - low > 1e-3:
        middle = (low + high) / 2
        low, high = (low, middle) if inside(middle) else (middle, high)
    return high


def write_points(model, to_world, path: Path) -> int:
    """COLMAP's points in world units, without the uncertain ones and the farthest 0.5%. Returns their number."""
    points = list(model.points3D.values())
    sure = np.array([p.error < 1.5 and p.track.length() >= 3 for p in points])
    positions = to_world(np.array([p.xyz for p in points]))
    distance = np.linalg.norm(positions, axis=1)
    kept = sure & (distance < np.percentile(distance, 99.5))
    colours = np.array([p.color for p in points])[kept]
    vertices = np.empty(kept.sum(), dtype=[(c, "f4") for c in "xyz"] + [(c, "u1") for c in ("red", "green", "blue")])
    for i, (axis, channel) in enumerate(zip("xyz", ("red", "green", "blue"))):
        vertices[axis], vertices[channel] = positions[kept, i], colours[:, i]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(path)
    return int(kept.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("photos", type=Path, help="directory of the photographs")
    parser.add_argument("scene", type=Path, help="directory of the scene to write")
    parser.add_argument("--downscale", type=int, default=4, help="the scene's images are this many times smaller")
    parser.add_argument("--drop", nargs="*", default=[], help="photographs to leave out, by name without extension")
    parser.add_argument("--workers", type=int, default=16, help="processes for the images and COLMAP's threads")
    args = parser.parse_args()
    scene, work = args.scene, args.scene / "capture"
    if (scene / "scene.json").exists():
        raise SystemExit(
            f"{scene} holds a scene already. To redo it (e.g. with --drop) but keep COLMAP's cameras, delete "
            f"{scene}/scene.json and {scene}/images/ and keep {scene}/capture/"
        )

    sources = {p.stem: p for p in sorted(args.photos.iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    sources = {name: path for name, path in sources.items() if name not in args.drop}
    if not sources:
        raise SystemExit(f"No PNG or JPEG photographs in {args.photos}")
    (work / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(path, work / "images" / f"{name}.png", args.downscale) for name, path in sources.items()]
    in_parallel(shrink, [job for job in jobs if not job[1].exists()], args.workers, "Shrinking the photographs")

    model = run_colmap(work, args.workers)
    camera = next(iter(model.cameras.values()))
    width, height = camera.width, camera.height
    fx, fy, cx, cy, *distortion = camera.params
    K, distortion = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(distortion)
    images = sorted((i for i in model.images.values() if Path(i.name).stem in sources), key=lambda i: i.name)
    lost = sorted(set(sources) - {Path(image.name).stem for image in images})
    print(f"COLMAP placed {len(images)} of {len(sources)} photographs" + (f", not {', '.join(lost)}" if lost else ""))

    (s, R, t), centre = find_board(images, work / "images", K, distortion)
    flip = np.diag([1.0, -1.0, -1.0])  # the board's z points into the table, a COLMAP camera's y down and z forward

    def to_world(points):
        return UNIT * (s * points @ R.T + t - centre) @ flip

    names = [Path(image.name).stem for image in images]
    test = names[5::10]
    rest = [name for name in names if name not in test]
    val = rest[len(rest) // 40 :: max(len(rest) // 20, 10)][:20]
    splits = {"train": [], "val": [], "test": []}
    for name, image in zip(names, images):
        from_world = image.cam_from_world().matrix()
        c2w = np.eye(4)  # OpenGL axes: right, up, back
        c2w[:3, :3] = flip @ R @ from_world[:, :3].T @ flip
        c2w[:3, 3] = to_world(-from_world[:, :3].T @ from_world[:, 3])
        split = "test" if name in test else "val" if name in val else "train"
        splits[split].append({"name": name, "c2w": c2w.tolist()})

    # the photographs are undistorted at their full size, then shrunk
    focal = pinhole_focal(K, distortion, width, height)
    full_width, full_height = upright(sources[names[0]]).size  # k times COLMAP's, up to the rounding of the shrink
    scale = np.diag([full_width / width, full_height / height, 1.0])
    to_full = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]]) @ scale  # OpenCV vs COLMAP pixels
    pinhole = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    tables = (to_full @ K, distortion, to_full @ pinhole, (full_width, full_height), (width, height))
    (scene / "images").mkdir(exist_ok=True)
    jobs = [(sources[name], scene / "images" / f"{name}.png") for name in names]
    colour = (
        np.mean(in_parallel(undistort, jobs, args.workers, "Writing the images", make_tables, tables), axis=0) / 255
    )

    count = write_points(model, to_world, scene / "points3d.ply")
    save_scene(
        {
            "name": scene.resolve().name,
            "camera": {"width": width, "height": height, "fx": focal, "fy": focal, "cx": width / 2, "cy": height / 2},
            "splits": {split: {"frames": frames} for split, frames in splits.items()},
            "container_shape": "mesh",
            "ior": IOR,
            "background_color": colour.round(4).tolist(),  # where no Gaussian is: the mean of the images
            "meters_per_unit": 1 / UNIT,
        },
        scene,
    )
    sizes = ", ".join(f"{len(frames)} {split}" for split, frames in splits.items())
    print(f"{scene}: {sizes} images of {width} x {height}, {count} points")
    print(f"Next: python tools/check_scene.py {scene}")


if __name__ == "__main__":
    main()
