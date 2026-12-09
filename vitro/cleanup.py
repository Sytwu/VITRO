"""The Gaussians that make up the object: no floaters, none of those that settled on the container's surface.

Used by the `object` render mode, the geometry metrics, Ref-IDU and mesh extraction. The model is not changed.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from vitro.container import contains

CLUSTER_EPS = 3.0  # DBSCAN radius, in units of the median distance from a Gaussian to its MIN_SAMPLES-th neighbour
MIN_SAMPLES = 10  # of DBSCAN, and the neighbour that defines the spacing of the Gaussians
SHRINK = 0.9  # the container is shrunk by this about its centroid, so that its own surface falls outside
MIN_INSIDE = 0.5  # a cluster is part of the object if this share of it lies inside the shrunk container
MIN_KEPT = 0.2  # keeping less than this share means the object itself was rejected


def object_gaussians(model) -> torch.Tensor:
    """(N,) bool: the Gaussians inside the container that belong to the object's DBSCAN clusters.

    Gaussians on the container's surface form a shell whose positions fall outside the shrunk container. The
    object lies inside it, however many clusters it falls apart into. If that rule keeps nearly nothing, the
    largest cluster is taken to be the object.
    """
    positions = model.positions.detach()
    keep = contains(model.container, positions)
    if keep.sum() <= MIN_SAMPLES:
        return keep

    points = positions[keep]
    cloud = points.cpu().numpy()
    spacing = float(np.median(cKDTree(cloud).query(cloud, k=MIN_SAMPLES + 1)[0][:, -1]))
    labels = DBSCAN(eps=CLUSTER_EPS * spacing, min_samples=MIN_SAMPLES, n_jobs=-1).fit_predict(cloud)  # -1: noise
    labels = torch.from_numpy(labels).to(points.device)
    sizes = torch.bincount(labels[labels >= 0])
    if len(sizes) == 0:  # eps too small to form any cluster: keep everything inside
        return keep

    centroid = torch.tensor(model.container.centroid, dtype=torch.float32, device=points.device)
    inside = contains(model.container, centroid + (points - centroid) / SHRINK) & (labels >= 0)
    inside_share = torch.bincount(labels[inside], minlength=len(sizes)) / sizes.clamp(min=1)
    in_object = (inside_share >= MIN_INSIDE)[labels.clamp(min=0)] & (labels >= 0)
    if in_object.float().mean() < MIN_KEPT:
        in_object = labels == sizes.argmax()
    keep[keep.clone()] = in_object
    return keep
