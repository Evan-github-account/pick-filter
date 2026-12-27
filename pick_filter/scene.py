"""From a depth image to the scene the tests work on: height map, objects, and which of them lie below others."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import checks, fast

CELL = .004                                     # m, resolution of the height map


@dataclass
class Scene:
    H: np.ndarray                               # (rows, cols) height above the support plane, m
    hole: np.ndarray                            # cells the camera could not see
    L: np.ndarray                               # object id per cell, -1 = none
    x0: float                                   # position of cell (0, 0)
    y0: float
    area: tuple                                 # x min, x max, y min, y max in which picks are wanted
    labels: np.ndarray                          # object id per pixel
    removal: str = None                         # method for objects below others
    below: np.ndarray = None                    # ids of the objects below others
    free: np.ndarray = None                     # ids of the other ones
    C: np.ndarray = None                        # height map for contact tests, hidden cells filled carefully
    own: np.ndarray = None                      # object id per cell for contact tests
    T: np.ndarray = None                        # highest point nearby, half resolution
    device: str = "cpu"
    cell: float = CELL
    _contact: dict = field(default_factory=dict, repr=False)

    def contact(self, tool):
        """Contact tests of a tool; prepared once per scene."""
        if id(tool) not in self._contact:
            a = tool, self.C, self.own, self.x0, self.y0, self.cell
            self._contact[id(tool)] = checks.Contact(*a) if self.device == "cpu" else fast.Contact(*a, self.device)
        return self._contact[id(tool)]

    def at(self, P, solid=False):
        """Height and object id below points (..., 3), and whether they are on the map. solid: hidden cells count as filled, beyond the map is blocked."""
        i, j = np.floor((P[..., 0] - self.x0) / self.cell).astype(int), np.floor((P[..., 1] - self.y0) / self.cell).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < self.H.shape[1]) & (j < self.H.shape[0])
        i, j = i.clip(0, self.H.shape[1] - 1), j.clip(0, self.H.shape[0] - 1)
        H, L = (self.C, self.own) if solid else (self.H, self.L)
        return np.where(ok, H[j, i], .3 if solid else 0.), np.where(ok, L[j, i], checks.UNKNOWN if solid else -1), ok


def height_map(depth, labels, K, T, area, device="cpu"):
    """Highest point per cell, cells without depth, object id per cell, origin."""
    x0, y0 = area[0] - .16, area[2] - .02                           # the surroundings matter for the tests
    nx, ny = int((area[1] - area[0] + .32) / CELL), int((area[3] - area[2] + .04) / CELL)
    if device != "cpu":
        return (*fast.height_map(depth, labels, K, T, x0, y0, nx, ny, CELL, device), x0, y0)
    v, u = np.nonzero(depth > 0)
    z = depth[v, u].astype(float)
    p = np.stack([(u + .5 - K[0, 2]) * z / K[0, 0], (v + .5 - K[1, 2]) * z / K[1, 1], z], -1) @ T[:, :3].T + T[:, 3]
    i, j = np.floor((p[:, 0] - x0) / CELL).astype(int), np.floor((p[:, 1] - y0) / CELL).astype(int)
    k = np.flatnonzero((i >= 0) & (i < nx) & (j >= 0) & (j < ny))[::-1]
    k = k[np.argsort(p[k, 2].astype(np.float32), kind="stable")]                   # the highest one is written last
    H, L = np.full((ny, nx), np.nan, np.float32), np.full((ny, nx), -1, np.int16)
    H[j[k], i[k]], L[j[k], i[k]] = p[k, 2], labels[v[k], u[k]]
    hole = np.isnan(H)
    near = cv2.dilate(np.where(hole, -1, H).astype(np.float32), np.ones((5, 5)))
    H = np.where(hole, np.where(near > -1, near, 0.), H).astype(np.float32)
    return cv2.medianBlur(np.maximum(H, 0), 3), hole, L, x0, y0


def _raised(depth, labels, K, T, area, low, step):
    """Pixels that stand on the plane without a label, and those of them that are not at a height step."""
    v, u = np.indices(depth.shape) + .5
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(depth.shape)], -1) @ T[:, :3].T
    z = cv2.medianBlur(np.where(depth > 0, ray[..., 2] * depth + T[2, 3], 0).astype(np.float32), 5)
    s = (z - T[2, 3]) / ray[..., 2]
    x, y = ray[..., 0] * s + T[0, 3], ray[..., 1] * s + T[1, 3]
    up = (z > low) & (cv2.dilate(np.uint8(labels >= 0), np.ones((9, 9))) == 0) & (x > area[0] - .16) & (x < area[1] + .16) & (y > area[2] + .012) & (y < area[3] - .012)
    up = cv2.morphologyEx(np.uint8(up), cv2.MORPH_OPEN, np.ones((5, 5)))
    core = np.uint8((up > 0) & (cv2.morphologyEx(z, cv2.MORPH_GRADIENT, np.ones((3, 3))) < step))
    return up, core


def segment(depth, labels, K, T, area, low=.014, step=.012, least=350, device="cpu"):
    """Adds everything that stands on the plane but has no label yet, separated at height steps. Returns labels, new ids."""
    labels = labels.copy()
    up, core = fast.raised(depth, labels, K, T, area, low, step, device) if device != "cpu" else _raised(depth, labels, K, T, area, low, step)
    n, part, stat, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    number = np.zeros(n, np.int32)
    big = [k for k in range(1, n) if stat[k, cv2.CC_STAT_AREA] >= least / 3]
    number[big] = np.arange(1, len(big) + 1)
    lab = number[part].astype(np.float32)
    for _ in range(6):                                              # give the steep edges back to the part they belong to
        lab = np.where((lab == 0) & (up > 0), cv2.dilate(lab, np.ones((3, 3))), lab)
    lab = lab.astype(np.int32)
    keep = np.flatnonzero(np.bincount(lab.ravel())[1:] >= least) + 1
    first = int(labels.max()) + 1
    new = list(range(first, first + len(keep)))
    number = np.full(int(lab.max()) + 1, -1, labels.dtype)
    number[keep] = new
    labels = np.where(number[lab] >= 0, number[lab], labels)
    return labels, new
