"""The parts of the geometry that a graphics card can do, written with torch. Same results as scene.py and checks.py, which are used without one."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import checks


def _pool(x, n, low=False):
    """Largest (low: smallest) value in n x n cells; cells beyond the edge do not count."""
    x = -x if low else x
    x = F.max_pool2d(x[None, None], n, 1, n // 2)[0, 0]
    return -x if low else x


def _median(x, n):
    """Median of n x n cells. OpenCV on the CPU is faster than sorting every neighbourhood on the graphics card, transfer included."""
    return torch.from_numpy(cv2.medianBlur(x.cpu().numpy(), n)).to(x.device)


def height_map(depth, labels, K, T, x0, y0, nx, ny, cell, dev):
    """See scene.height_map."""
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)
    depth, lab, K, T = t(depth), t(labels.astype(np.int64)).ravel(), t(K), t(T)
    h, w = depth.shape
    z = depth.double()
    u, v = torch.arange(w, device=dev)[None] + .5, torch.arange(h, device=dev)[:, None] + .5
    p = torch.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1).reshape(-1, 3) @ T[:, :3].T + T[:, 3]
    i, j = torch.floor((p[:, 0] - x0) / cell).long(), torch.floor((p[:, 1] - y0) / cell).long()
    k = torch.nonzero((depth.ravel() > 0) & (i >= 0) & (i < nx) & (j >= 0) & (j < ny))[:, 0]
    c, top = j[k] * nx + i[k], p[k, 2].float()
    H = torch.full((ny * nx,), -torch.inf, device=dev).scatter_reduce_(0, c, top, "amax")
    m = top == H[c]                                                 # of equally high pixels the first one counts
    first = torch.full((ny * nx,), len(lab), device=dev).scatter_reduce_(0, c[m], k[m], "amin")
    hole = (first == len(lab)).reshape(ny, nx)
    L = torch.where(first < len(lab), lab[first.clamp(max=len(lab) - 1)], -1).reshape(ny, nx)
    H = H.reshape(ny, nx)
    near = _pool(torch.where(hole, -1., H), 5)
    H = _median(torch.where(hole, torch.where(near > -1, near, 0.), H).clamp(min=0), 3)
    return H.cpu().numpy(), hole.cpu().numpy(), L.short().cpu().numpy()


def raised(depth, labels, K, T, area, low, step, dev):
    """See scene.segment: cells that stand on the plane without a label, and those of them that are not at a height step."""
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)
    depth, labels, K, T = t(depth), t(labels.astype(np.float32)), t(K), t(T)
    v, u = torch.arange(depth.shape[0], device=dev)[:, None] + .5, torch.arange(depth.shape[1], device=dev)[None] + .5
    v, u = torch.broadcast_tensors(v.double(), u.double())
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1) @ T[:, :3].T
    z = _median(torch.where(depth > 0, ray[..., 2] * depth + T[2, 3], 0.).float(), 5)
    s = (z - T[2, 3]) / ray[..., 2]
    x, y = ray[..., 0] * s + T[0, 3], ray[..., 1] * s + T[1, 3]
    up = (z > low) & (_pool((labels >= 0).float(), 9) == 0) & (x > area[0] - .16) & (x < area[1] + .16) & (y > area[2] + .012) & (y < area[3] - .012)
    up = _pool(_pool(up.float(), 5, True), 5) > 0
    core = up & (_pool(z, 3) - _pool(z, 3, True) < step)
    return up.cpu().numpy(), core.byte().cpu().numpy()


class Contact:
    """Contact checks of many grasps on one height map C with the object ids `own`."""

    def __init__(self, tool, C, own, x0, y0, cell, dev):
        self.tool = tool
        self.t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)
        self.C, self.own, self.x0, self.y0, self.cell = self.t(C), self.t(own), x0, y0, cell
        self.maps = self.t(np.stack(checks.height_maps(tool, C, cell)))

    def missing(self, z, rot, i, j):
        """Height by which each grasp is too low for the open gripper to stay clear of everything."""
        P, kind = self.tool.body_points()
        P = self.t(self.tool.tool_axes(rot)) @ self.t(P).T                 # (n, 3, points)
        u, v = torch.round(P[:, 0] / self.cell).long() + self.t(i)[:, None], torch.round(P[:, 1] / self.cell).long() + self.t(j)[:, None]
        ny, nx = self.C.shape
        inside, kind = (u >= 0) & (u < nx) & (v >= 0) & (v < ny), self.t(kind).long()[None]
        there = torch.where(inside, self.maps[kind, v.clamp(0, ny - 1), u.clamp(0, nx - 1)].double(), torch.where(kind == 0, .3, 0.).double())
        return (.003 - (self.t(z)[:, None] + P[:, 2] - there).amin(1)).clamp(min=0).cpu().numpy()

    def closing_hits(self, pos, rot, width, own):
        """See checks.closing_hits."""
        if not len(pos):
            return np.zeros(0, bool)
        y, rise = self.tool.closing_path(width)
        side, across = np.meshgrid((-1., 1.), (-.015, -.005, .005, .015), indexing="ij")
        rise, y, side, across = self.t(rise)[:, None], self.t(y), self.t(side.ravel())[:, None], self.t(across.ravel())[:, None]
        R, pos = self.t(self.tool.tool_axes(rot))[:, :, :, None, None], self.t(pos)
        P = [pos[:, k, None, None] + R[:, k, 0] * -rise + R[:, k, 1] * (side * y) + R[:, k, 2] * across for k in range(3)]     # (n, 8, steps)
        u, v = torch.floor((P[0] - self.x0) / self.cell).long(), torch.floor((P[1] - self.y0) / self.cell).long()
        ny, nx = self.C.shape
        ok = (u >= 0) & (u < nx) & (v >= 0) & (v < ny)
        v, u = v.clamp(0, ny - 1), u.clamp(0, nx - 1)
        h = self.C[v, u]
        hit = ok & (self.own[v, u] != self.t(own)[:, None, None]) & (h > checks.RAISED) & (h > P[2] + checks.SWEEP)
        return (hit.sum((1, 2)) > checks.ALLOW).cpu().numpy()


def cup(scene, pos, R, ids, lip, holder, flat, clear):
    """See tools.SuctionCup: median distance of the lip (points `lip` in the tool frame) from the surface, share of it that lies evenly on the
    object `ids`, and whether the points `holder` come closer than `clear` to anything (None: not tested)."""
    dev, n = scene.device, 1024
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)
    if "maps" not in scene._contact:
        scene._contact["maps"] = [None if a is None else t(a) for a in (scene.H, scene.L, scene.C)]
    H, L, C = scene._contact["maps"]
    ny, nx = H.shape
    pos, R, ids, out = t(pos), t(R), t(ids), []

    def below(p, r, Q):
        P = p[:, None] + torch.einsum("nij,kj->nki", r, Q)
        i, j = torch.floor((P[..., 0] - scene.x0) / scene.cell).long(), torch.floor((P[..., 1] - scene.y0) / scene.cell).long()
        return P[..., 2], (i >= 0) & (j >= 0) & (i < nx) & (j < ny), (j.clamp(0, ny - 1), i.clamp(0, nx - 1))
    lip, holder = t(lip), None if holder is None else t(holder)
    for p, r, o in zip(pos.split(n), R.split(n), ids.split(n)):
        z, ok, at = below(p, r, lip)
        gap = z - torch.where(ok, H[at], 0.).double()
        s = gap.sort(1)[0]
        middle = (s[:, (s.shape[1] - 1) // 2] + s[:, s.shape[1] // 2]) / 2
        share = (ok & (L[at] == o[:, None]) & ((gap - middle[:, None]).abs() <= flat)).double().mean(1)
        hit = torch.zeros(len(p), dtype=torch.bool, device=dev)
        if holder is not None:
            z, ok, at = below(p, r, holder)
            hit = (z - torch.where(ok, C[at], .3).double()).amin(1) < clear
        out.append(torch.stack([middle, share, hit.double()]))
    middle, share, hit = torch.cat(out, 1).cpu().numpy()
    return middle, share, hit > 0
