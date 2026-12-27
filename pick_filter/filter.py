"""Which picks can be executed without disturbing the pile?"""
import warnings

import cv2
import numpy as np

from . import checks
from .scene import CELL, Scene, height_map, segment
from .tools import BELOW, REASONS, SCORE, AngularGripper

REMOVAL = ("model", "geometry", None)


class PickFilter:
    """tool:    what takes the objects: AngularGripper (default), ParallelGripper, SuctionCup or a class of your own
    removal: "model":    objects below others are found by a small network, contact of the tool by its shape
             "geometry": objects below others are found by comparing heights, contact as above
             None:       no test for stacking and contact; only area, lean and what the tool can hold
    device:  "cuda" or "cpu"; default: graphics card if there is one
    weights: file of the network for "model"; default: the one of this package. If it cannot be loaded, a warning is given and "geometry" is
             used instead; `removal` then says so."""

    def __init__(self, tool=None, removal="model", device=None, weights=None):
        import torch
        self.tool, self.removal = AngularGripper() if tool is None else tool, method(removal)
        self.device = "cuda" if (torch.cuda.is_available() if device is None else str(device).startswith("cuda")) else "cpu"
        self._weights, self._stacking = weights, None
        self.removal = self._usable(self.removal)

    def scene(self, depth, K, T, area, labels=None, unknown=True, removal="as set"):
        """depth (h, w) [m], 0 = none; K (3, 3); T (3, 4) camera optical frame -> support plane, z up; area (x min, x max, y min, y max)
        in which picks are wanted; labels (h, w): object id per pixel, -1 = none; unknown: also find objects without a label;
        removal: another method for this scene."""
        depth, K, T = np.asarray(depth, np.float32), np.asarray(K, float).reshape(3, 3), np.asarray(T, float).reshape(3, 4)
        labels = np.full(depth.shape, -1, np.int16) if labels is None else np.asarray(labels, np.int16)
        if unknown:
            labels = segment(depth, labels, K, T, area, device=self.device)[0]
        return self.prepare(Scene(*height_map(depth, labels, K, T, area, self.device), area, labels, device=self.device), self.removal if removal == "as set" else removal)

    def prepare(self, s, removal):
        """Fills in what the tests need. Also to change the method of an existing scene."""
        H, L = s.H, s.L
        full, C, own, below = L, H, L, np.zeros(0, int)
        removal = self._usable(method(removal))
        if removal:
            full = checks.item_map(H, L)
            C, own = checks.solid(H, full, s.hole)
            below = checks.covered(H, full) if removal == "geometry" else self._stacking(H, full, s.hole, CELL)
        top = cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((3, 3)))[::2, ::2]
        free = np.unique(top[(top >= 0) & ~np.isin(top, below)])
        return Scene(H, s.hole, L, s.x0, s.y0, s.area, s.labels, removal, below, free, C, own, cv2.dilate(H, np.ones((5, 5)))[::2, ::2], s.device)

    def _usable(self, removal):
        """The method itself, or "geometry" if the network is wanted but cannot be loaded."""
        if removal != "model" or self._stacking is not None:
            return removal
        try:
            from .stacking import WEIGHTS, Stacking
            self._stacking = Stacking(self._weights or WEIGHTS, self.device)
        except Exception as e:                                      # missing, damaged or unsuitable file
            warnings.warn(f'removal="model" is not available ({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ""}); using removal="geometry" instead', stacklevel=3)
            return "geometry"
        return removal

    def check(self, scene, picks, ids, score=None, min_score=0.):
        """picks (n, columns of the tool), ids (n,) object of each pick -> the picks, some of them raised a little, and for each one the
        index of REASONS (0 = allowed)."""
        picks, ids = np.asarray(picks, float).reshape(-1, len(self.tool.names)), np.asarray(ids, int)
        if not len(picks):
            return picks, np.zeros(0, int)
        picks, code = self.tool.check(scene, picks, ids)
        if score is not None:
            code[(code != 1) & (np.asarray(score) <= min_score)] = SCORE
        code[(code != 1) & ~np.isin(ids, scene.free)] = BELOW
        return picks, code

    def choose(self, scene, picks, ids, score, per_object=3, most=200, min_score=0., near=.025):
        """The allowed picks with the highest scores, best first: at most `per_object` for each object and two within `near` [m].
        Returns picks, ids, score."""
        picks, code = self.check(scene, picks, ids, score, min_score)
        ids, score = np.asarray(ids, int), np.asarray(score, float)
        keep, count, close = [], {}, np.zeros(len(picks), int)
        for n in np.argsort(-score, kind="stable"):                 # equal scores: always the same order
            if len(keep) >= most:
                break
            if code[n] or close[n] >= 2 or count.get(ids[n], 0) >= per_object:
                continue
            keep.append(n)
            count[ids[n]] = count.get(ids[n], 0) + 1
            close += ((picks[:, :2] - picks[n, :2]) ** 2).sum(1) < near ** 2
        return picks[keep], ids[keep], score[keep]


def method(removal):
    if removal not in REMOVAL:
        raise ValueError(f"removal must be one of {REMOVAL}, not {removal!r}")
    return removal
