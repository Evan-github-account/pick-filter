"""Small network that tells which objects have another one lying on them. It sees the height map and the outlines around each object and was trained with
the contact forces of simulated piles. The geometric alternative is checks.covered."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WEIGHTS = next((p for p in (Path(__file__).with_name("weights") / "stacking.pt", Path(__file__).parents[1] / "weights/stacking.pt") if p.exists()),       # installed; repository
               Path(__file__).with_name("weights") / "stacking.pt")
LEAST = 12                                      # cells an object needs


class StackingNet(nn.Module):
    def __init__(self, w=(16, 32, 48, 64)):
        super().__init__()
        c = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU(True))
        self.net = nn.Sequential(c(5, w[0], 1), c(w[0], w[1], 2), c(w[1], w[1], 1), c(w[1], w[2], 2), c(w[2], w[2], 1), c(w[2], w[3], 2), c(w[3], w[3], 1))
        self.head = nn.Sequential(nn.Linear(2 * w[3], 64), nn.SiLU(True), nn.Dropout(.2), nn.Linear(64, 1))

    def forward(self, x):
        y = self.net(x)
        return self.head(torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1))[:, 0]


class Stacking:
    def __init__(self, path, dev):
        d = torch.load(path, map_location="cpu", weights_only=True)
        self.dev, self.cut, self.n, self.step = dev, d["cut"], d["cells"], d["step"]
        net = StackingNet()
        net.load_state_dict(d["net"])
        net.eval()
        for i, s in enumerate(net.net):                             # convolution and normalisation in one step
            net.net[i] = nn.Sequential(nn.utils.fusion.fuse_conv_bn_eval(s[0], s[1]), s[2])
        self.net = net.to(dev)

    @torch.no_grad()
    def __call__(self, H, L, hole, cell):
        """Ids of the objects that another one lies on. H height map, L checks.item_map, hole: cells without depth."""
        j, i = np.nonzero(L >= 0)
        if not len(j):
            return np.zeros(0, int)
        own, h = L[j, i].astype(int), H[j, i]
        n = np.bincount(own)
        ids = np.flatnonzero(n >= LEAST)
        if not len(ids):
            return ids
        order = np.argsort(own, kind="stable")
        part = np.split(h[order], np.cumsum(n)[:-1])
        cen = np.c_[np.bincount(own, i)[ids] / n[ids], np.bincount(own, j)[ids] / n[ids]]
        t = lambda a, d=torch.float32: torch.as_tensor(np.ascontiguousarray(a), device=self.dev).to(d)
        x = self.views(t(H), t(L, torch.long), t(hole, torch.bool), t(ids, torch.long), t(cen), t(np.array([np.median(part[k]) for k in ids])), cell)
        return ids[torch.sigmoid(self.net(x)).cpu().numpy() > self.cut]

    def views(self, H, L, hole, ids, cen, top, cell):
        a = (torch.arange(self.n, device=H.device) + .5 - self.n / 2) * self.step / cell
        i, j = (cen[:, 0, None, None] + a[None, None]).round().long(), (cen[:, 1, None, None] + a[None, :, None]).round().long()
        i, j = torch.broadcast_tensors(i, j)
        ok = (i >= 0) & (j >= 0) & (i < H.shape[1]) & (j < H.shape[0])
        at = j.clamp(0, H.shape[0] - 1), i.clamp(0, H.shape[1] - 1)
        h, l, o = torch.where(ok, H[at], 0.), torch.where(ok, L[at], -1), torch.where(ok, hole[at], True)
        own = l == ids[:, None, None]
        return torch.stack([((h - top[:, None, None]) * 15).clamp(-2, 2), h * 10, own.float(), ((l != -1) & ~own).float(), o.float()], 1)
