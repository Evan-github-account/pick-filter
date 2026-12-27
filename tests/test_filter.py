from pathlib import Path

import numpy as np
import pytest

from pick_filter import REASONS, AngularGripper, ParallelGripper, PickFilter, SuctionCup
from pick_filter.__main__ import main
from pick_filter.draw import draw_picks
from pick_filter.tools import BELOW, CONTACT, FLAT

ROOT = Path(__file__).resolve().parents[1]
K, T = np.array([[500., 0, 320], [0, 500, 180], [0, 0, 1]]), np.array([[0., -1, 0, 0], [-1, 0, 0, 0], [0, 0, -1, 1.]])
AREA = (-.15, .15, -.25, .25)


def example(n):
    s = np.load(ROOT / f"examples/scene_{n}.npz")
    return s["depth"].astype(np.float32) / 1000, s["K"], s["T"], s["area"], s["labels"]


def table(*boxes):
    """Depth image of boxes (x0, x1, y0, y1, height) seen from 1 m above; later boxes lie on top."""
    v, u = np.indices((360, 640)) + .5
    depth, labels = np.ones((360, 640), np.float32), np.full((360, 640), -1, np.int16)
    for n, (x0, x1, y0, y1, h) in enumerate(boxes):
        z = 1 - h
        x, y = -(v - 180) * z / 500, -(u - 320) * z / 500
        k = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        depth[k], labels[k] = z, n
    return depth, K, T, AREA, labels


def random_picks(scene, tool, n=400):
    rng = np.random.default_rng(0)
    j, i = np.nonzero(scene.L >= 0)
    k = rng.choice(len(j), n)
    x, y, z = scene.x0 + (i[k] + .5) * scene.cell, scene.y0 + (j[k] + .5) * scene.cell, scene.H[j[k], i[k]]
    lean = rng.uniform(-.3, .3, (n, 2))
    if isinstance(tool, SuctionCup):
        return np.c_[x, y, z, lean], scene.L[j[k], i[k]]
    return np.c_[x, y, z - .03, rng.uniform(0, np.pi, n), lean, rng.uniform(.03, .09, n)], scene.L[j[k], i[k]]


@pytest.mark.parametrize("removal", ["model", "geometry"])
def test_lower_object_is_found(removal):
    s = PickFilter(removal=removal, device="cpu").scene(*table((-.08, .08, -.10, .10, .05), (-.04, .04, -.04, .04, .11), (.10, .14, .15, .20, .05)))
    assert list(s.below) == [0] and set(s.free) == {1, 2}


def test_contact_with_a_neighbour():
    f = PickFilter(device="cpu")
    along_x, along_y = [0, 0, .03, 0, 0, 0, .05], [0, 0, .03, np.pi / 2, 0, 0, .05]          # direction in which the jaws open
    alone = f.scene(*table((-.05, .05, -.025, .025, .06)))
    close = f.scene(*table((-.05, .05, -.025, .025, .06), (-.05, .05, .04, .12, .06)))      # neighbour 15 mm beside it in y
    assert f.check(alone, [along_x, along_y], [0, 0])[1].tolist() == [0, 0]
    assert f.check(close, [along_x, along_y], [0, 0])[1].tolist() == [0, CONTACT]


def test_suction():
    f = PickFilter(SuctionCup(), device="cpu")
    s = f.scene(*table((-.08, .08, -.10, .10, .05), (-.04, .04, -.04, .04, .11)))
    _, code = f.check(s, [[0, 0, .11, 0, 0], [.035, 0, .11, 0, 0], [.065, .07, .05, 0, 0]], [1, 1, 0])
    assert code[0] == 0 and code[1] == FLAT and code[2] == BELOW


@pytest.mark.parametrize("tool", [AngularGripper(), ParallelGripper(), SuctionCup()], ids=lambda t: type(t).__name__)
def test_every_tool(tool):
    f = PickFilter(tool, device="cpu")
    s = f.scene(*example(1))
    picks, ids = random_picks(s, tool)
    out, code = f.check(s, picks, ids)
    assert out.shape == picks.shape and (code == 0).any() and code.max() < len(REASONS) and not np.isin(ids[code == 0], s.below).any()
    blank = np.zeros((360, 640, 3), np.uint8)
    assert draw_picks(blank, tool, out[:20], *example(1)[1:3], code=code[:20]).any()
    best, own, score = f.choose(s, picks, ids, np.linspace(0, 1, len(picks)))
    assert len(best) and (np.diff(score) <= 0).all() and np.unique(own, return_counts=True)[1].max() <= 3


def test_no_removal():
    a, b = PickFilter(device="cpu"), PickFilter(removal=None, device="cpu")
    s, t = a.scene(*example(1)), b.scene(*example(1))
    picks, ids = random_picks(s, a.tool)
    assert len(t.below) == 0 and (b.check(t, picks, ids)[1] == 0).sum() > (a.check(s, picks, ids)[1] == 0).sum()
    with pytest.raises(ValueError):
        PickFilter(removal="other")


@pytest.mark.parametrize("n", [1, 2, 3])
def test_gpu_code_gives_the_same(n):
    """The torch version of the geometry (used with a GPU, here on the CPU) against the numpy version."""
    from pick_filter import checks, fast, scene
    depth, k, t, area, labels = example(n)
    bare = np.full(depth.shape, -1, np.int16)
    x, y = scene._raised(depth, bare, k, t, area, .014, .012), fast.raised(depth, bare, k, t, area, .014, .012, "cpu")
    assert all(np.array_equal(p > 0, q > 0) for p, q in zip(x, y))
    a = scene.height_map(depth, labels, k, t, area)
    f = PickFilter(device="cpu")
    s = f.scene(depth, k, t, area, labels)
    b = fast.height_map(depth, labels, k, t, s.x0, s.y0, s.H.shape[1], s.H.shape[0], s.cell, "cpu")
    assert np.allclose(a[0], b[0], atol=1e-6) and np.array_equal(a[2], b[2])
    picks, ids = random_picks(s, f.tool)
    i, j = np.floor((picks[:, 0] - s.x0) / s.cell).astype(int), np.floor((picks[:, 1] - s.y0) / s.cell).astype(int)
    x, y = checks.Contact(f.tool, s.C, s.own, s.x0, s.y0, s.cell), fast.Contact(f.tool, s.C, s.own, s.x0, s.y0, s.cell, "cpu")
    assert np.allclose(x.missing(picks[:, 2], picks[:, 3:6], i, j), y.missing(picks[:, 2], picks[:, 3:6], i, j), atol=1e-6)
    g = picks[:, :3], picks[:, 3:6], picks[:, 6], ids
    assert np.array_equal(x.closing_hits(*g), y.closing_hits(*g))


def test_command_line(tmp_path):
    for tool, name in (("angular", "gripper"), ("suction", "suction")):
        main([str(ROOT / "examples/scene_1.npz"), "--picks", str(ROOT / f"examples/picks_{name}.csv"), "--tool", tool, "--out", str(tmp_path / "out.csv"),
              "--draw", str(tmp_path / "out.png"), "--device", "cpu"])
        rows = (tmp_path / "out.csv").read_text().splitlines()
        assert rows[0].endswith("allowed,reason") and {r.split(",")[-2] for r in rows[1:]} == {"0", "1"} and (tmp_path / "out.png").stat().st_size > 1000


def test_empty_scene():
    f = PickFilter(device="cpu")
    depth, k, t, area, _ = example(1)
    s = f.scene(np.zeros_like(depth), k, t, area)
    assert len(s.free) == 0 and len(f.check(s, np.zeros((0, 7)), [])[1]) == 0


def test_geometry_if_there_is_no_model(tmp_path):
    (tmp_path / "bad.pt").write_bytes(b"nothing")
    for name in ("missing.pt", "bad.pt"):
        with pytest.warns(UserWarning, match="using removal=\"geometry\""):
            f = PickFilter(device="cpu", weights=tmp_path / name)
        s, t = f.scene(*example(1)), PickFilter(removal="geometry", device="cpu").scene(*example(1))
        assert f.removal == s.removal == "geometry" and np.array_equal(s.below, t.below)
