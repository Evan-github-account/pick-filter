"""Tools that take objects out of a pile. A tool says which picks it can execute; PickFilter does the rest.

A new tool needs `names` (columns of a pick, starting with x, y, z), and `check(scene, picks, ids)`, which returns the picks, possibly
raised a little, and for each one the index of REASONS (0 = allowed). `outline(pick)` is only needed for drawing. See SuctionCup for a short example."""
import numpy as np

from . import checks, fast

REASONS = ("", "outside the area", "below another object", "contact with something else", "too shallow", "width", "contact while closing", "low score", "lean",
           "no flat surface")
OUTSIDE, BELOW, CONTACT, SHALLOW, WIDTH, CLOSING, SCORE, LEAN, FLAT = range(1, 10)
MARGIN = .003                                   # m between the tool and everything else
GROUND = .006                                   # m, lowest tool point above the support plane


def cells(scene, picks):
    i = np.floor((picks[:, 0] - scene.x0) / scene.cell + 1e-6).astype(int)
    return i, np.floor((picks[:, 1] - scene.y0) / scene.cell + 1e-6).astype(int)


def outside(scene, picks):
    i, j = cells(scene, picks)
    a = scene.area
    return (picks[:, 0] < a[0]) | (picks[:, 0] > a[1]) | (picks[:, 1] <= a[2]) | (picks[:, 1] >= a[3]) | (i < 0) | (j < 0) | (i >= scene.H.shape[1]) | (j >= scene.H.shape[0])


def leaned(yaw, lean):
    """(N,), (N, 2) -> (N, 3, 3), columns approach, opening, across. The tool points straight down, is turned to `yaw` and then leaned
    so that it approaches towards `lean`; the length of the lean is its angle [rad]."""
    yaw, lean = np.asarray(yaw, float), np.asarray(lean, float).reshape(-1, 2)
    c, s, o = np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)
    R = np.stack([np.stack([o, c, s], -1), np.stack([o, s, -c], -1), np.stack([o - 1, o, o], -1)], -2)
    t = np.hypot(lean[:, 0], lean[:, 1])
    x, y = lean[:, 0] / np.maximum(t, 1e-12), lean[:, 1] / np.maximum(t, 1e-12)
    a, b = np.sin(t), 1 - np.cos(t)
    L = np.stack([np.stack([1 - b * x * x, -b * x * y, -a * x], -1), np.stack([-b * x * y, 1 - b * y * y, -a * y], -1),
                  np.stack([a * x, a * y, 1 - b], -1)], -2)
    return L @ R


class JawGripper:
    """Two fingers that close towards each other. A pick is x, y, z (TCP), yaw, lean x, lean y, width.
    Subclasses describe the shape: `opening`, tip_rise_at(width), body_points()."""
    names = ("x", "y", "z", "yaw", "lean_x", "lean_y", "width")
    finger, housing = .008, .018                # m, radius of the points of body_points()

    def __init__(self, min_width=.020, max_width=.125, max_lean=30., min_engage=.014):
        self.min_width, self.max_width = min_width, max_width       # m, distance of the finger tips at contact
        self.max_lean = max_lean                                    # deg from straight down
        self.min_engage = min_engage                                # m the finger tips reach below the top of the object

    def tool_axes(self, rot):
        rot = np.asarray(rot, float).reshape(-1, 3)
        return leaned(rot[:, 0], rot[:, 1:])

    def outline(self, pick):
        """Lines for draw_picks: fingers, bar and approach direction."""
        p, (a, o, _) = pick[:3], self.tool_axes(pick[3:6])[0].T
        side, back = (pick[6] / 2 + .008) * o, -.045 * a
        return [np.array([p - side, p - side + back, p + side + back, p + side]), np.array([p + back, p + 2 * back])]

    def closing_path(self, width):
        """Distances of a finger from the axis, and its height above the TCP there, per pick."""
        y = np.arange(0, self.opening / 2 + .012, .004)
        return y, self.tip_rise_at(np.clip(2 * (y[None] - .012), np.asarray(width)[:, None], self.opening))      # fingers are 12 mm thick

    def check(self, scene, picks, ids):
        picks, lean, code = picks.copy(), np.hypot(picks[:, 4], picks[:, 5]), np.zeros(len(picks), int)
        code[lean > np.radians(self.max_lean) + 1e-6] = LEAN
        code[outside(scene, picks)] = OUTSIDE
        k = np.flatnonzero(code == 0)
        if not len(k):
            return picks, code
        i, j = (v[k] for v in cells(scene, picks))
        z, rot, width = np.maximum(picks[k, 2], GROUND + .017 * np.sin(lean[k])), picks[k, 3:6], picks[k, 6]
        touch = scene.contact(self) if scene.removal else None
        if touch:
            z = z + touch.missing(z, rot, i, j)                     # a little too low: pick higher
        up = z - np.maximum(picks[k, 2], GROUND + .017 * np.sin(lean[k]))
        bad = np.where(up >= .012, CONTACT, np.where(scene.T[j // 2, i // 2] - z <= self.min_engage, SHALLOW,
                       np.where((width >= self.max_width) | (width < self.min_width), WIDTH, 0)))
        picks[k, 2] = z
        if touch:
            n = np.flatnonzero(bad == 0)
            bad[n[touch.closing_hits(picks[k[n], :3], rot[n], width[n], ids[k[n]])]] = CLOSING
        code[k] = bad
        return picks, code


class AngularGripper(JawGripper):
    """Jaws that swing about fixed shafts: the tips move inwards and forward. TCP = lowest point the tips reach while closing."""

    def __init__(self, pivot=.0205, tip_out=.06380595759372229, tip_forward=.09250342880198731, pad=.086, **limits):
        super().__init__(**limits)
        self.pivot, self.pad = pivot, pad                           # m from the gripper axis: jaw shaft, open finger tip
        self.radius, self.angle = float(np.hypot(tip_out, tip_forward)), float(np.arctan2(tip_out, tip_forward))     # tip from the shaft, open
        self.opening = float(self.tip_gap(0.))

    def tip_gap(self, angle):
        """Distance between the finger tips at a jaw angle (0 = open)."""
        return 2 * (self.pivot + self.radius * np.sin(self.angle - angle))

    def tip_rise(self, angle):
        """Height of the finger tips above the TCP."""
        return self.radius * (1 - np.cos(self.angle - angle))

    def jaw_angle(self, width):
        """Jaw angle at which the tips are `width` apart."""
        return self.angle - np.arcsin(np.clip((np.asarray(width) / 2 - self.pivot) / self.radius, -1, np.sin(self.angle)))

    def tip_rise_at(self, width):
        return self.tip_rise(self.jaw_angle(width))

    def body_points(self):
        """Open gripper as points in the tool frame, origin TCP; 0 = finger, 1 = housing."""
        r = float(self.tip_rise(0.))
        tips = [(-r, s * (self.pad + a), b) for s in (-1, 1) for a in (-.006, .006) for b in (-.010, .010)]
        arms = [(-r - .045, s * .058, b) for s in (-1, 1) for b in (-.010, .010)]
        palm = [(-.080, a, b) for a in (-.060, -.030, 0., .030, .060) for b in (-.035, 0., .035)]
        return np.array(tips + arms + palm), np.array([0] * 12 + [1] * 15)


class ParallelGripper(JawGripper):
    """Fingers that move straight towards each other. TCP = middle between the finger tips. Not tested in simulation."""

    def __init__(self, opening=.10, length=.06, palm=.05, max_width=None, **limits):
        super().__init__(max_width=opening if max_width is None else max_width, **limits)
        self.opening, self.length, self.palm = opening, length, palm             # m: largest finger distance, finger length, half width of the housing

    def tip_rise_at(self, width):
        return np.zeros_like(width)

    def body_points(self):
        y = self.opening / 2 + .006
        tips = [(-a, s * y, b) for s in (-1, 1) for a in (0., self.length / 2) for b in (-.008, .008)]
        palm = [(-self.length - self.housing, a, b) for a in np.linspace(-self.palm, self.palm, 5) for b in (-.03, 0., .03)]
        return np.array(tips + palm), np.array([0] * len(tips) + [1] * len(palm))


def disc(radius, step=.004):
    """Points (n, 2) that cover a disc, no further apart than about a cell of the height map."""
    rings = np.linspace(0, radius, max(int(np.ceil(radius / step - 1e-9)), 2) + 1)
    out = []
    for r in rings:
        a = np.arange(max(int(np.ceil(2 * np.pi * r / step)), 8)) if r > 0 else np.zeros(1)
        a = a * 2 * np.pi / len(a)
        out.append(np.stack([r * np.cos(a), r * np.sin(a)], -1))
    return np.vstack(out)


class SuctionCup:
    """Round cup. A pick is x, y, z (centre of the lip on the surface), lean x, lean y. Geometry only: whether the vacuum holds depends on
    the material and weight and is not predicted. Not tested in simulation."""
    names = ("x", "y", "z", "lean_x", "lean_y")

    def __init__(self, radius=.015, body=None, length=.10, flat=.003, cover=.95, max_lean=30.):
        body = radius + .005 if body is None else body              # grows with the cup unless it is given
        if not (radius > 0 and body > 0 and length > radius):
            raise ValueError("radius and body have to be positive and length larger than radius [m]")
        self.radius, self.body, self.length = radius, body, length  # m: lip, holder behind it, distance from the lip to the end of the holder
        self.flat, self.cover, self.max_lean = flat, cover, max_lean             # m of unevenness the lip can follow; share of the lip on the object; deg

    def outline(self, pick):
        """Lines for draw_picks: the lip of the cup in its real size, and its centre."""
        a = np.linspace(0, 2 * np.pi, 49)
        ring = np.stack([0 * a, np.cos(a), np.sin(a)], -1) @ leaned(np.zeros(1), pick[3:5])[0].T
        return [pick[:3] + self.radius * ring, pick[:3] + .1 * self.radius * ring]

    def check(self, scene, picks, ids):
        picks, lean, code = np.array(picks, float), np.hypot(picks[:, 3], picks[:, 4]), np.zeros(len(picks), int)
        code[lean > np.radians(self.max_lean) + 1e-6] = LEAN
        code[outside(scene, picks)] = OUTSIDE
        R, ids = leaned(np.zeros(len(picks)), picks[:, 3:5]), np.asarray(ids)
        back = lambda x, d: np.c_[np.full(len(d), -x), d]           # points x behind the lip
        a = np.arange(max(int(np.ceil(2 * np.pi * self.body / .004)), 8))
        edge = self.body * np.stack([np.cos(a * 2 * np.pi / len(a)), np.sin(a * 2 * np.pi / len(a))], -1)
        lip = back(0., disc(self.radius))
        holder = np.vstack([back(self.radius, disc(self.body))] + [back(x, edge) for x in np.arange(self.radius + .01, self.length, .01)]) if scene.removal else None
        k = np.flatnonzero(code == 0)
        if not len(k):
            return picks, code
        # the lip lies on one smooth surface of the object, and the holder stays clear, a leaned one also of the object itself
        middle, share, hit = (self._probe if scene.device == "cpu" else fast.cup)(scene, picks[k, :3], R[k], ids[k], lip, holder, self.flat, MARGIN)
        code[k] = np.where(np.abs(middle) > 2 * self.flat, SHALLOW, np.where(share < self.cover, FLAT, np.where(hit, CONTACT, 0)))     # SHALLOW: does not reach the surface, or is inside the object
        return picks, code

    def _probe(self, scene, pos, R, ids, lip, holder, flat, clear):
        """See fast.cup, which does the same on a graphics card."""
        P = pos[:, None] + np.einsum("nij,kj->nki", R, lip)
        h, own, inside = scene.at(P)
        gap = P[..., 2] - h.astype(float)
        middle = np.median(gap, 1)
        share, hit = (inside & (own == ids[:, None]) & (np.abs(gap - middle[:, None]) <= flat)).mean(1), np.zeros(len(pos), bool)
        k = np.flatnonzero((np.abs(middle) <= 2 * flat) & (share >= self.cover))                            # the others are refused anyway
        if holder is not None and len(k):
            P = pos[k, None] + np.einsum("nij,kj->nki", R[k], holder)
            hit[k] = (P[..., 2] - scene.at(P, solid=True)[0]).min(1) < clear
        return middle, share, hit
