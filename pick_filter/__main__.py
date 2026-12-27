"""Test picks from a file, without writing code.

    pick-filter scene.npz                          only list the objects that lie below others
    pick-filter scene.npz --picks picks.csv        also test picks; columns: id, then those of the tool, optionally score
    pick-filter scene.npz --picks picks.csv --draw picks.png
    pick-filter scene.npz --picks picks.csv --tool suction --set radius=.020 flat=.002

scene.npz: depth [mm], K, T, area and optionally labels, rgb. Result: one line per pick, or a .csv with --out."""
import argparse
import csv
import sys

import numpy as np

from . import REASONS, AngularGripper, ParallelGripper, PickFilter, SuctionCup

TOOLS = {"angular": AngularGripper, "parallel": ParallelGripper, "suction": SuctionCup}


def main(args=None):
    ap = argparse.ArgumentParser(prog="pick-filter", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--picks", help=".csv with a header")
    ap.add_argument("--tool", choices=TOOLS, default="angular")
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="sizes and limits of the tool in m and deg, for example radius=.020 for a suction cup of 40 mm")
    ap.add_argument("--removal", choices=["model", "geometry", "none"], default="model")
    ap.add_argument("--device", choices=["cuda", "cpu"])
    ap.add_argument("--out", help=".csv for the result")
    ap.add_argument("--draw", help=".png: allowed picks blue, the others grey")
    a = ap.parse_args(args)
    try:
        tool = TOOLS[a.tool](**{k: float(v) for k, v in (x.split("=") for x in a.set)})
    except (TypeError, ValueError) as e:
        ap.error(f"--set: {e}")
    s = np.load(a.scene)
    f = PickFilter(tool, None if a.removal == "none" else a.removal, a.device)
    scene = f.scene(s["depth"].astype(np.float32) / 1000, s["K"], s["T"], s["area"], s["labels"] if "labels" in s else None)
    print("free:", *scene.free, "\nbelow another object:", *scene.below, file=sys.stderr)
    if not a.picks:
        return
    with open(a.picks, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    lack = {"id", *f.tool.names} - set(rows[0] if rows else {"id", *f.tool.names})
    if lack:
        ap.error(f"{a.picks} has no column {', '.join(sorted(lack))}")
    score = np.array([float(r["score"]) for r in rows]) if rows and "score" in rows[0] else None
    picks, code = f.check(scene, np.array([[float(r[n]) for n in f.tool.names] for r in rows]), [int(r["id"]) for r in rows], score)
    out = open(a.out, "w", newline="", encoding="utf-8") if a.out else sys.stdout
    w = csv.writer(out)
    w.writerow(["id", *f.tool.names, "allowed", "reason"])
    w.writerows([r["id"], *(f"{v:.4f}" for v in p), int(c == 0), REASONS[c]] for r, p, c in zip(rows, picks, code))
    if a.out:
        out.close()
    if a.draw:
        import cv2

        from .draw import draw_picks
        d = s["depth"].astype(np.float32)
        rgb = s["rgb"] if "rgb" in s else cv2.cvtColor(cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U), cv2.COLOR_GRAY2RGB)
        cv2.imencode(".png", draw_picks(rgb, f.tool, picks, s["K"], s["T"], score, code)[..., ::-1])[1].tofile(a.draw)


if __name__ == "__main__":
    main()
