"""Recomputes the numbers of the README from results/.

disturbance_test.csv: one simulated pick per line, each from the untouched pile. stacking_test.csv: every object of 300 piles, and who found it.
"""
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
GROUPS = ("household", "construction", "unseen", "all")


def rows(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def main():
    r = rows("disturbance_test.csv")
    print("best pick of every object that has one left")
    for g in GROUPS:
        for m in ("without_removal", "with_geometry", "with_model"):
            k = [x for x in r if g in (x["objects"], "all") and x[f"chosen_{m}"] == "1"]
            share = lambda c: 100 * np.mean([int(x[c]) > 0 for x in k])
            print(f"  {g:<13}{m:<16}{len(k):5} picks, {share('picked'):.1f} % successful, others moved > 2 cm {share('others_moved_2cm'):.1f} %, "
                  f"> 5 cm {share('others_moved_5cm'):.1f} %, taken along {share('others_taken_along'):.1f} %")
    r = rows("stacking_test.csv")
    print("\nobjects below another one, found by geometry / model (true: carries more than 20 % of the weight of another object)")
    for g in GROUPS:
        k = [x for x in r if g in (x["objects"], "all")]
        y = np.array([float(x["carried_share_of_weight"]) > .2 for x in k])
        p = [np.array([x[m] == "1" for x in k]) for m in ("geometry_below", "model_below")]
        print(f"  {g:<13} found " + " / ".join(f"{(q & y).sum()} of {y.sum()}" for q in p) + "   false alarms " + " / ".join(f"{(q & ~y).sum()} of {(~y).sum()}" for q in p))


if __name__ == "__main__":
    main()
