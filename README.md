# Pick Filter

**Take objects out of a pile without disturbing it: stacking and contact tests for grippers and suction cups, from one depth image**

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)

![Overview](figures/teaser.png)

*From left to right: the depth input shown as height; objects that lie below others (orange) and free objects (blue); picks for a gripper and for a suction cup. Blue picks are allowed, grey ones would disturb the pile or cannot be executed.*

## Abstract

A robot that picks from a pile should move only the object it takes. Pulling out an object from below, or touching a neighbour with the open gripper, shifts the pile, and every pose measured before is wrong. Pick Filter decides which picks avoid this. It takes a depth image and picks from any source, finds the objects that lie below others with a small network, and tests the shape of the tool against the surroundings. It returns the picks that can be executed and a reason for each of the others. In 180 simulated piles, the share of picks that moved another object by more than 5 cm fell from 26.7 % to 13.0 %, and no pick took another object along. The filter works with any grasp or suction method and has not been tested on a real robot yet.

## Contents

[Installation](#installation) · [Pretrained model](#pretrained-model) · [Quick start](#quick-start) · [Method](#method) · [Tools](#tools) · [Stacking network](#stacking-network) · [Results](#results) · [Speed](#speed) · [Interface](#interface) · [Projects that use it](#projects-that-use-it) · [Repository](#repository) · [Limitations](#limitations) · [License](#license)

## Installation

Requires Python 3.9 or newer. For a GPU, first install the matching build of [PyTorch](https://pytorch.org/get-started/locally/). Then:

```
pip install git+https://github.com/Evan-github-account/pick-filter
```

To run the examples, clone the repository and use `pip install -e .` in its folder. The trained model is part of the package.

## Pretrained model

| Model | File | Parameters | Size |
|---|---|---|---|
| Stacking network | [`weights/stacking.pt`](weights/stacking.pt) | 0.12 M | 0.5 MB |

It is installed with the package and loaded automatically with `removal="model"`, the default. The same file can be downloaded from the [releases](https://github.com/Evan-github-account/pick-filter/releases). Weights of your own are used with `PickFilter(weights="my_stacking.pt")`. Training data, results and limits are described in the [model card](MODEL_CARD.md).

## Quick start

On the command line, with the example picks:

```
pick-filter examples/scene_1.npz
pick-filter examples/scene_1.npz --picks examples/picks_gripper.csv --draw gripper.png
pick-filter examples/scene_1.npz --picks examples/picks_suction.csv --tool suction --draw suction.png
```

The first command lists the objects that lie below others. The others also test picks and draw them.

In Python:

```python
from pick_filter import REASONS, PickFilter, SuctionCup

f = PickFilter(tool=SuctionCup(radius=.015))
scene = f.scene(depth, K, T, area, labels)
picks, code = f.check(scene, picks, ids)          # code 0 = allowed
print([REASONS[c] for c in code])
```

The arguments and results are described in [Interface](#interface).

## Method

![Examples](figures/fig1_examples.png)

**Figure 1. The three example scenes.** Top: objects below others. Middle and bottom: for every object its best allowed pick, or a grey one if none is allowed. Objects without a mark have no pick in the picture.

| Step | Test | Pick is removed when |
|---|---|---|
| 1. Height map | The depth image becomes a map of 4 mm cells with an object id per cell. Objects without a label are found at height steps | never |
| 2. Hidden areas | Cells the camera cannot see get the height of the highest cell beside them | never; this makes the next steps careful |
| 3. Stacking | A small network looks at the heights and outlines around each object | the object lies below another one |
| 4. Contact | The shape of the open tool is placed at the pick and compared with the height map | the tool would touch something |
| 5. Closing | Grippers only: the finger tips are followed from open to closed | a finger would sweep into another object |
| 6. Limits | Area, lean, and what the tool can hold | see [Tools](#tools) |

A pick that is only slightly too low for the gripper is raised by up to 12 mm instead of being removed. Therefore `check` also returns the picks.

**Check before you choose.** Filter all picks first and take the best of those that are left. If only the pick with the highest score is checked, an object is lost although another pick on it may be possible. `choose` does both in this order.

**Choosing the method for step 3:**

```python
PickFilter(removal="model")        # default: the network
PickFilter(removal="geometry")     # compares the heights on both sides of the outline: below if something else is more than 1 cm higher along more than 12 % of it
PickFilter(removal=None)           # no stacking, contact and closing tests; only the limits
```

If the network cannot be loaded, a warning is given and `"geometry"` is used. With `None`, a returned pick may disturb the pile, so use it only with a check of your own.

## Tools

| | `AngularGripper` | `ParallelGripper` | `SuctionCup` |
|---|---|---|---|
| Pick | x, y, z, yaw, lean x, lean y, width | x, y, z, yaw, lean x, lean y, width | x, y, z, lean x, lean y |
| Position | lowest point the finger tips reach | middle between the finger tips | centre of the lip, on the surface |
| Limits | opening 20 to 125 mm, 14 mm deep | opening of your gripper, 14 mm deep | 95 % of the lip on the object, uneven by 3 mm at most |
| Drawn as | fingers and bar | fingers and bar | circle in the size of the cup |
| Status | tested in simulation | not tested | not tested |

All sizes are arguments in metres, for example `ParallelGripper(opening=.08, length=.05)` or `SuctionCup(radius=.02, flat=.002)`; on the command line `--tool suction --set radius=.02 flat=.002`. The largest lean is 30° unless you change `max_lean`.

The size of a suction cup counts in every test:

| Argument | Meaning | Default |
|---|---|---|
| `radius` | radius of the lip; the whole area has to lie on the object and be even | 15 mm (cup of 30 mm) |
| `body` | radius of the holder behind the lip, which must not touch anything | `radius` + 5 mm |
| `length` | distance from the lip to the end of the holder | 100 mm |
| `flat` | unevenness the lip can follow | 3 mm |
| `cover` | share of the lip that has to lie on the object | 0.95 |

The height map has cells of 4 mm, so cups with a radius below about 6 mm are tested less precisely.

Other grippers can be derived from `JawGripper`, which needs the opening, the finger path and a few points on the body.

For any other tool, write a class with `names` and `check`:

```python
import numpy as np
from pick_filter.tools import FLAT                 # reason "no flat surface"

class Magnet:
    names = ("x", "y", "z")                        # columns of a pick

    def check(self, scene, picks, ids):            # -> picks, index of REASONS per pick (0 = allowed)
        height, own, inside = scene.at(picks)      # height map and object id below any points
        return picks, np.where(inside & (own == ids), 0, FLAT)
```

`PickFilter` adds the stacking test itself. `scene.at(points, solid=True)` gives the careful heights for contact tests.

## Stacking network

![Stacking network](figures/fig2_stacking_network.png)

**Figure 2. Stacking network.** Input: five maps around each object, namely its height relative to the object and above the ground, the outline of the object, the outlines of the others, and cells without depth (three are shown). Every solid is a feature map with its number of channels and its size. Right: two objects of an example scene (blue) with their neighbours (orange).

The network has 0.12 M parameters. It was trained on 27,867 objects in 2,750 simulated piles. The contact forces in the simulator gave the labels: an object lies below another one if it carries more than 20 % of the other's weight. It does not depend on the tool.

## Results

All tests are simulations with contact physics. The piles contain packaging and household objects, construction and demolition material, or unusual shapes that were never used for training.

**Does the pile stay in place?** An angular gripper picked every object that had a pick left, each time from the untouched pile, with a random position error (standard deviation 12 mm, 6 mm and 6°) and recorded movements of a robot arm. The picks came from [Grasp Diffusion](https://github.com/Evan-github-account/grasp-diffusion). The test uses 60 new piles per group.

![Disturbance](figures/fig3_disturbance.png)

**Figure 3. Picks from 180 simulated piles.** Lines show 95 % confidence intervals.

| Another object moved by more than 5 cm | No removal | Geometry | Model |
|---|---|---|---|
| Household and packaging | 29.2 % of 561 | 15.8 % of 374 | 16.1 % of 378 |
| Construction and demolition | 26.3 % of 494 | 13.3 % of 339 | 11.2 % of 321 |
| Unusual shapes | 24.7 % of 616 | 13.8 % of 493 | 11.7 % of 477 |
| **All** | **26.7 % of 1,671** | **14.3 % of 1,206** | **13.0 % of 1,176** |

The filter halves the disturbance. The price is fewer picks per image: about 30 % of the objects have to wait until those above or beside them are gone. The difference between the two methods is small (1.3 points, 95 % interval 0.4 to 2.1). Reasons for the remaining 13 % may be neighbours that lean on the object, and contact caused by the position error; they were not measured separately.

**Are objects below others found?** In 300 further piles:

| Objects | Found by geometry | Found by the model | False alarms, geometry | False alarms, model |
|---|---|---|---|---|
| Household and packaging | 93 of 147 | 116 of 147 | 89 of 938 | 77 of 938 |
| Construction and demolition | 148 of 212 | 191 of 212 | 41 of 778 | 37 of 778 |
| Unusual shapes | 93 of 143 | 113 of 143 | 42 of 905 | 42 of 905 |
| **All** | **334 of 502 (67 %)** | **420 of 502 (84 %)** | **172 of 2,621 (6.6 %)** | **156 of 2,621 (6.0 %)** |

`python scripts/evaluate.py` recomputes the numbers from `results/`.

## Speed

With a GPU, the height map, the search for unlabelled objects, the stacking network and the contact tests of the grippers run on it. Small steps remain on the CPU because they are faster there, for example the median filter and connected regions. The suction cup is tested on the CPU. Without a GPU everything runs on the CPU, with the same result up to rounding.

| 640 × 360 depth image, about 30 objects | GPU | CPU |
|---|---|---|
| Prepare the scene, labels given | 14 ms | 50 ms |
| The same, and find objects without a label | 25 ms | 76 ms |
| Check 1,440 gripper picks | 4 ms | 7 ms |

Median on a laptop with an RTX 3050 Ti. For a few hundred picks or fewer, checking takes about 3 ms on either.

Suction cups are tested on the GPU as well: 1,440 picks take about 10 ms for any size of the cup, and 20 to 100 ms on the CPU. These two were measured while the computer was busy.

## Interface

`PickFilter(tool=AngularGripper(), removal="model", device=None, weights=None)`

`scene(depth, K, T, area, labels=None, unknown=True)`

| Input | Meaning |
|---|---|
| `depth` | (h, w), metres, 0 = no measurement |
| `K` | (3, 3) camera matrix |
| `T` | (3, 4) transform from the camera's optical frame to the support plane, z up, plane at z = 0 |
| `area` | (x min, x max, y min, y max) in which picks are wanted, metres |
| `labels` | optional (h, w), object id per pixel, −1 = none |
| `unknown` | also find objects without a label in the depth image |

The result has, among others, `below` and `free` (object ids), `labels`, and the height map `H`.

| Method | Result |
|---|---|
| `check(scene, picks, ids, score=None, min_score=0)` | the picks, some raised a little, and the index of `REASONS` for each one |
| `choose(scene, picks, ids, score, per_object=3)` | allowed picks with the highest scores, best first, with ids and scores; at most two within 25 mm |
| `prepare(scene, removal)` | the same scene with another method |
| `draw.draw_picks(rgb, tool, picks, K, T, score, code)` | the image with all picks |

Positions are metres in the support plane, z up. `yaw` and `lean` are radians; the lean is the direction and angle by which the approach differs from straight down.

## Projects that use it

[Grasp Diffusion](https://github.com/Evan-github-account/grasp-diffusion) and [Grasp RL](https://github.com/Evan-github-account/grasp-rl) generate grasps for a gripper and install this package for their collision and stacking removal.

## Repository

```
pick_filter/       scene.py (depth image to height map), stacking.py and checks.py (tests), fast.py (the same on a GPU), tools.py, filter.py, draw.py
weights/           stacking.pt, the trained stacking network
examples/          three simulated scenes, example picks for a gripper and a suction cup
MODEL_CARD.md      the stacking network: training, evaluation, limits
results/           evaluation data behind Figure 3 and the tables
scripts/           evaluation
figures/           all figures (PNG)
tests/             automatic tests
```

Run the tests with `pip install -e ".[dev]"` and `python -m pytest`. See [CONTRIBUTING.md](CONTRIBUTING.md) if you want to contribute.

## Limitations

- Not yet tested on a real robot. Expect a gap between simulated and real depth images, friction and object weight.
- The stacking network misses about one in six objects that lie below another one, because one view from above does not always show what lies on what.
- Only the angular gripper has been tested in simulation, not the parallel gripper and the suction cup.
- For suction, only geometry is tested. Whether the vacuum holds depends on the material, holes and weight.
- Made for a camera that looks down on a flat surface. Only the tool is tested, not the robot arm behind it.
- The training code and training data are not included.

## License

The code, weights, example scenes and figures are released under the [Apache License 2.0](LICENSE). You may use, modify and redistribute them, including commercially, if you keep the licence and copyright notices and state your changes. They come without warranty.
