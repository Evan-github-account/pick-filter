# Model card: stacking network

| | |
|---|---|
| Task | Decides for every object in a depth image whether another object lies on it |
| File | `pick_filter/stacking.pt`, 0.12 M parameters, 0.5 MB |
| Input | five maps of 56 × 56 cells of 5 mm around each object: height relative to the object, height above the ground, its outline, the outlines of the others, cells without depth |
| Output | probability per object; the threshold is stored with the weights |
| License | [Apache License 2.0](LICENSE) |

## Intended use

Leaving out objects whose removal would shift the pile, before a robot picks with a gripper or a suction cup. Not intended as the only protection where a wrong decision can harm people or equipment.

## Training

27,867 objects in 2,750 simulated piles with household objects, packaging, construction and demolition material, and unusual shapes. Labels come from the contact forces in the simulator: an object counts as lying below another one if it carries more than 20 % of the other's weight. The depth images contain simulated noise and missing regions.

## Evaluation

300 new simulated piles: 420 of 502 objects below others found, 156 false alarms among 2,621 other objects. The geometric method finds 334 with 172 false alarms. The effect on the pile is described in the [README](README.md#results).

## Limitations

- Trained and tested only in simulation, with a camera looking down on a flat surface.
- Misses about one in six objects below others.
- Needs the outline of every object, from a detector or from the search built into the package. Wrong outlines lead to wrong decisions.
