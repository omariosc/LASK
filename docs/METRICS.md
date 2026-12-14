# Development metrics

Use the **synthetic** JSON fixtures in [examples](../examples). These conventions support local development. They do not define the final container contract, official exclusions, latency gates, tie-breakers or leaderboard. See [evaluation plans](https://laskchallenge.org/evaluation).

```sh
for task in pose gestures graph skill
do
  lask score "$task" "examples/$task.ref.json" "examples/$task.pred.json"
done
```

From Python, call `evaluate(task, reference, predictions)` from `lask_tools` with parsed dictionaries. Use identical, nonempty sets of record keys. Duplicate JSON keys are rejected by the CLI. Undefined denominators give JSON null. Invalid inputs exit 2. Validate outputs before treating a run as successful.

## 01 · Pose

Each trial has `left` and `right` maps keyed by frame. Each value is [x, y, z, qw, qx, qy, qz] in mm and unitless quaternion components. References also require a group string. Use the same calibrated coordinate frame for both inputs. Score only eligible timestamps and include every reference timestamp on the matching side. We reject non-finite values and quaternion norms more than 0.01 from unity. Translation is Euclidean distance. Rotation in degrees is twice the arccosine of the absolute clipped dot product after normalisation. Thus q and −q agree. Average over frames, tools, trials and finally groups with equal weight at each stage.

## 02 · Gestures

Per trial supply independent left and right lists of [start, end, label] in integer frame indices. Use sorted, disjoint intervals with inclusive starts and exclusive ends. Labels are idle, reach, nudge, grasp, transfer, place and drop. The scorer accepts gaps for unscored spans. For dense predictions merge contiguous equal labels first. Match within trial, side and class at temporal intersection over union ≥ 0.50. Optimise the number of matches first, then total overlap. Pool matches, extras and misses per class. Macro F1 averages 2TP/(2TP+FP+FN) over classes present in either input. The fixture misses one of three classes and scores 2/3.

## 03 · Scene graph

Key each frame by a unique trial/frame string. Provide `shape` [height, width], `nodes` mapping IDs to class and nonempty unique pixel indices (y × width + x), and `edges` as directed [source, relation, destination] triples. A grasper holds a peg or a post supports a peg. Indexing starts at zero. Maximum 256 nodes per frame. Match same-class masks one to one using the same optimisation as gestures and a local IoU threshold of 0.50. Map predicted IDs through the matching before counting exact directed triples. Compute macro F1 over observed relations. Mean mask Dice includes each unmatched instance as zero. The perfect fixture deliberately renames nodes.

## 04 · Skill

Supply one eligible overall mean per trial in [1, 5] and one predicted integer grade. Never supply individual ratings. Round reference means half up for quadratic-weighted kappa. Kappa compares observed squared disagreement to independent-marginal expected disagreement. A zero expected disagreement yields null. For mean absolute error compare the integer prediction to the original unrounded mean. The fixture yields kappa ≈ 0.9474 and MAE 0.375.
