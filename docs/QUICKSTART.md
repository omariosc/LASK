# From a Zenodo ZIP to a frame

Use Python 3.10+ from the root of this checkout. In a virtual environment run

```sh
python -m pip install -e .
python -m unittest discover -s tests
lask score pose examples/pose.ref.json examples/pose.pred.json
```

Expect 2.5 mm and 0° on synthetic data. See [all four metrics](METRICS.md) and [agent instructions](../AGENTS.md). No recordings are needed for these tests.

## Inspect the public data

Download DatasetA_7DOF_train.zip from [Zenodo 20752651](https://zenodo.org/records/20752651) into a separate data directory. Run the following there. Keep the original archive name. The checksum detects incomplete downloads. It does not authenticate the publisher.

```sh
lask verify DatasetA_7DOF_train.zip
unzip DatasetA_7DOF_train.zip
lask audit DatasetA_7DOF_train --require-video
```

`--require-video` checks presence and nonzero length only. Audit reports JSON to stdout. Use `--strict` for exit 1 on warnings. A broken file or invalid argument exits 2. Even original data can have warnings. Investigate before excluding rows.

|Directory|Recordings|CSV rows|NPZ entries|Tool flags equal to 1|
|---|---:|---:|---:|---:|
|DatasetA_7DOF_train|19|42,552|403|761|
|DatasetB_BAPES_val|10|18,292|175|320|
|DatasetC_6DOF_test|8|29,927|296|584|

These counts include repeated indices. For example, A has 669 extra rows with a repeated trial and frame combination. Joining every annotation to the first matching sample can silently corrupt alignment.

```python
from lask_tools import Cohort

cohort = Cohort("DatasetA_7DOF_train")
trial = "Trial3"
sample = cohort.sample(trial, 800)
print(sample.frame, sample.seconds)
annotations = cohort.keyframes(trial)
for name, pose in sample.tools.items():
    tool = annotations.tool(800, name)
    print(name, pose.xyz_mm, pose.rotation, pose.usable)
    print(tool["visibility"], tool["polygon"].shape, tool["ee_tip"])
```

Compare the tracker values with [frame 800 in the interactive viewer](https://laskchallenge.org/tasks?frame=800). Expect 60.962891 seconds on the acquisition clock (rounded) and left tracker XYZ of −107.00, −37.18 and −236.96 mm. The site plays original frames 794–923 at 13 fps. Index into this excerpt with `frame - 794`. Use the source frame number when reading the CSV or NPZ.

The original NPZ holds sparse tool polygons. The viewer also shows [separate challenge annotations](https://laskchallenge.org/data#example) with visible object contours, independent gesture labels and directed relations. An apparent grasp can be a candidate. Do not infer confirmed contact from a gesture, overlap or support change. The overall mean is a whole-trial measure. Never treat it as a score for an individual frame or transfer.

- `Cohort.trials[trial]` keeps all rows in acquisition order. `sample` and `tool` require unique matches. Use `tool_at(i, name)` for a specific annotation row.
- `seconds` converts C's milliseconds to seconds. A and B use tool1 and tool2, quaternion order wxyz and a relative jaw signal. C uses fenestrated and curved, q0…q3 and no jaw channel. Confirm the channel and coordinate convention before comparing across cohorts. The tracker values require calibration for camera-frame evaluation.
- `usable` checks finite position and quaternion values and a quaternion norm within 0.01 of one. It does not certify calibration or the jaw signal. Check the [caveats](ANNOTATION_CAVEATS.md).
- Image annotations use tool1 and tool2. Slice mask points with adjacent offsets. Keep the raw visibility flag (−1, 0 or 1) even for a nonempty polygon. Test `visibility == 1` for positive flags. In Python `bool(-1)` is true. Sparse landmarks include ee_tip, ee_left, ee_right and joint.

## Evaluate without participant overlap

All 37 public recordings can be used for challenge development. The ZIP suffixes belong to the original dataset split. Supply a verified local trial-to-participant-group map in the shape of [groups.json](../examples/groups.json). Never infer independence from filenames. Resolve missing or conflicting groups before running.

```sh
lask folds examples/groups.json
```

Each output key names one held-out trial. Its value lists training trials from other groups only. Fit normalisation, model selection and any baseline inside the training fold. Save one out-of-fold prediction per held-out trial. Keep the group map private. Always state the recording set and exclusions when reporting scores.
