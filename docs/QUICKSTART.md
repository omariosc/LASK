# From a Zenodo ZIP to a frame

Use Python 3.10+ from the root of this checkout. In a virtual environment run

```sh
python -m pip install -e .
python -m unittest discover -s tests
lask score pose examples/pose.ref.json examples/pose.pred.json
```

Expect 2.5 mm and 0° on synthetic data. See [all four metrics](METRICS.md) and [agent instructions](../AGENTS.md). No recordings are needed for these tests.

## Inspect the public data

Download DatasetB_BAPES_val.zip from [Zenodo 20752651](https://zenodo.org/records/20752651) into a separate data directory. Run the following there. Keep the original archive name. The checksum detects incomplete downloads. It does not authenticate the publisher.

```sh
lask verify DatasetB_BAPES_val.zip
unzip DatasetB_BAPES_val.zip
lask audit DatasetB_BAPES_val --require-video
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

cohort = Cohort("DatasetB_BAPES_val")
trial = "Industry_Trial24"
sample = cohort.sample(trial, 600)
print(sample.frame, sample.seconds)
annotations = cohort.keyframes(trial)
for name, pose in sample.tools.items():
    tool = annotations.tool(600, name)
    print(name, pose.xyz_mm, pose.rotation, pose.usable)
    print(tool["visibility"], tool["polygon"].shape, tool["ee_tip"])
```

This reproduces the keyframe in the [interactive viewer](https://laskchallenge.org/tasks). The video excerpt starts at source frame 504 and runs at 24 fps. Frame 600 is four seconds into the excerpt. Read acquisition time from the CSV separately.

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
