"""Reader for extracted Zenodo 20752651 archives. Never loads participant metadata."""

from __future__ import annotations

import csv
import hashlib
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# These MD5 values identify the published bytes. They are not signatures.
ARCHIVES = {
    "DatasetA_7DOF_train": (19, "59ec32280bfe2874209ce5c5603a7de1"),
    "DatasetB_BAPES_val": (10, "67213342f95d22cd65b0627846a986a4"),
    "DatasetC_6DOF_test": (8, "8090c237a8e068bbec62e0b9a2f735b3"),
}


def verify(path: str | Path) -> str:
    """Compare a complete downloaded ZIP to the pinned Zenodo checksum."""
    path = Path(path)
    if path.suffix != ".zip" or path.stem not in ARCHIVES:
        raise ValueError("Expected the original v1.0 ZIP filename")
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    if h.hexdigest() != ARCHIVES[path.stem][1]:
        raise ValueError("Archive checksum mismatch")
    return h.hexdigest()


@dataclass(frozen=True)
class Pose:
    """One raw tracker channel. Orientation stays in source column order."""

    xyz_mm: tuple[float, ...]
    rotation: tuple[float, ...]
    jaw_signal: float | None

    @property
    def usable(self):
        return (
            all(map(math.isfinite, self.xyz_mm + self.rotation))
            and abs(math.hypot(*self.rotation) - 1) <= 0.01
        )


@dataclass(frozen=True)
class Sample:
    frame: int
    seconds: float
    tools: dict[str, Pose]


class Keyframes:
    """Sparse annotations. Rows in an NPZ are not video frame indices."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as f:
            self.data = {k: f[k] for k in f.files}
        frames = self.data["frame_idx"]
        if frames.ndim != 1 or frames.dtype.kind not in "iu" or (frames < 0).any():
            raise ValueError("Invalid frame_idx")
        self.index = {}
        for i, x in enumerate(frames):
            self.index.setdefault(int(x), []).append(i)
        n = len(frames)
        for tool in ("tool1", "tool2"):
            offsets = self.data[tool + "_mask_offsets"]
            points = self.data[tool + "_mask_points"]
            if (
                offsets.shape != (n + 1,)
                or offsets.dtype.kind not in "iu"
                or offsets[0] != 0
                or offsets[-1] != len(points)
                or (offsets[1:] < offsets[:-1]).any()
                or points.shape != (len(points), 2)
                or not np.isfinite(points).all()
            ):
                raise ValueError("Invalid polygon storage for " + tool)
            vis = self.data[tool + "_vis_mask"]
            if vis.shape != (n,) or not np.isin(vis, [-1, 0, 1]).all():
                raise ValueError("Invalid mask visibility")
            for key in ("ee_tip", "ee_left", "ee_right", "joint"):
                if self.data[tool + "_" + key].shape != (n, 2):
                    raise ValueError("Invalid landmark dimensions")

    def tool(self, frame: int, tool: str):
        """Return original pixel coordinates. Missing keyframes raise KeyError."""
        indices = self.index[frame]
        if len(indices) != 1:
            raise ValueError(
                "Repeated frame. Inspect source numbering, then select a row with tool_at()."
            )
        return self.tool_at(indices[0], tool)

    def tool_at(self, i: int, tool: str):
        if not 0 <= i < len(self.data["frame_idx"]):
            raise IndexError("Keyframe row out of range")
        if tool not in ("tool1", "tool2"):
            raise ValueError("Use tool1 or tool2 for image annotations")
        a, b = self.data[tool + "_mask_offsets"][i : i + 2]
        return dict(
            visibility=int(self.data[tool + "_vis_mask"][i]),
            polygon=self.data[tool + "_mask_points"][a:b],
            **{
                k: self.data[tool + "_" + k][i]
                for k in ("ee_tip", "ee_left", "ee_right", "joint")
            },
        )


def _number(value):
    if value is None:
        raise ValueError("Truncated CSV row")
    return (
        float(value)
        if value.strip().lower() not in ("", "nan", "na", "none", "null")
        else math.nan
    )


class Cohort:
    """Read one extracted archive. Keep repeated frame IDs in acquisition order."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.name = self.root.name
        if self.name not in ARCHIVES:
            raise ValueError(
                "Use an extracted DatasetA, B or C directory with its original name"
            )
        six = self.name == "DatasetC_6DOF_test"
        self.channels = ("fenestrated", "curved") if six else ("tool1", "tool2")
        self.order = "0123" if six else "wxyz"
        clock = "time_ms" if six else "time_s"
        self.trials = defaultdict(list)
        with (self.root / (self.name + "_kinematics.csv")).open(
            encoding="utf-8-sig", newline=""
        ) as f:
            records = csv.DictReader(f)
            if not records.fieldnames or len(records.fieldnames) != len(
                set(records.fieldnames)
            ):
                raise ValueError("Missing or duplicate column headers")
            for i, r in enumerate(records, 2):
                try:
                    name = r["trial_id"]
                    if (
                        not name
                        or name in (".", "..")
                        or "/" in name
                        or chr(92) in name
                        or None in r
                    ):
                        raise ValueError("Unexpected trial name or columns")
                    t = float(r[clock]) / (1000 if six else 1)
                    idx = int(r["frame"])
                    if idx < 0 or not math.isfinite(t):
                        raise ValueError("Invalid frame/time")
                    tools = {}
                    for k in self.channels:
                        pos = tuple(_number(r[k + "_p" + c]) for c in "xyz")
                        quat = tuple(_number(r[k + "_q" + c]) for c in self.order)
                        tools[k] = Pose(
                            pos, quat, None if six else _number(r[k + "_angle"])
                        )
                    self.trials[name].append(Sample(idx, t, tools))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Malformed row {i} in {self.name}: {exc}"
                    ) from exc
        self.trials = dict(self.trials)
        if not self.trials:
            raise ValueError("Empty kinematics table")

    def keyframes(self, trial: str):
        if trial not in self.trials:
            raise KeyError("Unknown trial")
        return Keyframes(self.root / "annotations" / (trial + ".npz"))

    def sample(self, trial: str, frame: int):
        matches = [s for s in self.trials[trial] if s.frame == frame]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one matching sample, found {len(matches)}. Inspect source order."
            )
        return matches[0]

    def audit(self, require_video=False):
        """Report aggregate warnings, never write participant-level rows."""
        counts = Counter(
            trials=len(self.trials), expected_trials=ARCHIVES[self.name][0]
        )
        for name, samples in self.trials.items():
            frames = Counter(s.frame for s in samples)
            keys = self.keyframes(name)
            video = self.root / "videos" / (name + ".mp4")
            counts["missing_videos"] += int(
                not video.is_file() or not video.stat().st_size
            )
            counts["rows"] += len(samples)
            counts["repeated_frame_rows"] += len(samples) - len(frames)
            counts["time_reversals"] += sum(
                b.seconds < a.seconds for a, b in itertools.pairwise(samples)
            )
            counts["flagged_tool_samples"] += sum(
                not t.usable for s in samples for t in s.tools.values()
            )
            counts["keyframes"] += len(keys.data["frame_idx"])
            counts["ambiguous_or_missing_joins"] += sum(
                len(rows)
                for f, rows in keys.index.items()
                if frames[f] != 1 or len(rows) != 1
            )
            counts["visibility_positive"] += sum(
                int((keys.data[k + "_vis_mask"] == 1).sum()) for k in ("tool1", "tool2")
            )
        if require_video and counts["missing_videos"]:
            raise ValueError("Missing or empty video files")
        return dict(counts)


def folds(groups: dict[str, str]):
    """One holdout per trial. Supply verified groups, including repeat takes and clips."""
    if (
        not isinstance(groups, dict)
        or any(
            not isinstance(s, str) or not s.strip() or s != s.strip()
            for s in (*groups, *groups.values())
        )
        or len(set(groups.values())) < 2
    ):
        raise ValueError(
            "Need nonempty trial and group strings and at least two verified groups"
        )
    for trial in sorted(groups):
        yield trial, sorted(t for t in groups if groups[t] != groups[trial])
