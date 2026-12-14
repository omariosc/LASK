"""Development metrics v0.1. No private labels or official container scoring."""

from collections import defaultdict
from math import acos, degrees, dist, floor, hypot, isfinite
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

GESTURES = ("idle", "reach", "nudge", "grasp", "transfer", "place", "drop")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def number(x):
    return type(x) in (int, float) and isfinite(x)


def pose_error(a, b):
    """[x,y,z,qw,qx,qy,qz] in a common frame. Rotation is sign invariant."""
    for v in (a, b):
        require(
            isinstance(v, list) and len(v) == 7 and all(map(number, v)),
            "Need seven finite pose values",
        )
        require(abs(hypot(*v[3:]) - 1) <= 0.01, "Quaternion outside unit tolerance")
    x, y = np.array(a[3:]), np.array(b[3:])
    dot = abs(float((x / hypot(*x)) @ (y / hypot(*y))))
    return dist(a[:3], b[:3]), degrees(2 * acos(min(1, dot)))


def pose(ref, pred):
    groups = defaultdict(list)
    for key, r in ref.items():
        p = pred[key]
        require(
            type(r["group"]) is str and r["group"].strip(), "Need participant groups"
        )
        tools = []
        for tool in ("left", "right"):
            a, b = r[tool], p[tool]
            require(
                isinstance(a, dict) and a and a.keys() == b.keys(),
                "Pose coverage mismatch",
            )
            tools.append(np.mean([pose_error(a[i], b[i]) for i in a], axis=0))
        groups[r["group"]].append(np.mean(tools, axis=0))
    # Equal weight per participant, then per trial, then per tool within trial.
    values = np.mean([np.mean(g, axis=0) for g in groups.values()], axis=0)
    return {
        "groups": len(groups),
        "translation_mm": float(values[0]),
        "rotation_deg": float(values[1]),
    }


def match(scores, threshold):
    """Maximise valid match count first, then total overlap among equal counts."""
    if not scores or not scores[0]:
        return []
    m = np.array(scores)
    quality = np.where(m >= threshold, min(m.shape) + 1 + m, 0)
    ix, jx = linear_sum_assignment(quality, maximize=True)
    return [(int(i), int(j)) for i, j in zip(ix, jx) if quality[i, j] > 0]


def f1(counts):
    by_class = {}
    for key, (tp, fp, fn) in sorted(counts.items()):
        den = 2 * tp + fp + fn
        if den:
            by_class[key] = {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / den}
    return {
        "macro_f1": mean(v["f1"] for v in by_class.values()) if by_class else None,
        "classes": by_class,
    }


def segments(seq):
    require(isinstance(seq, list), "Expected a list of [start,stop,class] segments")
    by = defaultdict(list)
    last = 0
    for v in seq:
        require(isinstance(v, list) and len(v) == 3, "Invalid segment")
        a, b, c = v
        require(
            type(a) is type(b) is int and last <= a < b and c in GESTURES,
            "Invalid, overlapping or unsorted interval",
        )
        by[c].append((a, b))
        last = b
    return by


def temporal_iou(a, b):
    overlap = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return overlap / (a[1] - a[0] + b[1] - b[0] - overlap)


def gestures(ref, pred):
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    for trial in ref:
        for side in ("left", "right"):
            a, b = [segments(x[trial][side]) for x in (ref, pred)]
            for c in set(a) | set(b):
                n = len(match([[temporal_iou(i, j) for j in b[c]] for i in a[c]], 0.5))
                counts[c] += [n, len(b[c]) - n, len(a[c]) - n]
    return f1({k: v.tolist() for k, v in counts.items()})


def graph_data(obj):
    # Sparse masks use row-major flattened indices in an explicitly sized frame.
    h, w = obj["shape"]
    require(type(h) is type(w) is int and min(h, w) > 0, "Invalid dimensions")
    nodes = obj["nodes"]
    require(isinstance(nodes, dict) and len(nodes) <= 256, "Invalid node map")
    masks = {}
    for id_, node in sorted(nodes.items()):
        require(
            id_ and node["class"] in ("grasper", "peg", "post"),
            "Unknown instance class",
        )
        pixels = node["pixels"]
        require(
            isinstance(pixels, list)
            and pixels
            and all(type(i) is int and 0 <= i < h * w for i in pixels)
            and len(set(pixels)) == len(pixels),
            "Invalid or duplicate mask pixels",
        )
        masks[id_] = set(pixels)
    edges = set()
    for src, rel, dst in obj["edges"]:
        require(
            src in nodes and dst in nodes and rel in ("holds", "supports"),
            "Unknown endpoint or relation",
        )
        require(
            nodes[src]["class"] == ("grasper" if rel == "holds" else "post")
            and nodes[dst]["class"] == "peg",
            "Invalid directed edge",
        )
        require((src, rel, dst) not in edges, "Duplicate edge")
        edges.add((src, rel, dst))
    return masks, edges


def graph(ref, pred):
    counts = defaultdict(lambda: [0, 0, 0])
    total = 0
    dice = 0.0
    for frame, r in ref.items():
        p = pred[frame]
        a, actual = graph_data(r)
        b, guessed = graph_data(p)
        require(r["shape"] == p["shape"], "Frame shapes differ")

        def overlap(i, j, r=r, p=p, a=a, b=b):
            if r["nodes"][i]["class"] != p["nodes"][j]["class"]:
                return 0.0
            return len(a[i] & b[j]) / len(a[i] | b[j])

        pairs = match([[overlap(i, j) for j in b] for i in a], 0.5)
        mapped = {list(b)[j]: list(a)[i] for i, j in pairs}
        for j, i in mapped.items():
            dice += 2 * len(a[i] & b[j]) / (len(a[i]) + len(b[j]))
        total += len(a) + len(b) - len(pairs)
        hit = set()
        for src, rel, dst in guessed:
            triple = (mapped.get(src), rel, mapped.get(dst))
            correct = triple in actual
            counts[rel][0 if correct else 1] += 1
            if correct:
                hit.add(triple)
        for _, rel, _ in actual - hit:
            counts[rel][2] += 1
    return dict(**f1(counts), mask_dice=dice / total if total else None)


def skill(ref, pred):
    require(
        all(number(v) and 1 <= v <= 5 for v in ref.values()),
        "Expected eligible trial means in [1,5]",
    )
    require(
        all(type(v) is int and 1 <= v <= 5 for v in pred.values()),
        "Expected integer grades 1–5",
    )
    actual = [floor(x + 0.5) for x in ref.values()]
    guessed = [pred[k] for k in ref]
    observed = mean((a - b) ** 2 for a, b in zip(actual, guessed))
    # Independent-marginal expectation in linear time.
    n = len(actual)
    expected_num = n * sum(x * x for x in actual + guessed) - 2 * sum(actual) * sum(
        guessed
    )
    return {
        "qwk": 1 - observed * n * n / expected_num if expected_num else None,
        "mae": mean(abs(ref[k] - pred[k]) for k in ref),
    }


def evaluate(task, reference, predictions):
    """Score a complete development set. A missing record is never silently dropped."""
    require(
        isinstance(reference, dict)
        and reference
        and isinstance(predictions, dict)
        and reference.keys() == predictions.keys(),
        "Need identical nonempty record IDs",
    )
    funcs = {"pose": pose, "gestures": gestures, "graph": graph, "skill": skill}
    require(task in funcs, "Unknown task")
    try:
        return dict(
            task=task, records=len(reference), **funcs[task](reference, predictions)
        )
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed evaluation inputs") from exc
