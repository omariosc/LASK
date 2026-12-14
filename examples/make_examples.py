"""Regenerate synthetic JSON examples without downloading any data."""

import json
from pathlib import Path

root = Path(__file__).parent


def save(name, data):
    (root / (name + ".json")).write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


save("groups", {"a": "p1", "a_repeat": "p1", "b": "p2"})
for role, pred in (("ref", False), ("pred", True)):
    left = [3, 4, 0, -1, 0, 0, 0] if pred else [0, 0, 0, 1, 0, 0, 0]
    record = {"left": {"0": left}, "right": {"0": [1, 2, 3, 1, 0, 0, 0]}}
    if not pred:
        record["group"] = "synthetic"
    save("pose." + role, {"a": record})
    save(
        "gestures." + role,
        {
            "a": {
                "left": [[0, 4, "reach"], [4, 7, "grasp"]],
                "right": [] if pred else [[1, 6, "transfer"]],
            }
        },
    )
    source, target = ("instrument", "object") if pred else ("g", "p")
    save(
        "graph." + role,
        {
            "a/0": {
                "shape": [3, 4],
                "nodes": {
                    source: {"class": "grasper", "pixels": [0, 1, 2]},
                    target: {"class": "peg", "pixels": [3, 7]},
                },
                "edges": [[source, "holds", target]],
            }
        },
    )
    save(
        "skill." + role,
        {"a": 1, "b": 2, "c": 4, "d": 5}
        if pred
        else {"a": 1.25, "b": 2.5, "c": 3.75, "d": 4.5},
    )
