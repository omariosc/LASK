"""Machine-readable output on stdout. A bad input exits with status 2."""

import argparse
import json
import zipfile
from pathlib import Path

from . import Cohort, evaluate, folds, verify


def load(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(
        prog="lask", description="LASK v1.0 development tools"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Check a complete pinned Zenodo ZIP").add_argument(
        "archive"
    )
    audit = sub.add_parser("audit", help="Inspect extracted kinematics and annotations")
    audit.add_argument("directory")
    audit.add_argument(
        "--require-video",
        action="store_true",
        help="Check that matching MP4s exist and are nonempty",
    )
    audit.add_argument(
        "--strict", action="store_true", help="Exit 1 if the audit finds discrepancies"
    )
    sub.add_parser(
        "folds", help="Group-safe folds for a verified JSON map"
    ).add_argument("groups")
    score = sub.add_parser(
        "score", help="Evaluate local JSON reference and prediction maps"
    )
    score.add_argument("task", choices=["pose", "gestures", "graph", "skill"])
    score.add_argument("reference")
    score.add_argument("predictions")
    args = parser.parse_args()
    status = 0
    try:
        if args.command == "audit":
            result = Cohort(args.directory).audit(args.require_video)
            problems = (
                "repeated_frame_rows",
                "time_reversals",
                "ambiguous_or_missing_joins",
                "flagged_tool_samples",
                "missing_videos",
            )
            if args.strict and (
                result["trials"] != result["expected_trials"]
                or any(result[k] for k in problems)
            ):
                status = 1
        elif args.command == "verify":
            result = {"md5": verify(args.archive)}
        elif args.command == "folds":
            result = dict(folds(load(args.groups)))
        else:
            result = evaluate(args.task, load(args.reference), load(args.predictions))
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return status
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
