# Working with the public LASK release

1. Read [QUICKSTART](docs/QUICKSTART.md), [annotation caveats](docs/ANNOTATION_CAVEATS.md) and [metric conventions](docs/METRICS.md). Pin version 1.0, record 20752651. Treat cohort names as original split names. Distinguish the larger research analysis from the 37 public recordings.
2. Work in a virtual environment with `python -m pip install -e .`. Start with the synthetic fixtures. Keep downloads, group maps, frames, per-trial outputs and credentials outside Git. Use only authorised paths. Never infer private labels or identities from metadata.
3. Check the complete ZIP with `lask verify` before extraction. Use `lask audit` and report aggregate warnings. Preserve raw files, source indices, time units, visibility flags and repeated rows. Use `Cohort` and `Keyframes`. Do not enable pickle loading or interpolate across trial boundaries.
4. Use verified participant groups for `lask folds`. Audit train/held-out separation. Challenge inference uses video and its indexing information. Exclude tracker channels, participant information and labels from inference inputs. Use only eligible trial mean overall scores for skill references.
5. Run `python scripts/validate_release.py` and `python -m unittest discover -s tests`. Exercise all four `lask score` commands from the metrics guide. Add a synthetic regression test for each changed convention. Report commands, versions, counts, exclusions and limitations. Never present local scores as official results.

The original Zenodo release is CC BY 4.0. New challenge annotations are separately licensed CC BY-NC 4.0. Retain attribution and state modifications.
