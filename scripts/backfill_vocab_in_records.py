"""One-off: rename existing result records from
  {model}__{density}__{seed}.json
to
  {model}__{vocab}__{density}__{seed}.json
and inject a `vocab` field into each JSON's content.

Vocab inference rules (combination of seed range and density):
  - seed_idx in 0..4 (regular runner): vocab from density via universe_for_density
  - seed_idx 991..999: ultra (surgical mutation tests sampled from the ultra universe)
  - seed_idx 800: strict (the strict-vocab test at N=4000)
  - seed_idx 900..905: clean (custom clean-vocab tests at N=3000/4000/5000)

Idempotent: skips files already in the new format.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.sampling import universe_for_density

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "results" / "raw"

# Pattern for OLD-format records (3 underscores).
OLD_PATTERN = re.compile(r"^(?P<model>.+)__(?P<density>\d+)__(?P<seed>\d+)\.json$")
# Pattern for NEW-format records (vocab segment present).
NEW_PATTERN = re.compile(
    r"^(?P<model>.+)__(?P<vocab>paper|extended|ultra|clean|strict)__(?P<density>\d+)__(?P<seed>\d+)\.json$"
)


def infer_vocab(density: int, seed_idx: int) -> str:
    if seed_idx in (800,):
        return "strict"
    if 900 <= seed_idx <= 905:
        return "clean"
    if 991 <= seed_idx <= 999:
        return "ultra"
    if 0 <= seed_idx <= 4:
        return universe_for_density(density).name
    raise ValueError(f"Unhandled seed_idx={seed_idx} (density={density}); add a rule")


def main() -> None:
    files = sorted(RAW_DIR.glob("*.json"))
    print(f"scanning {len(files)} records in {RAW_DIR}")

    renamed = skipped_already_new = errors = 0
    for path in files:
        if NEW_PATTERN.match(path.name):
            skipped_already_new += 1
            continue
        m = OLD_PATTERN.match(path.name)
        if not m:
            print(f"  ?? {path.name}: no match")
            errors += 1
            continue

        model = m.group("model")
        density = int(m.group("density"))
        seed = int(m.group("seed"))

        try:
            vocab = infer_vocab(density, seed)
        except ValueError as e:
            print(f"  !! {path.name}: {e}")
            errors += 1
            continue

        # Inject vocab into the JSON
        data = json.loads(path.read_text())
        if "vocab" not in data:
            data["vocab"] = vocab
            path.write_text(json.dumps(data, indent=2))

        new_name = f"{model}__{vocab}__{density}__{seed}.json"
        new_path = RAW_DIR / new_name
        if new_path.exists():
            print(f"  !! collision: {new_path.name} already exists; skipping {path.name}")
            errors += 1
            continue

        path.rename(new_path)
        renamed += 1

    print()
    print(f"renamed:   {renamed}")
    print(f"skipped (already new format): {skipped_already_new}")
    print(f"errors:    {errors}")


if __name__ == "__main__":
    main()
