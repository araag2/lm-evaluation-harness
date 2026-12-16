"""Build the NLI4CT AugExp "fresh" test set: train statements no pilot model trained on (PAPER.md, cell S1b).

Same rows as `build_augexp_v3.py` builds for the v2 test part, but for the 2024 train statements outside the
400-statement pilot (`OpenCTEval-Data-Pipeline/outputs/training/data/nli4ct_pilot/BASE`): their v2 train rows plus
their contrary and numeric minimal-pair variants. Only untrained models and pilot adapters may be scored on it.

    python scripts/build_augexp_fresh.py   # writes data/nli4ct_augexp_fresh/test.jsonl
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from build_augexp_v3 import AUG, slim


PIPELINE = AUG.parents[2]
PILOT = PIPELINE / "outputs/training/data/nli4ct_pilot/BASE"
EXTRA = ("nli4ct_contrary", "nli4ct_numeric")


def fresh_rows(base: list[dict], extra: list[dict], pilot: set[str], columns: list[str]) -> list[dict]:
    """Base rows of non-pilot statements, plus the extra variants (not originals) of those same statements."""
    rows = [slim(r, columns) for r in base if r["source_id"] not in pilot]
    keep = {r["source_id"] for r in rows}
    rows += [slim(r, columns) for r in extra if r["source_id"] in keep and r["augmentation"]["mode"] != "original"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/nli4ct_augexp_fresh/test.jsonl"))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; not overwriting")

    from datasets import load_dataset, load_from_disk

    v2 = load_dataset("araag2/SemEval_NLI4CT_Augmented", "2024_augmented_v2", split="train")
    columns = [c for c in v2.column_names if c != "augmentation"]
    pilot = set(load_from_disk(str(PILOT))["train"]["source_id"])
    extra = [json.loads(line) for e in EXTRA for line in (AUG / e / "train.jsonl").open()]
    rows = fresh_rows(list(v2), extra, pilot, columns)
    if {r["source_id"] for r in rows} & pilot:
        raise SystemExit("a pilot statement leaked into the fresh set")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    print(len(rows), "rows,", len({r["source_id"] for r in rows}), "statements;",
          dict(Counter(r["augmentation"]["mode"] for r in rows).most_common()))


if __name__ == "__main__":
    main()
