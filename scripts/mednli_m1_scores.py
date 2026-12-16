"""MedNLI scores of trained models for Check M1 (_Reports/NLI4CT_Training/HYPOTHESES.md), with seed-pooled CIs.

Per run: MedNLI test accuracy (MedNLI_0-shot) and, on the dev paraphrases (MedNLI_Para-0-shot), accuracy and
consistency (share of source pairs whose paraphrases all get the original's answer), split into the edits the
aug-ce recipe trains (lexical, syntactic) and the others. Arm differences are seed means, 95% CI from resampling
premises (seeds are averaged within each draw, not resampled).

    python scripts/mednli_m1_scores.py --root outputs/MedNLI_Training \
        aug=aug-ce,aug-ce-s7,aug-ce-s13 ctl=ctl-ce,ctl-ce-s7,ctl-ce-s13 base=base-ce,base-ce-s7,base-ce-s13
"""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


CHOICES = ["contradiction", "neutral", "entailment"]  # MedNLI_*.yaml doc_to_choice
TRAINED_EDITS = ("lexical", "syntactic")
DRAWS = 2000


def predictions(path):
    """(doc, predicted label) per row of a harness samples file."""
    for line in path.open():
        row = json.loads(line)
        scores = [float(choice[0]) for choice in row["filtered_resps"]]
        yield row["doc"], CHOICES[int(np.argmax(scores))]


def latest(root, mode, run, task):
    files = sorted(root.glob(f"single-turn/{mode}/*mednli-qwen3-8b-{run}/samples_{task}_*.jsonl"))
    if not files:
        raise SystemExit(f"no {task} samples for {run} under {root}")
    return files[-1]


def edit_type(doc_id):
    return doc_id.split("_paraphrase_", 1)[1].rsplit("_", 1)[0] if "_paraphrase_" in doc_id else "original"


def run_counts(root, run):
    """Per metric, {premise: (hits, total)}."""
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for doc, pred in predictions(latest(root, "0-shot", run, "MedNLI_0-shot")):
        cell = counts["test acc"][doc["Premise"]]
        cell[0] += pred == doc["Label"]
        cell[1] += 1
    families = defaultdict(dict)
    premise = {}
    for doc, pred in predictions(latest(root, "Para-0-shot", run, "MedNLI_Para-0-shot")):
        source = doc["id"].split("_paraphrase_", 1)[0]
        families[source][doc["id"]] = (pred, doc["Label"])
        premise[source] = doc["Premise"]
        cell = counts["para acc"][doc["Premise"]]
        cell[0] += pred == doc["Label"]
        cell[1] += 1
    for source, rows in families.items():
        original = rows[source][0]
        for name, keep in (("cons trained edits", True), ("cons other edits", False)):
            preds = [p for i, (p, _) in rows.items() if i != source and (edit_type(i) in TRAINED_EDITS) == keep]
            if preds:
                cell = counts[name][premise[source]]
                cell[0] += all(p == original for p in preds)
                cell[1] += 1
    return counts


def as_arrays(counts, premises):
    return np.array([counts.get(p, (0, 0)) for p in premises], dtype=float)


def arm_mean(runs, w):
    """Mean over seeds of hits / total, premises weighted by w (one row per bootstrap draw)."""
    return sum((w @ cells[:, 0]) / (w @ cells[:, 1]) for cells in runs) / len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("arms", nargs="+", help="NAME=run,run,...")
    args = parser.parse_args()
    arms = {name: runs.split(",") for name, runs in (a.split("=", 1) for a in args.arms)}
    counts = {run: run_counts(args.root, run) for run in itertools.chain(*arms.values())}
    metrics = list(next(iter(counts.values())))

    print("| run | " + " | ".join(metrics) + " |")
    print("|-|" + "-|" * len(metrics))
    for run, c in counts.items():
        cells = [sum(h for h, _ in c[m].values()) / sum(n for _, n in c[m].values()) for m in metrics]
        print(f"| {run} | " + " | ".join(f"{v:.3f}" for v in cells) + " |")

    rng = np.random.default_rng(0)
    print("\nSeed-mean differences, 95% CI (premises resampled, 2000 draws):\n")
    print("| comparison | metric | diff | CI |")
    print("|-|-|-|-|")
    for m in metrics:
        premises = sorted(set().union(*(counts[r][m] for r in counts)))
        weights = rng.multinomial(len(premises), np.ones(len(premises)) / len(premises), size=DRAWS)

        ones = np.ones(len(premises))
        for a, b in itertools.combinations(arms, 2):
            cells_a = [as_arrays(counts[r][m], premises) for r in arms[a]]
            cells_b = [as_arrays(counts[r][m], premises) for r in arms[b]]
            diff = arm_mean(cells_a, ones) - arm_mean(cells_b, ones)
            boot = np.sort(arm_mean(cells_a, weights) - arm_mean(cells_b, weights))
            lo, hi = boot[int(0.025 * DRAWS)], boot[int(0.975 * DRAWS) - 1]
            print(f"| {a} − {b} | {m} | {diff:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")


if __name__ == "__main__":
    main()
