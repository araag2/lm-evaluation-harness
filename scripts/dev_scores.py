"""Dev gate scores of NLI4CT runs, with paired bootstrap CIs against a reference run (OpenCTEval Checks L1-L2).

Dev = the 200 SemEval dev statements plus our recipe variants (task SemEval_NLI4CT_AugExp_dev). Per run: originals
accuracy, the family scores F1-F5 (as in `family_scores.py`: a variant keeping the label must keep the original's
prediction, a flipping one must move off its gold) and the primary score, their mean. Differences against the first
run get 95% CIs from resampling base statements (the same resample for every run).

    python scripts/dev_scores.py U=qwen3-8b-think2048s-bf SFT=qwen3-8b-sft-chains [--output report.md] [--json s.json]

A run is the merged-model folder suffix after `merged_nli4ct-` (it includes the model tag).
"""

import argparse
import json
import random
import statistics
from pathlib import Path

import family_scores as fs


ROOT = fs.ROOT.removesuffix(f"{fs.MODEL_TAG}-")
FAMILIES = ["F1", "F2", "F3", "F4", "F5"]
HELD_OUT = ["F2", "F5"]
ITERATIONS, SEED = 1000, 0


def scores(groups: dict, keys: list[str]) -> dict[str, float]:
    originals = [r for k in keys for r in groups[k] if r[0]]
    out = {"orig_acc": statistics.fmean(float(r[2] == r[1]) for r in originals)}
    out |= {f: v for f, v in fs.family_scores(groups, keys).items() if f in FAMILIES}
    out["primary"] = statistics.fmean([out["orig_acc"], *(out[f] for f in FAMILIES if f in out)])
    out["heldout"] = statistics.fmean(out[f] for f in HELD_OUT if f in out)
    return out


def shares(groups: dict) -> tuple[float, float]:
    rows = [r for rs in groups.values() for r in rs]
    return statistics.fmean(r[2] is None for r in rows), statistics.fmean(bool(r[5]) for r in rows)


def ci(values: list[float]) -> tuple[float, float]:
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="LABEL=run (the first is the reference)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", type=Path, help="point scores and CI bounds per run, for scripts")
    parser.add_argument("--strict", action="store_true", help="budget-forced answers count as unparsed")
    args = parser.parse_args()
    fs.ROOT = ROOT
    official = None  # unused for the dev source
    runs = dict(r.split("=", 1) for r in args.runs)
    data = {label: fs.read(run, "dev", official, strict=args.strict) for label, run in runs.items()}
    keys = sorted(set.intersection(*(set(g) for g in data.values())))
    point = {label: scores(g, keys) for label, g in data.items()}

    rng = random.Random(SEED)
    ref = next(iter(data))
    metrics = ["primary", "orig_acc", "heldout", *FAMILIES]
    diffs = {label: {m: [] for m in metrics} for label in data if label != ref}
    for _ in range(ITERATIONS):
        sample = [rng.choice(keys) for _ in keys]
        base = scores(data[ref], sample)
        for label in diffs:
            s = scores(data[label], sample)
            for m in metrics:
                if m in s and m in base:
                    diffs[label][m].append(s[m] - base[m])

    lines = [f"### dev ({len(keys)} base statements; reference {ref})", "",
             "| run | primary | orig acc | held-out F2/F5 | " + " | ".join(FAMILIES) + " | unparsed | forced |",
             "|-|-|-|-|" + "-|" * len(FAMILIES) + "-|-|"]
    for label, s in point.items():
        unparsed, forced = shares(data[label])
        cells = [f"{s.get(m, float('nan')):.3f}" for m in metrics]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {unparsed:.3f} | {forced:.3f} |")
    lines += ["", f"Differences against {ref} (95% CI, paired bootstrap over base statements):", "",
              "| run | primary | orig acc | held-out F2/F5 |", "|-|-|-|-|"]
    for label, d in diffs.items():
        cells = []
        for m in ["primary", "orig_acc", "heldout"]:
            lo, hi = ci(d[m])
            cells.append(f"{point[label][m] - point[ref][m]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
    if args.json:
        cis = {label: {m: ci(d[m]) for m in ["primary", "orig_acc", "heldout"]} for label, d in diffs.items()}
        args.json.write_text(json.dumps({"reference": ref, "scores": point, "ci_vs_reference": cis}, indent=1) + "\n")


if __name__ == "__main__":
    main()
