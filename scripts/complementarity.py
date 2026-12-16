"""Do thinking models and augmentation-trained label models fail on different items? (PAPER.md, cell S1)

Per row, a majority vote of three systems (e.g. two untrained thinking models and one fine-tuned label model), scored
with the Track A family primary (`dev_scores.scores`) and compared with each single system and with control votes.
Differences get 95% CIs from resampling base statements (the same resample for every system). Rows are matched across
runs by doc id, so systems scored on different tasks (AugExp v2 vs v3 test) are compared on the rows they share.

    python scripts/complementarity.py --source v2v3 \
        --system U=ours:qwen3-8b-think2048s-bf --system Ug=ours:gemma4-e4b-think2048s-bf \
        --system FT=v2:qwen3-8b-p2-aug-ce --vote V=U,Ug,FT --compare V-U
"""

import argparse
import glob
import json
import random
from collections import defaultdict
from pathlib import Path

import dev_scores as ds
import family_scores as fs


fs.TASK_OF["v2"] = "SemEval_NLI4CT_AugExp_v2_test"
fs.FAMILY_OF["v2"] = fs.FAMILY_OF["ours"]
fs.TASK_OF["fresh"] = "SemEval_NLI4CT_AugExp_fresh"  # PAPER.md S1b
fs.FAMILY_OF["fresh"] = fs.FAMILY_OF["ours"]
ITERATIONS, SEED = 1000, 0


def load(spec: str, drop: frozenset) -> dict[str, tuple]:
    """`source:run` -> {doc id: (base key, row)}, rows as `family_scores.read` returns them."""
    source, run = spec.split(":", 1)
    official = fs.load_process_results() if source == "official" else None
    groups = fs.read(run, source, official, drop)
    path = max(glob.glob(f"{fs.ROOT}{run}/samples_{fs.TASK_OF[source]}_0-shot_*.jsonl"))
    ids = defaultdict(list)
    with open(path) as lines:
        for line in lines:
            sample = json.loads(line)
            doc = sample["doc"]
            if source == "official":
                key = official(doc, sample["filtered_resps"])["consistency"][0]
            elif doc["id"] in drop:
                continue
            else:
                key = doc["source_id"]
            ids[key].append(doc["id"])
    return align(groups, ids)


def align(groups: dict, ids: dict) -> dict[str, tuple]:
    """Zip each base statement's rows (file order) with their doc ids."""
    out = {}
    for key, rows in groups.items():
        if len(rows) != len(ids[key]):
            raise ValueError(f"{key}: {len(rows)} rows but {len(ids[key])} ids")
        out |= {doc_id: (key, row) for doc_id, row in zip(ids[key], rows, strict=True)}
    return out


def majority(preds: list) -> object:
    """Most common prediction; ties go to the first member's answer."""
    counts = {p: preds.count(p) for p in preds}
    best = max(counts.values())
    return next(p for p in preds if counts[p] == best)


def combine(systems: dict[str, dict], members: list[str], rows: list[str]) -> dict[str, list]:
    """Groups (as `dev_scores.scores` reads them) whose prediction is the members' majority; gold etc. from the first."""
    groups = defaultdict(list)
    for doc_id in rows:
        key, row = systems[members[0]][doc_id]
        pred = majority([systems[m][doc_id][1][2] for m in members])
        groups[key].append(row[:2] + (pred,) + row[3:])
    return groups


def gold_accuracy(groups: dict, keys: list[str]) -> float:
    rows = [r for k in keys for r in groups[k]]
    return sum(r[2] == r[1] for r in rows) / len(rows)


def bootstrap(scored: dict[str, list[dict]], keys: list[str], pairs: list[tuple[str, str]], metric) -> dict:
    """Point difference and 95% CI per (a, b) pair, resampling base statements.

    Each name maps to a list of systems whose metric is averaged (one system, or e.g. a vote per fine-tuning seed).
    """
    rng = random.Random(SEED)
    draws = [[rng.choice(keys) for _ in keys] for _ in range(ITERATIONS)]

    def value(name, sample):
        return sum(metric(groups, sample) for groups in scored[name]) / len(scored[name])

    out = {}
    for a, b in pairs:
        diffs = sorted(value(a, s) - value(b, s) for s in draws)
        point = value(a, keys) - value(b, keys)
        out[f"{a}-{b}"] = (point, diffs[int(0.025 * ITERATIONS)], diffs[int(0.975 * ITERATIONS) - 1])
    return out


def primary(groups: dict, keys: list[str]) -> float:
    return ds.scores(groups, keys)["primary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", action="append", required=True, help="NAME=source:run (source: dev|ours|v2|fresh|official)")
    parser.add_argument("--vote", action="append", default=[], help="NAME=member,member,member")
    parser.add_argument("--mean", action="append", default=[], help="NAME=name,name (metric averaged, e.g. over seeds)")
    parser.add_argument("--compare", action="append", default=[], help="A-B (names of systems, votes or means)")
    parser.add_argument("--drop-unsupported-negations", action="store_true", help="as family_scores.py (amendment a1)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    fs.ROOT = ds.ROOT
    drop = frozenset(fs.unsupported_negations(fs.NEGATE_FALSE_VERDICTS)) if args.drop_unsupported_negations else frozenset()

    systems = {name: load(spec, drop) for name, spec in (s.split("=", 1) for s in args.system)}
    rows = sorted(set.intersection(*(set(s) for s in systems.values())))
    scored = {name: combine(systems, [name], rows) for name in systems}
    scored |= {name: combine(systems, members.split(","), rows) for name, members in (v.split("=", 1) for v in args.vote)}
    keys = sorted({systems[next(iter(systems))][r][0] for r in rows})
    print(f"{len(rows)} shared rows, {len(keys)} base statements")
    for name, groups in scored.items():
        s = ds.scores(groups, keys)
        fams = " ".join(f"{f} {s[f]:.3f}" for f in ds.FAMILIES if f in s)
        print(f"{name:12} primary {s['primary']:.3f} orig {s['orig_acc']:.3f} {fams} | gold-acc {gold_accuracy(groups, keys):.3f}")
    pooled = {name: [groups] for name, groups in scored.items()}
    pooled |= {name: [scored[m] for m in members.split(",")] for name, members in (v.split("=", 1) for v in args.mean)}
    pairs = [tuple(c.split("-", 1)) for c in args.compare]
    result = {"primary": bootstrap(pooled, keys, pairs, primary), "gold_acc": bootstrap(pooled, keys, pairs, gold_accuracy)}
    for metric, diffs in result.items():
        for pair, (point, low, high) in diffs.items():
            print(f"{metric:8} {pair:14} {point:+.3f} [{low:+.3f}, {high:+.3f}]")
    if args.json:
        args.json.write_text(json.dumps({"rows": len(rows), "statements": len(keys), **result}, indent=1))


if __name__ == "__main__":
    main()
